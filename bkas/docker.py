"""Build the generated environment and independently evaluate base and oracle."""

import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

from .format import validate_package
from .inputs import CaseError
from .pipeline import SUFFIX, runtime_asset, write_json


def docker(args: list[str], timeout: float) -> str:
    try:
        result = subprocess.run(
            ["docker", *args], text=True, encoding="utf-8", errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
        )
    except FileNotFoundError:
        raise CaseError("docker отсутствует в PATH") from None
    except subprocess.TimeoutExpired:
        raise CaseError(f"docker {args[0]} превысил время ожидания") from None
    if result.returncode:
        tail = result.stderr.splitlines()[-1:] or result.stdout.splitlines()[-1:]
        if tail:
            # Retain only Docker's usual public infrastructure error categories.
            line = tail[0].lower()
            for marker in ("permission denied", "cannot connect", "connection refused", "not found",
                           "no space left", "no matching manifest", "no such image", "pull access denied",
                           "failed to resolve source metadata", "operation not permitted"):
                if marker in line:
                    raise CaseError(f"docker {args[0]}: {marker}")
        raise CaseError(f"docker {args[0]} завершился с кодом {result.returncode}")
    return result.stdout


def check_plan(root: Path, metadata: dict) -> dict[str, list[str]]:
    path = root / "tests/plan.json"
    if not path.is_file():
        raise CaseError("для Docker-проверки нужен пакет с tests/plan.json")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise CaseError("невалидный tests/plan.json") from None
    if not isinstance(value, dict) or value.keys() != {"fail_to_pass", "pass_to_pass"}:
        raise CaseError("невалидный план проверок")
    for group, names in value.items():
        if (
            not isinstance(names, list)
            or any(not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) for name in names)
            or [f"tests/checks/{name}.py" for name in names] != metadata[group]
            or any(not (root / "tests/checks" / f"{name}.py").is_file() for name in names)
        ):
            raise CaseError("план проверок не совпадает с файлами тестов и task.toml")
    return value


def check_outcomes(mode: str, reward: str, outcomes: object, plan: dict) -> None:
    expected_ids = set(plan["fail_to_pass"] + plan["pass_to_pass"])
    if not isinstance(outcomes, dict) or outcomes.keys() != expected_ids:
        raise CaseError(f"{mode}: отчёт содержит пропущенные или лишние проверки")
    for name, outcome in outcomes.items():
        if not isinstance(outcome, str) or not (outcome == "passed" or outcome.startswith("failed:")):
            raise CaseError(f"{mode}: проверка {name} завершилась ошибкой")
        if mode != "control":
            should_pass = mode == "oracle" or name in plan["pass_to_pass"]
            if (outcome == "passed") != should_pass:
                raise CaseError(f"{mode}: проверка {name} не подтвердила заявленную группу")
    if mode == "control" and all(outcome == "passed" for outcome in outcomes.values()):
        raise CaseError("контрольная реализация прошла весь verifier")
    expected_reward = "1" if mode == "oracle" else "0"
    if reward != expected_reward:
        raise CaseError(f"{mode}: reward расходится с фактическими результатами")


def run_trial(
    root: Path, tag: str, mode: str, timeout: float, *, solution: Path | None = None,
) -> tuple[str, dict]:
    name = f"bkas-trial-{uuid4().hex}"
    args = [
        "run", "--rm", "--name", name, "--pull", "never", "--network", "none",
        "--cap-drop", "ALL", "--cap-add", "SETUID", "--cap-add", "SETGID",
        "--security-opt", "no-new-privileges", "--memory", "512m", "--cpus", "1",
        "--pids-limit", "64", "--user", "0:0", "--tmpfs", "/tmp:rw,mode=1777",
        "--tmpfs", "/logs:rw,mode=0700", "--mount", f"type=bind,source={root / 'tests'},target=/tests,readonly",
    ]
    script = ""
    if mode == "oracle" or solution is not None:
        mount = solution if solution is not None else root / "solution"
        args.extend(["--mount", f"type=bind,source={mount},target=/solution,readonly"])
        script = "/solution/solve.sh\n"
    script += "/tests/test.sh\ncat /logs/verifier/reward.txt /logs/verifier/outcomes.json\n"
    try:
        stdout = docker([*args, "--entrypoint", "/bin/sh", tag, "-eu", "-c", script], timeout)
    except CaseError:
        try:
            docker(["rm", "-f", name], 10)
        except CaseError:
            pass
        raise
    parts = stdout.splitlines()
    if len(parts) != 2:
        raise CaseError(f"{mode}: отсутствует корректная пара reward и отчёта проверок")
    try:
        return parts[0], json.loads(parts[1])
    except ValueError:
        raise CaseError(f"{mode}: некорректный отчёт проверок") from None


def run_controls(
    root: Path, controls: Path, evidence: Path, tag: str, timeout: float, plan: dict, suffix: str, log,
) -> None:
    alternatives = sorted(controls.glob(f"*{suffix}"))
    if not alternatives or any(not path.is_file() or path.is_symlink() for path in alternatives):
        raise CaseError(f"в каталоге контрольных решений нужны обычные файлы {suffix}")
    reports = {}
    rejected = []
    with TemporaryDirectory(prefix="control-", dir=evidence) as temp:
        solution = Path(temp) / "solution"
        shutil.copytree(root / "solution", solution)
        for alternative in alternatives:
            shutil.copyfile(alternative, solution / f"reference{suffix}")
            report = {}
            try:
                reward, outcomes = run_trial(root, tag, "control", timeout, solution=solution)
                report.update(reward=reward, outcomes=outcomes)
                check_outcomes("control", reward, outcomes, plan)
            except CaseError as exc:
                report.update(status="rejected_run", reason=str(exc))
                rejected.append(alternative.name)
            else:
                report["status"] = "control_rejected"
            reports[alternative.name] = report
            log("docker_control", file=alternative.name, status=report["status"])
    write_json(evidence / "controls.json", reports)
    if rejected:
        raise CaseError("проверка контрольных реализаций не пройдена: " + ", ".join(rejected))


def verify(root: Path, evidence: Path, log, *, controls: Path | None = None) -> None:
    root = root.resolve()
    evidence = evidence.resolve()
    for path in (root, evidence):
        if any(character in str(path) for character in ",\r\n"):
            raise CaseError("путь запуска содержит символы, несовместимые с Docker --mount")
    config = validate_package(root)
    metadata = config["metadata"]
    plan = check_plan(root, metadata)
    dockerfile = (root / "environment/Dockerfile").read_bytes()
    language = next((
        name for name in SUFFIX
        if runtime_asset(name, "Dockerfile").read_bytes() == dockerfile
    ), None)
    if language is None:
        raise CaseError("пакет использует неизвестное Docker-окружение")
    for asset, file in (("test.sh", "tests/test.sh"), ("runner.py", "tests/runner.py")):
        target = root / file
        if not target.is_file() or target.read_bytes() != runtime_asset(language, asset).read_bytes():
            raise CaseError("пакет использует неизвестный Dockerfile или запуск verifier")
    timeout = min(float(config["verifier"]["timeout_sec"]), 300)
    build_timeout = config["environment"].get("build_timeout_sec", 300)
    if type(build_timeout) not in (int, float) or not math.isfinite(build_timeout) or build_timeout <= 0:
        raise CaseError("некорректный таймаут сборки окружения")
    evidence.mkdir(parents=True, exist_ok=False)
    tag = f"bkas-generated:{uuid4().hex}"
    try:
        docker(
            ["build", "--network", "none", "--pull=false", "--tag", tag, str(root / "environment")],
            min(float(build_timeout), 600),
        )
        image = docker(["image", "inspect", "--format", "{{.Id}}", tag], 15).strip()
        log("docker_image_built", image=image)
        rejections = []
        for mode in ("base", "oracle"):
            reward, outcomes = run_trial(root, tag, mode, timeout)
            write_json(evidence / f"{mode}.json", {"reward": reward, "outcomes": outcomes, "image": image})
            try:
                check_outcomes(mode, reward, outcomes, plan)
            except CaseError as exc:
                rejections.append(str(exc))
                log("docker_trial_rejected", mode=mode, reason=str(exc))
            else:
                log("docker_trial_passed", mode=mode, reward=int(reward), tested=len(outcomes))
        if rejections:
            raise CaseError(" | ".join(rejections))
        if controls is not None:
            references = [file for file in (root / "solution").glob("reference.*") if file.is_file()]
            if len(references) != 1:
                raise CaseError("--controls требует единственный файл эталона")
            run_controls(root, controls, evidence, tag, timeout, plan, references[0].suffix, log)
    finally:
        try:
            docker(["image", "rm", tag], 15)
        except CaseError:
            pass
