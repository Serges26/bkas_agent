"""Build the environment and measure independent base, oracle and control trials."""

from hashlib import sha256
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

from .format import check_plan, validate_output_package
from .inputs import CaseError, transfer_path
from .mutations import mutation_subject, mutations
from .native import DockerError, native_dockerfile, native_runner, resolve_native_image
from .ollama import invalid_constant, unique_fields
from .pipeline import BUILTIN_RUNTIMES, runtime_asset, write_json

LEGACY_RUNNERS = {
    # Runner format shipped before structured per-check diagnostics.
    "builtin": "1974c8d7789cb8b372a58a720778a4cf35be04c1ed8b7bc3e6ac11dc3caccde9",
    "native": "1d5147472a5965cf452529a565363d7494bc8a9cb25ee315ffd6b80a7d4ea0f8",
}
FUNCTIONAL_FAILURES = {"failed:AssertionError", "failed:NotImplementedError"}


def repair_measurements(
    evidence: Path, plan: dict, *, digests: dict | None = None, image: str | None = None,
) -> dict[str, dict]:
    """Validate both complete trials before using any outcome to change a test."""
    identifiers = plan["fail_to_pass"] + plan["pass_to_pass"]
    expected = set(identifiers)
    if len(plan["fail_to_pass"]) < 2 or not plan["pass_to_pass"] or len(expected) != len(identifiers):
        raise CaseError("неоднозначный набор проверок предыдущего прогона")
    trials = {}
    identity = None
    for mode in ("base", "oracle"):
        payload = (evidence / f"{mode}.json").read_bytes()
        if digests is not None and digests.get(mode) != sha256(payload).hexdigest():
            raise CaseError(f"изменено измерение Docker {mode}")
        try:
            result = json.loads(payload, object_pairs_hook=unique_fields, parse_constant=invalid_constant)
        except (ValueError, RecursionError):
            raise CaseError(f"невалидный JSON измерения Docker {mode}") from None
        if not isinstance(result, dict) or "error" in result:
            raise CaseError(f"неполное или аварийное измерение {mode} в предыдущей проверке")
        runtime = (result.get("image"), result.get("runner_version"))
        if image is not None and (runtime[0] != image or runtime[1] not in ("1", "2")):
            raise CaseError(f"{mode}: образ или исполнитель не соответствует проверенному окружению")
        if identity is not None and identity != runtime:
            raise CaseError("измерения Docker используют разные образы или версии исполнителя")
        identity = runtime
        outcomes = result.get("outcomes")
        if not isinstance(outcomes, dict) or set(outcomes) != expected:
            raise CaseError(f"{mode}: предыдущий отчёт Docker содержит чужие или отсутствующие ID проверок")
        for name, value in outcomes.items():
            if not isinstance(value, str) or value not in FUNCTIONAL_FAILURES | {"passed"}:
                raise CaseError(f"{mode}: проверка {name} требует нового измерения до ремонта")
        reward = "1" if all(value == "passed" for value in outcomes.values()) else "0"
        if result.get("reward") != reward:
            raise CaseError(f"{mode}: reward отсутствует или расходится с фактическими результатами")
        trials[mode] = outcomes
    return trials


def docker(args: list[str], timeout: float) -> str:
    try:
        result = subprocess.run(
            ["docker", *args], text=True, encoding="utf-8", errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
        )
    except FileNotFoundError:
        raise DockerError("docker отсутствует в PATH", "docker_unavailable") from None
    except subprocess.TimeoutExpired as exc:
        output = exc.stderr or exc.output or b""
        detail = output.decode("utf-8", errors="replace") if isinstance(output, bytes) else output
        raise DockerError(f"docker {args[0]} превысил время ожидания", "docker_timeout", detail[-1800:]) from None
    if result.returncode:
        detail = (result.stderr.strip() or result.stdout.strip())[-1800:]
        lowered = detail.lower()
        for marker in ("permission denied", "cannot connect", "connection refused", "not found",
                       "no space left", "no matching manifest", "no such image", "pull access denied",
                       "failed to resolve source metadata", "operation not permitted"):
            if marker in lowered:
                missing_image = args[:2] == ["image", "inspect"] and marker in {"not found", "no such image"}
                code = "docker_image_missing" if missing_image else "docker_infrastructure"
                raise DockerError(f"docker {args[0]}: {marker}", code, detail, returncode=result.returncode)
        raise DockerError(
            f"docker {args[0]} завершился с кодом {result.returncode}", "docker_exit", detail,
            returncode=result.returncode,
        )
    return result.stdout


def check_outcomes(mode: str, reward: str, outcomes: object, plan: dict) -> None:
    expected_ids = set(plan["fail_to_pass"] + plan["pass_to_pass"])
    if not isinstance(outcomes, dict) or outcomes.keys() != expected_ids:
        raise CaseError(f"{mode}: отчёт содержит пропущенные или лишние проверки")
    for name, outcome in outcomes.items():
        if not isinstance(outcome, str) or not (outcome == "passed" or outcome in FUNCTIONAL_FAILURES):
            raise CaseError(f"{mode}: проверка {name} завершилась ошибкой ({str(outcome)[:100]})")
        if mode != "control":
            should_pass = mode == "oracle" or name in plan["pass_to_pass"]
            if (outcome == "passed") != should_pass:
                raise CaseError(f"{mode}: проверка {name} не подтвердила заявленную группу")
    if mode == "control" and all(outcome == "passed" for outcome in outcomes.values()):
        raise CaseError("контрольная реализация прошла весь verifier")
    expected_reward = "1" if mode == "oracle" else "0"
    if reward != expected_reward:
        raise CaseError(f"{mode}: reward расходится с фактическими результатами")


def remove_docker_resource(args: list[str]) -> None:
    try:
        docker(args, 15)
    except CaseError:
        pass


def read_trial_logs(tag: str, volume: str) -> dict:
    script = '''
for file in reward.txt outcomes.json progress.json; do
    path="/logs/verifier/$file"
    if [ -f "$path" ]; then
        printf '%s\\t' "$file"
        cat "$path"
    fi
done
'''
    output = docker([
        "run", "--rm", "--pull", "never", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--user", "0:0", "--entrypoint", "/bin/sh",
        "--mount", f"type=volume,source={volume},target=/logs,readonly,volume-nocopy=true",
        tag, "-eu", "-c", script,
    ], 15)
    results = {}
    for line in output.splitlines():
        name, separator, value = line.partition("\t")
        if not separator:
            raise CaseError("невалидная строка отчёта verifier")
        if name == "reward.txt" and value in {"0", "1"}:
            results["reward"] = value
        elif name == "outcomes.json":
            results["outcomes"] = json.loads(value)
        elif name == "progress.json":
            results["progress"] = json.loads(value)
        else:
            raise CaseError("невалидный отчёт verifier")
    return results


def run_trial(root: Path, tag: str, mode: str, timeout: float, *, solution: Path | None = None) -> dict:
    identifier = uuid4().hex
    name = f"bkas-trial-{identifier}"
    solve_name = f"bkas-solve-{identifier}"
    logs = f"bkas-logs-{identifier}"
    project = f"bkas-project-{identifier}"
    project_mount = f"type=volume,source={project},target=/app"
    use_solution = mode == "oracle" or solution is not None
    temporary_filesystem = "/tmp:rw,mode=1777"
    if (root / "tests/native-runtime.json").is_file():
        temporary_filesystem += ",exec"
    common = [
        "run", "--rm", "--pull", "never", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", "512m", "--cpus", "1",
        "--pids-limit", "64", "--user", "0:0",
    ]
    report = {}
    try:
        if use_solution:
            mount = solution if solution is not None else root / "solution"
            try:
                docker([
                    *common, "--name", solve_name, "--tmpfs", "/tmp:rw,mode=1777",
                    "--mount", project_mount, "--mount", f"type=bind,source={mount},target=/solution,readonly",
                    "--entrypoint", "/bin/sh", tag, "-eu", "-c", "/solution/solve.sh",
                ], min(timeout, 60))
            except DockerError as exc:
                return {"error": {"phase": "solution", "code": exc.code, "reason": str(exc), "detail": exc.detail}}
        # /app is read-only for a trial. The solution and the generated verifier
        # are mounted in separate containers. The controller alone can write /logs.
        args = [
            *common, "--name", name,
            "--cap-add", "SETUID", "--cap-add", "SETGID", "--cap-add", "CHOWN", "--cap-add", "KILL",
            "--tmpfs", temporary_filesystem,
            "--mount", f"type=volume,source={logs},target=/logs,volume-nocopy=true",
            "--mount", f"type=bind,source={root / 'tests'},target=/tests,readonly",
        ]
        if use_solution:
            args.extend(["--mount", project_mount + ",readonly"])
        try:
            noise = docker([*args, "--entrypoint", "/bin/sh", tag, "-eu", "-c", "/tests/test.sh"], timeout)
            if noise.strip():
                report["stdout"] = noise.strip()[-1800:]
        except DockerError as exc:
            report["error"] = {"phase": "verifier", "code": exc.code, "reason": str(exc), "detail": exc.detail}
            remove_docker_resource(["rm", "-f", name])
        try:
            report.update(read_trial_logs(tag, logs))
        except (CaseError, ValueError) as exc:
            report.setdefault("error", {"phase": "report", "code": "invalid_verifier_report", "reason": str(exc)})
        return report
    finally:
        if use_solution:
            remove_docker_resource(["rm", "-f", solve_name])
            remove_docker_resource(["volume", "rm", project])
        remove_docker_resource(["volume", "rm", logs])


def trial_outcomes(mode: str, report: dict) -> tuple[str, dict]:
    if error := report.get("error"):
        progress = report.get("progress")
        current = progress.get("current_check") if isinstance(progress, dict) else None
        check = f", проверка {current}" if current else ""
        raise DockerError(
            f"{mode}, фаза {error['phase']}{check}: {error['reason']}", error["code"], error.get("detail", ""),
        )
    reward = report.get("reward")
    outcomes = report.get("outcomes")
    if reward not in {"0", "1"} or not isinstance(outcomes, dict):
        raise CaseError(f"{mode}: отсутствует корректная пара reward и отчёта проверок")
    return reward, outcomes


def control_expectations(path: Path, alternatives: list[Path], plan: dict) -> dict:
    if not path.exists():
        return {}
    if not path.is_file() or path.is_symlink():
        raise CaseError("ожидания для контрольных вариантов должны быть обычным файлом")
    try:
        expectations = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise CaseError("невалидный _bkas_controls.json") from None
    if not isinstance(expectations, dict) or not expectations.keys() <= {file.name for file in alternatives}:
        raise CaseError("_bkas_controls.json ссылается на неизвестные контрольные варианты")
    ids = set(plan["fail_to_pass"] + plan["pass_to_pass"])
    for file, item in expectations.items():
        if not isinstance(item, dict) or not {"result", "failed_checks"} <= item.keys() <= {
            "result", "failed_checks", "allowed_failed_checks",
        } or item["result"] not in ("pass", "fail"):
            raise CaseError(f"невалидное ожидание для контрольного варианта {file}")
        named = set()
        for key in ("failed_checks", "allowed_failed_checks"):
            checks = item.get(key, [])
            if (not isinstance(checks, list) or not all(isinstance(name, str) and name in ids for name in checks)
                    or len(checks) != len(set(checks)) or named.intersection(checks)):
                raise CaseError(f"невалидные ID для {key} контрольного варианта {file}")
            named.update(checks)
        if item["result"] == "pass" and named:
            raise CaseError(f"корректный контрольный вариант {file} не может ожидать упавшие проверки")
    return expectations


def check_control(reward: str, outcomes: object, plan: dict, expectation: dict) -> None:
    positive = expectation.get("result") == "pass"
    check_outcomes("oracle" if positive else "control", reward, outcomes, plan)
    expected = set(expectation.get("failed_checks", ()))
    actual = {name for name, outcome in outcomes.items() if outcome in FUNCTIONAL_FAILURES}
    if missing := sorted(expected - actual):
        raise CaseError("контрольный вариант не вызвал ожидаемого провала проверки " + ", ".join(missing))
    # With no designated failures a legacy control asks for any functional rejection.
    if expected or "allowed_failed_checks" in expectation:
        permitted = expected | set(expectation.get("allowed_failed_checks", ()))
        if additional := sorted(actual - permitted):
            raise CaseError("контрольный вариант вызвал непредусмотренный провал: " + ", ".join(additional))


def prepare_control_solution(root: Path, alternative: Path, solution: Path, reference: Path | None) -> None:
    if alternative.is_file():
        if reference is None:
            raise CaseError("однофайловый контроль требует один файл эталона")
        shutil.copytree(root / "solution", solution)
        shutil.copyfile(alternative, solution / reference.name)
        return
    solution.mkdir()
    commands = ["#!/bin/sh", "set -eu"]
    for entry in sorted(alternative.rglob("*")):
        relative = transfer_path(entry.relative_to(alternative).as_posix())
        if entry.is_symlink() or not (entry.is_dir() or entry.is_file()):
            raise CaseError(f"контрольный вариант содержит не обычный путь: {relative}")
        if entry.is_dir():
            continue
        dest = solution / "files" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(entry, dest)
        dest.chmod(0o755 if entry.stat().st_mode & 0o111 else 0o644)
        target = Path("/app") / relative
        executable = bool(entry.stat().st_mode & 0o111)
        commands.extend([
            f"mkdir -p {shlex.quote(str(target.parent))}",
            f"cp {shlex.quote('/solution/files/' + str(relative))} {shlex.quote(str(target))}",
            f"chmod {'0755' if executable else '0644'} {shlex.quote(str(target))}",
        ])
    if len(commands) == 2:
        raise CaseError("контрольный вариант не содержит файлов")
    script = solution / "solve.sh"
    script.write_text("\n".join(commands) + "\n", encoding="utf-8")
    script.chmod(0o755)


def run_controls(
    root: Path, controls: Path, evidence: Path, tag: str, timeout: float, plan: dict, log, *,
    trace: dict | None = None,
) -> dict:
    if not controls.is_dir():
        raise CaseError("каталог контрольных вариантов не найден")
    manifest = controls / "_bkas_controls.json"
    references = [file for file in (root / "solution").glob("reference.*") if file.is_file()]
    reference = references[0] if len(references) == 1 else None
    alternatives = sorted(
        path for path in controls.iterdir()
        if path != manifest and (path.is_dir() or (reference is not None and path.suffix == reference.suffix))
    )
    if not alternatives or any(path.is_symlink() for path in alternatives):
        raise CaseError("в каталоге контролей нужны обычные файлы эталонного формата или подкаталоги с изменениями")
    expectations = control_expectations(manifest, alternatives, plan)
    reports = {}
    rejected = []
    for alternative in alternatives:
        expectation = expectations.get(alternative.name, {})
        report = {"expectation": expectation}
        try:
            with TemporaryDirectory(prefix="control-", dir=evidence) as temp:
                solution = Path(temp) / "solution"
                prepare_control_solution(root, alternative, solution, reference)
                report.update(run_trial(root, tag, "control", timeout, solution=solution))
            reward, outcomes = trial_outcomes("control", report)
            if trace:
                report["checked_requirements"] = {name: trace.get(name, []) for name in outcomes}
            check_control(reward, outcomes, plan, expectation)
        except CaseError as exc:
            report.update(status="rejected_run", reason=str(exc))
            rejected.append(alternative.name)
        else:
            report["status"] = "control_accepted" if expectation.get("result") == "pass" else "control_rejected"
        reports[alternative.name] = report
        write_json(evidence / "controls.json", reports)
        log("docker_control", file=alternative.name, status=report["status"])
    if rejected:
        raise CaseError("проверка контрольных вариантов не пройдена: " + ", ".join(rejected))
    return {
        "positive": sum(report["status"] == "control_accepted" for report in reports.values()),
        "negative": sum(report["status"] == "control_rejected" for report in reports.values()),
    }


def probe_native(tag: str, runtime: dict) -> None:
    executable = runtime["command"][0]
    # Relative executables can be provided by a generated test. They are checked
    # after its file is installed by the driver.
    script = (
        '/usr/local/bin/python3 -I -B -c "import math, json, subprocess" || exit 81\n'
        'case "$1" in\n'
        '  /*) test -x "$1" || exit 82;;\n'
        '  */*) exit 0;;\n'
        '  *) command -v "$1" >/dev/null || exit 82;;\n'
        'esac\n'
    )
    try:
        docker([
            "run", "--rm", "--pull", "never", "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--user", "65534:65534", "--entrypoint", "/bin/sh", tag, "-c", script, "--", executable,
        ], 20)
    except DockerError as exc:
        if exc.returncode == 81:
            raise DockerError("образ несовместим с Python-контроллером verifier", "native_controller", exc.detail) from exc
        if exc.returncode == 82:
            raise DockerError(f"в образе отсутствует команда проверки {executable}", "native_executable", exc.detail) from exc
        raise


def verification_trace(path: Path | None, plan: dict) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))["checks"]
        return {
            name: list(entries[name]["requirement_ids"])
            for name in plan["fail_to_pass"] + plan["pass_to_pass"]
            if name in entries
        }
    except (OSError, KeyError, TypeError, ValueError):
        return {}


def run_mutations(root: Path, evidence: Path, tag: str, timeout: float, plan: dict, log) -> None:
    """Run isolated one-check controls only after the actual oracle passed."""
    subject = mutation_subject(root)
    if not subject:
        return
    scripts = {name: (root / "tests/checks" / f"{name}.py").read_text(encoding="utf-8")
               for name in plan["fail_to_pass"]}
    results = []
    for mutant in mutations(*subject, scripts):
        test = mutant.check
        entry = {"check": test, "mutation": mutant.kind, "definitive": mutant.definitive,
                 "source_sha256": sha256(mutant.source.encode()).hexdigest()}
        results.append(entry)
        try:
            with TemporaryDirectory(prefix="mutation-", dir=evidence) as temp:
                work = Path(temp)
                suite, solution = work / "tests", work / "solution"
                (suite / "checks").mkdir(parents=True)
                for file in ("runner.py", "test.sh", f"checks/{test}.py"):
                    shutil.copy2(root / "tests" / file, suite / file)
                write_json(suite / "plan.json", {"fail_to_pass": [test], "pass_to_pass": []})
                shutil.copytree(root / "solution", solution)
                (solution / "reference.py").write_text(mutant.source, encoding="utf-8")
                report = run_trial(work, tag, "control", timeout, solution=solution)
            reward, outcomes = trial_outcomes("mutation", report)
            if outcomes.keys() != {test}:
                raise CaseError("неполное измерение мутации")
            entry["outcome"] = outcomes[test]
            if outcomes[test] == "failed:AssertionError" and reward == "0":
                entry["status"] = "detected"
            elif outcomes[test] == "passed" and reward == "1":
                entry["status"] = "survived"
            else:
                raise CaseError("ошибку исполнения или неверный reward нельзя засчитать как обнаружение мутации")
        except CaseError as exc:
            entry.update(status="inconclusive", reason=str(exc)[:360])
        write_json(evidence / "mutations.json", results)
        log("docker_mutation", **entry)
        if mutant.definitive and entry["status"] != "detected":
            raise CaseError(f"не подтверждено обнаружение контрольной ошибки {mutant.kind} проверкой {test}")


def verify(
    root: Path, evidence: Path, log, *, controls: Path | None = None, trace: Path | None = None,
) -> None:
    root = root.resolve()
    evidence = evidence.resolve()
    for path in (root, evidence):
        if any(character in str(path) for character in ",\r\n"):
            raise CaseError("путь запуска содержит символы, несовместимые с Docker --mount")
    config = validate_output_package(root)
    plan = check_plan(root, config["metadata"])
    dockerfile = (root / "environment/Dockerfile").read_bytes()
    language = next((
        name for name in BUILTIN_RUNTIMES
        if runtime_asset(name, "Dockerfile").read_bytes() == dockerfile
    ), None)
    runtime = None
    if language is None:
        try:
            runtime = json.loads((root / "tests/native-runtime.json").read_text(encoding="utf-8"))
            if dockerfile != native_dockerfile(runtime["image"]).encode("utf-8"):
                raise ValueError("invalid native runtime")
            command = runtime["command"]
            if not isinstance(command, list) or not command or not all(isinstance(item, str) and item for item in command):
                raise ValueError("invalid native command")
        except (OSError, KeyError, TypeError, ValueError):
            raise CaseError("пакет использует неизвестное Docker-окружение") from None
        actual = resolve_native_image(runtime["image"], docker, allow_pull=False)
        if actual != {key: runtime.get(key) for key in ("image", "path")}:
            raise CaseError("описание среды расходится с метаданными Docker-образа")
        expected_runner = native_runner(runtime_asset("python", "runner.py").read_text(encoding="utf-8")).encode("utf-8")
        expected_script = runtime_asset("python", "test.sh").read_bytes()
    else:
        expected_runner = runtime_asset(language, "runner.py").read_bytes()
        expected_script = runtime_asset(language, "test.sh").read_bytes()
    runner = (root / "tests/runner.py").read_bytes()
    runner_version = "2"
    if runner != expected_runner:
        if sha256(runner).hexdigest() != LEGACY_RUNNERS["native" if runtime else "builtin"]:
            raise CaseError("пакет использует неизвестную версию verifier")
        runner_version = "1"
    if (root / "tests/test.sh").read_bytes() != expected_script:
        raise CaseError("пакет использует неизвестный скрипт запуска verifier")
    timeout = min(float(config["verifier"]["timeout_sec"]), 300)
    build_timeout = config["environment"].get("build_timeout_sec", 300)
    if type(build_timeout) not in (int, float) or not math.isfinite(build_timeout) or build_timeout <= 0:
        raise CaseError("некорректный таймаут сборки окружения")
    evidence.mkdir(parents=True, exist_ok=False)
    tag = f"bkas-generated:{uuid4().hex}"
    requirements = verification_trace(trace, plan)
    phase = "environment"
    try:
        docker(
            ["build", "--network", "none", "--pull=false", "--tag", tag, str(root / "environment")],
            min(float(build_timeout), 600),
        )
        image = docker(["image", "inspect", "--format", "{{.Id}}", tag], 15).strip()
        log("docker_image_built", image=image)
        if runtime is not None:
            probe_native(tag, runtime)
        phase = "trials"
        rejections = []
        checked = {
            name: {"group": group, **({"requirement_ids": requirements[name]} if name in requirements else {})}
            for group, names in plan.items() for name in names
        }
        for mode in ("base", "oracle"):
            report = {"image": image, "runner_version": runner_version, **run_trial(root, tag, mode, timeout)}
            write_json(evidence / f"{mode}.json", report)
            for name, entry in checked.items():
                outcomes = report.get("outcomes", {})
                entry[mode] = outcomes.get(name) if isinstance(outcomes, dict) else None
            try:
                reward, outcomes = trial_outcomes(mode, report)
                check_outcomes(mode, reward, outcomes, plan)
            except CaseError as exc:
                rejections.append(str(exc))
                log("docker_trial_rejected", mode=mode, reason=str(exc))
            else:
                log("docker_trial_passed", mode=mode, reward=int(reward), tested=len(outcomes))
        write_json(evidence / "check-results.json", checked)
        if rejections:
            raise CaseError(" | ".join(rejections))
        if language == "python" and runner_version == "2":
            phase = "mutations"
            run_mutations(root, evidence, tag, timeout, plan, log)
        measured = {"outcome_scope": "base_oracle", "image": image, "runner_version": runner_version}
        write_json(evidence / "verification.json", measured)
        if controls is not None:
            phase = "controls"
            counts = run_controls(root, controls, evidence, tag, timeout, plan, log, trace=requirements)
            write_json(evidence / "verification.json", {**measured, "outcome_scope": "controls", "controls": counts})
    except CaseError as exc:
        write_json(evidence / "verification-error.json", {
            "phase": phase, "reason": str(exc), "code": getattr(exc, "code", "verification_mismatch"),
            "detail": getattr(exc, "detail", ""),
        })
        raise
    finally:
        remove_docker_resource(["image", "rm", tag])
