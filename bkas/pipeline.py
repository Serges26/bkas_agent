"""The nine preparation steps, in the order used by the case authors."""

import ast
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shlex
from time import monotonic
from zipfile import BadZipFile

from . import sorting, transactions
from .format import parse_config, section, validate_metadata, validate_package, write_config
from .inputs import CaseError, Input, context_paths, new_file_from_context, transfer_path
from .ollama import Ollama, STRING, STRINGS, check_schema, record

ASSETS = Path(__file__).parent
SUFFIX = {"python": ".py", "java": ".java"}
CASE_SCHEMA = record(
    language={"type": "string", "enum": ["python", "java", "javascript", "typescript", "sql", "other"]},
    title=STRING, goal=STRING, targets=STRINGS,
    requirements=STRINGS, constraints=STRINGS, ambiguities=STRINGS,
)
RULES_SCHEMA = record(applicable=STRINGS, conflicts=STRINGS)
CHECK_SCHEMA = record(id=STRING, requirements=STRINGS, code=STRING)
TEST_SCHEMA = record(
    fail_to_pass={"type": "array", "items": CHECK_SCHEMA, "minItems": 2, "maxItems": 8},
    pass_to_pass={"type": "array", "items": CHECK_SCHEMA, "minItems": 1, "maxItems": 3},
    anti_cheat=STRINGS,
)
STAGES = (
    "study_case", "study_rules", "write_instruction", "prepare_repository", "create_tests",
    "create_dockerfile", "create_test_script", "prepare_solution", "write_task_config",
)


def runtime_asset(language: str, filename: str) -> Path:
    runtime = ASSETS / "runtime"
    if language == "java" and filename != "runner.py":
        runtime /= "java17"
    return runtime / filename


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def with_lf(value: str) -> str:
    return value.rstrip() + "\n"


def validate_checks(plan: dict) -> None:
    if len(plan["fail_to_pass"]) + len(plan["pass_to_pass"]) > 20:
        raise CaseError("число проверок превышает бюджет одного запуска verifier")
    identifiers = set()
    for group, minimum in (("fail_to_pass", 2), ("pass_to_pass", 1)):
        checks = plan[group]
        if len(checks) < minimum:
            raise CaseError(f"неподходящее число проверок в {group}")
        for check in checks:
            identifier = check["id"]
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", identifier) or identifier in identifiers:
                raise CaseError("недопустимый или повторяющийся идентификатор проверки")
            identifiers.add(identifier)
            if not check["requirements"] or any(not requirement.strip() for requirement in check["requirements"]):
                raise CaseError(f"проверка {identifier} не привязана к требованиям")
            try:
                compile(check["code"], identifier, "exec")
                tree = ast.parse(check["code"])
            except SyntaxError:
                raise CaseError(f"синтаксическая ошибка в проверке {identifier}") from None
            if any(
                (
                    isinstance(node, ast.Import)
                    and any(alias.name.split(".")[0] in {"time", "timeit"} for alias in node.names)
                ) or (isinstance(node, ast.ImportFrom) and node.module in {"time", "timeit"})
                for node in ast.walk(tree)
            ):
                raise CaseError(f"проверка {identifier} использует время вместо детерминированного критерия")
            if not any(
                isinstance(node, ast.Assert) or (
                    isinstance(node, ast.Raise)
                    and isinstance(node.exc, ast.Call)
                    and isinstance(node.exc.func, ast.Name)
                    and node.exc.func.id == "AssertionError"
                )
                for node in ast.walk(tree)
            ):
                raise CaseError(f"проверка {identifier} не содержит утверждений")


def classify_stub_checks(plan: dict, starter: str, filename: PurePosixPath) -> dict:
    """For a stub-only module, distinguish invocations from structural probes."""
    module = ".".join(filename.with_suffix("").parts)
    public = [
        node for node in ast.parse(starter).body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    ]
    if not public or any(
        not function.body
        or not isinstance(function.body[-1], ast.Raise)
        or function.body[-1].exc is None
        or ast.unparse(function.body[-1].exc).split("(", 1)[0] != "NotImplementedError"
        or len(function.body) > 2
        for function in public
    ):
        return plan
    functions = {function.name for function in public}
    corrected = dict(plan, fail_to_pass=[], pass_to_pass=[])
    for declared in ("fail_to_pass", "pass_to_pass"):
        for check in plan[declared]:
            tree = ast.parse(check["code"])
            if any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in functions
                for node in tree.body
            ):
                raise CaseError("сгенерированный тест повторно объявляет целевую функцию")
            direct = set()
            modules = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == module:
                    direct.update(alias.asname or alias.name for alias in node.names if alias.name in functions)
                if isinstance(node, ast.Import):
                    modules.update(alias.asname or alias.name for alias in node.names if alias.name == module)
            calls = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
            qualified = {f"{alias}.{name}" for alias in modules for name in functions}
            if calls.intersection(direct | qualified):
                group = "fail_to_pass"
            elif calls.intersection({"ast.parse", "inspect.signature", "callable"}):
                group = "pass_to_pass"
            else:
                group = declared
            corrected[group].append(check)
    return corrected


class Build:
    def __init__(
        self, source: Input, run_dir: Path, metadata: Path, extra_rules: list[Path],
        model: Ollama, retry_from: Path | None = None,
    ):
        self.source = source
        self.run_dir = run_dir
        self.candidate = run_dir / "candidate"
        self.metadata_path = metadata
        self.extra_rules = extra_rules
        self.model = model
        self.retry_from = retry_from
        self.stage = None

    def event(self, event: str, **fields) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "stage": self.stage,
            "event": event,
            **fields,
        }
        with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.candidate.mkdir()
        self.event("run_started", model=self.model.model, num_ctx=self.model.num_ctx)
        for index, stage in enumerate(STAGES, start=1):
            self.stage = stage
            start = monotonic()
            self.event("started", step=index)
            try:
                getattr(self, stage)()
            except (OSError, ValueError, BadZipFile) as exc:
                detail = str(exc) if isinstance(exc, CaseError) else f"ошибка обработки ({type(exc).__name__})"
                self.event("failed", step=index, reason=detail)
                write_json(self.run_dir / "status.json", {"status": "failed", "stage": stage, "reason": detail})
                raise CaseError(f"шаг {index} ({stage}): {detail}") from None
            self.event("completed", step=index, duration_sec=round(monotonic() - start, 3))
        self.stage = None
        self.event("candidate_created")
        write_json(self.run_dir / "status.json", {"status": "candidate"})
        return self.candidate

    def ask(self, values: dict, schema: dict, *, output: int = 2048) -> dict:
        return self.model.ask(self.stage, values, schema, self.event, output=output)

    def study_case(self) -> None:
        self.roles = self.source.identify()
        self.raw_task = self.source.text(self.roles.task)
        if not self.raw_task.strip():
            raise CaseError("пустая постановка задачи")
        self.raw_context = self.source.text(self.roles.context) if self.roles.context else ""
        write_json(self.run_dir / "inventory.json", {
            "files": [asdict(entry) for entry in self.source.entries.values()],
            "roles": asdict(self.roles),
        })
        repository_paths = [name.removeprefix("repo/") for name in self.roles.repository]
        numbered_diff = not repository_paths and self.raw_context.startswith("oldPath: <old_file_not_found>")
        if numbered_diff:
            original, target = context_paths(self.raw_context)
            repository_paths = [str(target)]
        self.spec = self.ask({
            "task_name": self.roles.task, "task_text": self.raw_task,
            "context_name": self.roles.context, "context": self.raw_context,
            "repo_paths": repository_paths,
        }, CASE_SCHEMA)
        if numbered_diff:
            self.spec["targets"] = [
                str(target) if name == str(original) else name
                for name in self.spec["targets"]
            ]
        write_json(self.run_dir / "case-spec.json", self.spec)
        if not self.spec["goal"].strip() or not self.spec["requirements"] or not self.spec["targets"]:
            raise CaseError("по исходникам не установлен проверяемый контракт")
        if self.spec["ambiguities"]:
            raise CaseError("в исходной постановке есть существенные неоднозначности, см. case-spec.json")

    def study_rules(self) -> None:
        self.rules = (ASSETS / "prompts/bkas-1.1.md").read_text(encoding="utf-8")
        supplied = {name: self.source.text(name) for name in self.roles.rules}
        for index, file in enumerate(self.extra_rules, 1):
            if file.stat().st_size > 65_536:
                raise CaseError("внешняя инструкция превышает допустимый размер")
            supplied[f"external_{index}"] = file.read_text(encoding="utf-8")
        if supplied:
            result = self.ask({"case": self.spec, "bkas_rules": self.rules, "case_rules": supplied}, RULES_SCHEMA)
            if result["conflicts"]:
                raise CaseError("противоречие между постановкой и применимыми инструкциями")
            self.case_rules = result["applicable"]
        else:
            self.case_rules = []
        write_json(self.run_dir / "applicable-rules.json", {
            "bkas_rules": self.rules, "case_rules": self.case_rules,
            "sources": list(supplied),
        })
        self.language = self.spec["language"]
        if self.language not in SUFFIX:
            raise CaseError("для языка кейса ещё нет адаптера тестирования")

    def write_instruction(self) -> None:
        body = self.raw_task.strip()
        # The chat fixture requests a code block; a repository task requests
        # changes in place. Keep the rest of the source contract verbatim.
        sections = re.split(r"(?m)(?=^#{1,6} +)", body)
        body = "".join(
            section for section in sections
            if not re.match(r"^#{1,6} +[^\w\n]*формат вывода результата\b", section, re.I)
        ).strip()
        if not body:
            raise CaseError("постановка не содержит проверяемой задачи")
        title = " ".join(self.spec["title"].split()) or "Задача"
        if not body.startswith("# "):
            body = f"# {title}\n\n{body}"
        targets = ", ".join(f"`{transfer_path(name)}`" for name in self.spec["targets"])
        body += f"\n\n## Результат\n\nВнеси изменения в {targets} в стартовом репозитории."
        if self.case_rules:
            body += "\n\n## Дополнительные требования\n\n" + "\n".join(f"- {item}" for item in self.case_rules)
        self.instruction = body
        if re.search(r"\b(?:oracle|verifier|reward(?:\.txt)?|tests/test\.sh|solution/solve\.sh)\b", body, re.I):
            raise CaseError("инструкция упоминает внутренние артефакты оценки")
        (self.candidate / "instruction.md").write_text(with_lf(self.instruction), encoding="utf-8")

    def prepare_repository(self) -> None:
        if self.roles.repository:
            entries = {transfer_path(name.removeprefix("repo/")): name for name in self.roles.repository}
            if sum(self.source.entries[name].size for name in entries.values()) > 96_000_000:
                raise CaseError("суммарный размер стартового репозитория превышает лимит")
            files = {path: self.source.read(name) for path, name in entries.items()}
            provenance = {str(path): name for path, name in entries.items()}
        else:
            path, contents = new_file_from_context(self.raw_context)
            files = {path: contents}
            provenance = {str(path): self.roles.context}
        targets = [transfer_path(name) for name in self.spec["targets"]]
        suffix = SUFFIX[self.language]
        if len(targets) != 1 or targets[0] not in files or targets[0].suffix != suffix:
            raise CaseError(f"профиль требует один существующий целевой файл {suffix}")
        self.target = targets[0]
        self.starter = files[self.target].decode("utf-8")
        if self.language == "python":
            try:
                compile(self.starter, str(self.target), "exec")
            except SyntaxError:
                raise CaseError("у целевого стартового файла ошибка синтаксиса") from None
        for path, contents in files.items():
            if path.parts[0] in {"tests", "solution", "verifier"}:
                raise CaseError("файл проверки или решения в составе стартового репозитория")
            dest = self.candidate / "environment/repo" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(contents)
        write_json(self.run_dir / "repository.json", {
            str(path): {"source": provenance[str(path)], "sha256": sha256(contents).hexdigest()}
            for path, contents in files.items()
        })

    def create_tests(self) -> None:
        plan = self.java_checks() if self.language == "java" else self.python_checks()
        suite = self.candidate / "tests"
        checks_path = suite / "checks"
        checks_path.mkdir(parents=True)
        self.test_names = {}
        for group in ("fail_to_pass", "pass_to_pass"):
            self.test_names[group] = []
            for check in plan[group]:
                name = check["id"]
                (checks_path / f"{name}.py").write_text(with_lf(check["code"]), encoding="utf-8")
                self.test_names[group].append(name)
        self.anti_cheat = plan["anti_cheat"]
        write_json(suite / "plan.json", self.test_names)
        write_json(self.run_dir / "test-plan.json", {
            group: [{key: value for key, value in check.items() if key != "code"} for check in plan[group]]
            for group in self.test_names
        })
        self.copy_runtime("runner.py", "tests/runner.py")

    def java_checks(self) -> dict:
        java_type = transactions.subject(self.starter, self.target, self.instruction)
        if java_type is None:
            raise CaseError("контракт задачи не соответствует поддерживаемому Java-профилю")
        if self.retry_from is not None:
            raise CaseError("--retry-from поддерживает проверки, сгенерированные для Python")
        self.event("test_profile_selected", profile="transaction_stats")
        plan = transactions.test_plan(
            self.candidate / "tests", java_type, ASSETS / "runtime/java17",
        )
        validate_checks(plan)
        write_json(self.run_dir / "test-draft.json", plan)
        return plan

    def python_checks(self) -> dict:
        facts = {
            "instruction": self.instruction,
            "target": str(self.target),
            "starter": self.starter,
        }
        entrypoint = sorting.entrypoint(self.starter) if self.retry_from is None else None
        profile = "generic_python"
        if entrypoint:
            choice = self.model.ask(
                "select_test_profile", facts,
                record(profile={"type": "string", "enum": ["stable_bubble_sort", "generic_python"]}),
                self.event, output=80,
            )
            profile = choice["profile"]
        self.event("test_profile_selected", profile=profile)
        if profile == "stable_bubble_sort":
            plan = sorting.test_plan(self.target, entrypoint, self.starter)
            validate_checks(plan)
            write_json(self.run_dir / "test-draft.json", plan)
            return plan
        return self.generate_tests(facts)

    def generate_tests(self, facts: dict) -> dict:
        plan = (
            self.repair_tests(facts)
            if self.retry_from is not None
            else self.ask(facts, TEST_SCHEMA, output=4300)
        )
        write_json(self.run_dir / "test-draft.json", plan)
        try:
            plan = classify_stub_checks(plan, self.starter, self.target)
            validate_checks(plan)
        except (CaseError, SyntaxError) as exc:
            reason = str(exc) if isinstance(exc, CaseError) else "синтаксическая ошибка в тесте"
            if self.retry_from is not None:
                raise CaseError(reason) from None
            self.event("test_plan_retry", reason=reason)
            plan = self.ask({**facts, "fix": reason}, TEST_SCHEMA, output=4300)
            write_json(self.run_dir / "test-draft-retry.json", plan)
            try:
                plan = classify_stub_checks(plan, self.starter, self.target)
            except SyntaxError:
                raise CaseError("синтаксическая ошибка при повторной генерации тестов") from None
            validate_checks(plan)
        return plan

    def repair_tests(self, facts: dict) -> dict:
        previous = self.retry_from
        candidate = previous / "candidate"
        status = json.loads((previous / "status.json").read_text(encoding="utf-8"))
        if (
            not isinstance(status, dict) or status.get("status") != "verification_failed"
            or (candidate / "instruction.md").read_bytes() != (self.candidate / "instruction.md").read_bytes()
            or (previous / "repository.json").read_bytes() != (self.run_dir / "repository.json").read_bytes()
        ):
            raise CaseError("повтор требует отчёт о провале проверки того же исходного кейса")
        config = validate_package(candidate)
        evidence = {}
        for mode in ("base", "oracle"):
            result = json.loads((previous / f"evidence/{mode}.json").read_text(encoding="utf-8"))
            if not isinstance(result, dict) or not isinstance(result.get("outcomes"), dict):
                raise CaseError("отсутствуют результаты предыдущей проверки")
            evidence[mode] = result["outcomes"]
        base, oracle = evidence["base"], evidence["oracle"]
        plan = json.loads((previous / "test-plan.json").read_text(encoding="utf-8"))
        check = record(id=STRING, requirements=STRINGS)
        group_schema = {"type": "array", "items": check}
        check_schema(plan, record(fail_to_pass=group_schema, pass_to_pass=group_schema))
        plan["anti_cheat"] = config["metadata"].get("anti_cheat", [])
        for group in ("fail_to_pass", "pass_to_pass"):
            for check in plan[group]:
                name = check["id"]
                if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
                    raise CaseError("некорректный идентификатор проверки из предыдущего запуска")
                old_code = (candidate / "tests/checks" / f"{name}.py").read_text(encoding="utf-8")
                base_result = base.get(name, "")
                if not isinstance(base_result, str) or not isinstance(oracle.get(name), str):
                    raise CaseError("неполный отчёт о результатах предыдущей проверки")
                expected_base = (
                    base_result == "passed" if group == "pass_to_pass" else base_result.startswith("failed:")
                )
                if expected_base and oracle.get(name) == "passed":
                    check["code"] = old_code
                    continue
                self.event("retrying_check", name=name, group=group)
                answer = self.model.ask("repair_test", {
                    **facts, "name": name, "group": group, "requirements": check["requirements"],
                    "previous_code": old_code, "base_outcome": base_result,
                    "oracle_outcome": oracle.get(name),
                }, record(code=STRING), self.event, output=1600)
                check["code"] = answer["code"]
        check_schema(plan, TEST_SCHEMA)
        return plan

    def create_dockerfile(self) -> None:
        self.copy_runtime("Dockerfile", "environment/Dockerfile")

    def create_test_script(self) -> None:
        self.copy_runtime("test.sh", "tests/test.sh", executable=True)

    def prepare_solution(self) -> None:
        name = self.roles.reference
        if name is None:
            raise CaseError("нет единственного предоставленного эталона для целевого файла")
        content = self.source.read(name, limit=65_536)
        suffix = SUFFIX[self.language]
        if PurePosixPath(name).suffix != suffix:
            fence = "python|py" if self.language == "python" else "java"
            blocks = re.findall(rf"(?ms)^```(?:{fence})[ \t]*\r?\n(.*?)^```[ \t]*\r?$", content.decode("utf-8"))
            if len(blocks) != 1:
                raise CaseError(f"нужен один блок кода {self.language} или файл reference{suffix}")
            content = blocks[0].encode("utf-8")
        if self.language == "python":
            try:
                compile(content, str(self.target), "exec")
            except SyntaxError:
                raise CaseError("у предоставленного эталона ошибка синтаксиса") from None
        if not content.strip():
            raise CaseError("предоставленный эталон пуст")
        solution = self.candidate / "solution"
        solution.mkdir()
        (solution / f"reference{suffix}").write_bytes(content)
        solve = solution / "solve.sh"
        target = shlex.quote(str(PurePosixPath("/app") / self.target))
        solve.write_text(f"#!/bin/sh\nset -eu\ncp /solution/reference{suffix} {target}\n", encoding="utf-8")
        solve.chmod(0o755)
        write_json(self.run_dir / "solution.json", {"source": name, "sha256": sha256(content).hexdigest()})

    def write_task_config(self) -> None:
        metadata_file = parse_config(self.metadata_path)
        task = section(metadata_file, "task")
        metadata = section(metadata_file, "metadata").copy()
        validate_metadata(task, metadata)
        if metadata["language"] != self.language:
            raise CaseError("metadata.language расходится с языком стартовой задачи")
        for group, names in self.test_names.items():
            metadata[group] = [f"tests/checks/{name}.py" for name in names]
        if self.anti_cheat:
            metadata["anti_cheat"] = self.anti_cheat
        write_config(self.candidate / "task.toml", task, metadata)
        validate_package(self.candidate)

    def copy_runtime(self, asset: str, name: str, *, executable: bool = False) -> None:
        path = self.candidate / name
        path.write_bytes(runtime_asset(self.language, asset).read_bytes())
        if executable:
            path.chmod(0o755)
