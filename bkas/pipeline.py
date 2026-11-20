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

from .checks import (
    CHECK_ID, PLAN_SCHEMA, REVIEW_SCHEMA, artifact_guard, code_body, java_check, review_assertions, review_script,
)
from .format import parse_config, section, validate_metadata, validate_package, write_config
from .inputs import CaseError, Input, context_paths, new_file_from_context, transfer_path
from .ollama import Ollama, STRING, STRINGS, check_schema, record

ASSETS = Path(__file__).parent
SUFFIX = {"python": ".py", "java": ".java"}
REVIEW_INTEGRITY = "review_inputs_preserved"
CASE_SCHEMA = record(
    language={"type": "string", "enum": ["python", "java", "javascript", "typescript", "sql", "other"]},
    task_kind={"type": "string", "enum": ["code", "review"]},
    title=STRING, goal=STRING, targets=STRINGS,
    requirements=STRINGS, constraints=STRINGS, ambiguities=STRINGS,
)
RULES_SCHEMA = record(applicable=STRINGS, conflicts=STRINGS)
CHECK_SCHEMA = record(id=STRING, requirements=STRINGS, criterion=STRING, code=STRING)
TEST_SCHEMA = record(
    fail_to_pass={"type": "array", "items": CHECK_SCHEMA},
    pass_to_pass={"type": "array", "items": CHECK_SCHEMA},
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
        if len(plan[group]) < minimum:
            raise CaseError(f"неподходящее число проверок в {group}")
        for check in plan[group]:
            name = check["id"]
            if not CHECK_ID.fullmatch(name) or name in identifiers:
                raise CaseError("недопустимый или повторяющийся идентификатор проверки")
            identifiers.add(name)
            if not check["requirements"] or not all(item.strip() for item in check["requirements"]):
                raise CaseError(f"проверка {name} не привязана к требованиям")
            if not check["criterion"].strip():
                raise CaseError(f"проверка {name} не содержит критерия")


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
        repository_paths = [name.removeprefix(self.roles.repository_prefix) for name in self.roles.repository]
        numbered_diff = not repository_paths and self.raw_context.startswith("oldPath: <old_file_not_found>")
        if numbered_diff:
            original, target = context_paths(self.raw_context)
            repository_paths = [str(target)]
        previews = {}
        budget = self.model.num_ctx // 8
        candidates = sorted(
            self.roles.repository,
            key=lambda name: (PurePosixPath(name).name not in self.raw_task, name),
        )
        for name in candidates:
            if not budget or self.source.entries[name].size > 65_536:
                continue
            path = name.removeprefix(self.roles.repository_prefix)
            fragment = self.source.read(name, limit=65_536)[:min(budget, 1200)].decode("utf-8", errors="replace")
            if fragment and "\0" not in fragment:
                previews[path] = fragment
                budget = max(0, budget - len(fragment.encode("utf-8")))
        self.spec = self.ask({
            "task_name": self.roles.task, "task_text": self.raw_task,
            "context_name": self.roles.context, "context": self.raw_context,
            "repo_paths": repository_paths, "source_excerpts": previews,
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
        self.kind = self.spec["task_kind"]
        self.runtime_language = "python" if self.kind == "review" else self.language
        if self.runtime_language not in SUFFIX:
            raise CaseError("для языка кейса ещё нет адаптера тестирования")

    def write_instruction(self) -> None:
        body = self.raw_task.strip()
        if not body:
            raise CaseError("постановка не содержит проверяемой задачи")
        title = " ".join(self.spec["title"].split()) or "Задача"
        if not body.startswith("# "):
            body = f"# {title}\n\n{body}"
        self.targets = [transfer_path(name) for name in self.spec["targets"]]
        if len(set(self.targets)) != len(self.targets):
            raise CaseError("целевые файлы дублируются")
        targets = ", ".join(f"`{target}`" for target in self.targets)
        if self.kind == "review":
            if len(self.targets) != 1 or self.targets[0].suffix not in {".json", ".md", ".txt"}:
                raise CaseError("для ревью требуется один файл отчёта JSON, Markdown или TXT")
            body += f"\n\n## Результат\n\nСохрани отчёт в {targets} в заданном формате."

        else:
            body += (
                f"\n\n## Результат\n\nСохрани результат в {targets} в стартовом репозитории. "
                "Если задан формат ответа в чате, перенеси требуемое содержимое в указанные файлы."
            )
        if self.raw_context and (self.roles.repository or not self.raw_context.startswith("oldPath: <old_file_not_found>")):
            body += " Дополнительный контекст находится в `case-context.txt`."
        if self.case_rules:
            body += "\n\n## Дополнительные требования\n\n" + "\n".join(f"- {item}" for item in self.case_rules)
        self.instruction = body
        if re.search(r"\b(?:oracle|verifier|reward(?:\.txt)?|tests/test\.sh|solution/solve\.sh)\b", body, re.I):
            raise CaseError("инструкция упоминает внутренние артефакты оценки")
        (self.candidate / "instruction.md").write_text(with_lf(body), encoding="utf-8")

    def prepare_repository(self) -> None:
        entries = {transfer_path(name.removeprefix(self.roles.repository_prefix)): name for name in self.roles.repository}
        if sum(self.source.entries[name].size for name in entries.values()) > 96_000_000:
            raise CaseError("суммарный размер стартового репозитория превышает лимит")
        files = {path: self.source.read(name) for path, name in entries.items()}
        provenance = {str(path): name for path, name in entries.items()}
        if self.raw_context.startswith("oldPath: <old_file_not_found>") and not files:
            path, content = new_file_from_context(self.raw_context)
            files[path] = content
            provenance[str(path)] = self.roles.context
        elif self.raw_context:
            path = PurePosixPath("case-context.txt")
            if path in files:
                raise CaseError("исходный контекст конфликтует с файлом стартового репозитория")
            files[path] = self.source.read(self.roles.context)
            provenance[str(path)] = self.roles.context
        if self.kind == "review" and not files:
            raise CaseError("для ревью требуется исходный код или дифф")
        if self.kind == "review" and any(path in files for path in self.targets):
            raise CaseError("файл отчёта совпадает с входным файлом для ревью")
        if not files:
            files[PurePosixPath(".gitkeep")] = b""
        self.source_paths = set(files)
        self.source_hashes = {str(path): sha256(content).hexdigest() for path, content in files.items()}
        self.previews = {}
        # Preserve all files in the package while contributing focused excerpts to the model.
        budget = self.model.num_ctx // 3
        ordered = sorted(files, key=lambda path: (path not in self.targets, str(path)))
        for path in ordered:
            contents = files[path]
            if path.parts[0] in {"tests", "solution", "verifier"}:
                raise CaseError("файл проверки или решения в составе стартового репозитория")
            dest = self.candidate / "environment/repo" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(contents)
            excerpt = contents[:min(budget, 3200)].decode("utf-8", errors="replace")
            if "\0" not in excerpt and excerpt:
                self.previews[str(path)] = excerpt
                budget -= len(excerpt.encode("utf-8"))
                budget = max(0, budget)
        write_json(self.run_dir / "repository.json", {
            str(path): {"source": provenance.get(str(path)), "sha256": self.source_hashes[str(path)]}
            for path in files
        })

    def create_tests(self) -> None:
        facts = {
            "instruction": self.instruction,
            "task_kind": self.kind,
            "test_language": self.runtime_language,
            "requirements": self.spec["requirements"],
            "targets": [str(path) for path in self.targets],
            "repo_paths": sorted(str(path) for path in self.source_paths),
            "source_excerpts": self.previews,
        }
        plan = self.repair_tests(facts) if self.retry_from is not None else self.generate_tests(facts)
        validate_checks(plan)
        write_json(self.run_dir / "test-draft.json", plan)
        suite = self.candidate / "tests"
        (suite / "checks").mkdir(parents=True)
        if self.runtime_language == "java":
            (suite / "java").mkdir()
        names = {}
        missing = [path for path in self.targets if path not in self.source_paths]
        for group in ("fail_to_pass", "pass_to_pass"):
            names[group] = []
            for check in plan[group]:
                name = check["id"]
                body = check["code"]
                if self.kind == "review" and name != REVIEW_INTEGRITY:
                    body = review_script(self.targets[0], body)
                if self.runtime_language == "java":
                    source, body = java_check(name, body)
                    (suite / "java" / f"BkasCheck_{name}.java").write_text(source, encoding="utf-8")
                if group == "fail_to_pass" and missing:
                    body = artifact_guard(missing) + body
                try:
                    compile(body, name, "exec")
                except SyntaxError:
                    raise CaseError(f"проверка {name} несовместима с исполнителем") from None
                (suite / "checks" / f"{name}.py").write_text(with_lf(body), encoding="utf-8")
                names[group].append(name)
        self.test_names = names
        self.anti_cheat = plan["anti_cheat"]
        write_json(suite / "plan.json", names)
        write_json(self.run_dir / "test-plan.json", {
            group: [{key: value for key, value in check.items() if key != "code"} for check in plan[group]]
            for group in names
        })
        self.copy_runtime("runner.py", "tests/runner.py")

    def generate_tests(self, facts: dict) -> dict:
        draft = self.model.ask("plan_tests", facts, PLAN_SCHEMA, self.event, output=1100)
        plan = {"fail_to_pass": [], "pass_to_pass": [], "anti_cheat": draft["anti_cheat"]}
        if any(item["id"] == REVIEW_INTEGRITY for item in draft["checks"]):
            raise CaseError("зарезервированный идентификатор общей проверки артефактов")
        for item in draft["checks"]:
            group = "fail_to_pass" if self.kind == "review" else item["group"]
            plan[group].append({
                "id": item["id"], "requirements": [item["requirement"]],
                "criterion": item["criterion"], "code": "",
            })
        if self.kind == "review":
            plan["pass_to_pass"].append({
                "id": REVIEW_INTEGRITY, "requirements": ["Проверяемые входные артефакты сохраняются при ревью."],
                "criterion": "Путь и SHA-256 каждого исходного файла совпадают со снимком среды.",
                "code": (
                    "from hashlib import sha256\nfrom pathlib import Path\n"
                    f"for name, expected in {self.source_hashes!r}.items():\n"
                    "    source = Path('/app') / name\n"
                    "    assert source.is_file() and sha256(source.read_bytes()).hexdigest() == expected\n"
                ),
            })
        validate_checks(plan)
        write_json(self.run_dir / "planned-checks.json", draft)
        prompt = "create_review_check" if self.kind == "review" else f"create_{self.runtime_language}_check"
        for group in ("fail_to_pass", "pass_to_pass"):
            for check in plan[group]:
                if check["code"]:
                    continue
                name = check["id"]
                self.event("generating_check", name=name, group=group)
                check["code"] = self.write_check(name, prompt, self.check_context(facts, group, check))
        return plan

    def check_context(self, facts: dict, group: str, check: dict) -> dict:
        if self.kind == "review":
            return {**facts, "group": group, "check": check}
        focus = " ".join([*check["requirements"], check["criterion"]]).casefold()
        selected = {
            path: excerpt for path, excerpt in self.previews.items()
            if re.search(rf"\b{re.escape(PurePosixPath(path).stem.casefold())}\b", focus)
        }
        sources = selected or self.previews
        # The whole task is used for planning. Code generation sees the selected
        # criterion so each independent check stays on that property.
        return {
            "test_language": self.runtime_language, "group": group, "check": check,
            "source_excerpts": sources, "targets": [path for path in facts["targets"] if path in sources],
        }

    def write_check(self, name: str, prompt: str, facts: dict) -> str:
        feedback = {}
        for attempt in (1, 2):
            raw = None
            try:
                schema = REVIEW_SCHEMA if prompt == "create_review_check" else None
                raw = self.model.ask(prompt, {**facts, **feedback}, schema, self.event, output=750)
                if schema is not None:
                    review_assertions(raw)
                    return json.dumps(raw, ensure_ascii=False)
                body = code_body(raw, self.runtime_language)
                if self.runtime_language == "python":
                    tree = ast.parse(body)
                    compile(tree, name, "exec")
                    has_assertion = any(
                        isinstance(node, ast.Assert)
                        or isinstance(node, ast.Raise)
                        and isinstance(node.exc, ast.Call)
                        and isinstance(node.exc.func, ast.Name)
                        and node.exc.func.id == "AssertionError"
                        for node in ast.walk(tree)
                    )
                else:
                    has_assertion = re.search(r"\b(?:assert|AssertionError)\b", body)
                if not has_assertion:
                    raise CaseError("в проверке отсутствует утверждение")
                return body
            except (CaseError, SyntaxError) as exc:
                reason = str(exc) if isinstance(exc, CaseError) else "синтаксическая ошибка Python"
                if attempt == 2:
                    raise CaseError(f"проверка {name}: {reason}") from None
                feedback = {"feedback": reason, "rejected_code": raw}
                self.event("check_generation_retry", name=name, reason=reason)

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
        plan = json.loads((previous / "test-draft.json").read_text(encoding="utf-8"))
        check_schema(plan, TEST_SCHEMA)
        validate_checks(plan)
        evidence = {}
        for mode in ("base", "oracle"):
            result = json.loads((previous / f"evidence/{mode}.json").read_text(encoding="utf-8"))
            if not isinstance(result, dict) or not isinstance(result.get("outcomes"), dict):
                raise CaseError("отсутствуют результаты предыдущей проверки")
            evidence[mode] = result["outcomes"]
        revised = {"fail_to_pass": [], "pass_to_pass": [], "anti_cheat": plan["anti_cheat"]}
        no_preserved_base = "passed" not in evidence["base"].values()
        for group in ("fail_to_pass", "pass_to_pass"):
            for check in plan[group]:
                name = check["id"]
                base = evidence["base"].get(name)
                oracle = evidence["oracle"].get(name)
                if not isinstance(base, str) or not isinstance(oracle, str):
                    raise CaseError("неполный отчёт предыдущей проверки")
                needs_regression = no_preserved_base and group == "pass_to_pass" and base != "passed"
                if not needs_regression and oracle == "passed" and (base == "passed" or base.startswith("failed:")):
                    observed = "pass_to_pass" if base == "passed" else "fail_to_pass"
                    if observed != group:
                        self.event("check_group_corrected", name=name, group=observed)
                    revised[observed].append(check)
                    continue
                self.event("retrying_check", name=name, group=group)
                if name == REVIEW_INTEGRITY:
                    raise CaseError("эталон изменил входные артефакты задачи на ревью")
                prompt = "create_review_check" if self.kind == "review" else "repair_test"
                check["code"] = self.write_check(name, prompt, {
                    **self.check_context(facts, group, check), "base_outcome": base, "oracle_outcome": oracle,
                })
                revised[group].append(check)
        return revised

    def create_dockerfile(self) -> None:
        self.copy_runtime("Dockerfile", "environment/Dockerfile")

    def create_test_script(self) -> None:
        self.copy_runtime("test.sh", "tests/test.sh", executable=True)

    def prepare_solution(self) -> None:
        solution = self.candidate / "solution"
        solution.mkdir()
        name = self.roles.reference
        source_files = self.roles.reference_files
        if name and source_files:
            raise CaseError("переданы два формата эталонного решения")
        if source_files:
            references = {
                transfer_path(filename.removeprefix(self.roles.reference_prefix)): filename
                for filename in source_files
            }
            if not references.keys() <= set(self.targets):
                raise CaseError("эталон содержит файлы за пределами результата задачи")
            if any(path not in self.source_paths and path not in references for path in self.targets):
                raise CaseError("в эталоне отсутствует обязательный новый файл")
        elif name and len(self.targets) == 1:
            references = {self.targets[0]: name}
        else:
            raise CaseError("нужен предоставленный эталон или каталог reference/ для нескольких файлов")
        commands = ["#!/bin/sh", "set -eu"]
        provenance = {}
        for target, source in references.items():
            content = self.source.read(source)
            if not source_files and PurePosixPath(source).suffix != target.suffix:
                tag = {".py": "python|py", ".java": "java", ".json": "json"}.get(target.suffix)
                if tag is not None:
                    text = content.decode("utf-8")
                    blocks = re.findall(rf"(?ms)^```(?:{tag})[ \t]*\r?\n(.*?)^```[ \t]*\r?$", text)
                    if len(blocks) == 1:
                        content = blocks[0].encode("utf-8")
                    elif blocks:
                        raise CaseError("ожидался один блок эталонного кода или отдельный файл")
            if not content.strip():
                raise CaseError("предоставленный эталон пуст")
            if target.suffix == ".json":
                json.loads(content)
            if target.suffix == ".py":
                try:
                    compile(content, str(target), "exec")
                except SyntaxError:
                    raise CaseError("у предоставленного эталона ошибка синтаксиса") from None
            relative = PurePosixPath("files") / target if source_files else PurePosixPath(f"reference{target.suffix}")
            saved = solution / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(content)
            mounted = PurePosixPath("/app") / target
            commands.append(f"mkdir -p {shlex.quote(str(mounted.parent))}")
            commands.append(f"cp {shlex.quote(str(PurePosixPath('/solution') / relative))} {shlex.quote(str(mounted))}")
            provenance[str(target)] = {"source": source, "sha256": sha256(content).hexdigest()}
        solve = solution / "solve.sh"
        solve.write_text("\n".join(commands) + "\n", encoding="utf-8")
        solve.chmod(0o755)
        write_json(self.run_dir / "solution.json", provenance)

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
        path.write_bytes(runtime_asset(self.runtime_language, asset).read_bytes())
        if executable:
            path.chmod(0o755)
