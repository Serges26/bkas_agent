"""The nine preparation steps, in the order used by the case authors."""

import ast
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from difflib import get_close_matches
from functools import cached_property
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path, PurePosixPath
import re
import shlex
from tempfile import TemporaryDirectory
from time import monotonic
import tomllib
from unicodedata import normalize
from zipfile import BadZipFile

from .checks import (
    CHECK_CODE_SCHEMA, CHECK_ID, PLANNED_CHECKS, REGRESSION_PLAN_SCHEMA, REVIEW_CONDITION_SCHEMA, REVIEW_VALUES_BINDING,
    REVIEW_VALUES_SCHEMA, VALUE_SET_OPERATIONS, artifact_guard, code_body, declared_report_arrays,
    explicit_review_alternatives,
    invoke_standalone_check, java_check, javascript_check, javascript_project_imports,
    PythonBindingError, bind_python_check, python_default_check, python_import, python_stub, python_stub_defaults,
    python_test_binding,
    review_assertions, review_condition, review_script,
    PYTHON_CALL_SCHEMA, literal_call_expectation, python_call_check, python_call_observation, python_call_scenario,
    require_expected_exception, retain_identity_input, review_spec, review_values_condition,
    single_report_record, validate_python_assertion,
)
from .coverage import assess_claim, extra_exceptions, matching_call, reconcile_gaps, review_probe
from .design import MEASUREMENTS, design_check, record_failure, validate_design_state, verify_script
from .generation import bound_context, public_python_context, split_script
from .format import (
    DEFAULT_AUTHOR_NAME, DIFFICULTY_LEVELS, check_plan, package_snapshot, parse_config, section, validate_package,
    write_config,
)
from .inputs import CaseError, Input, context_paths, new_file_from_context, transfer_path
from .native import (
    FAILURE_MARKER, NATIVE_IMAGE_SCHEMA, NATIVE_LAYOUT_SCHEMA, SUCCESS_MARKER,
    native_check, native_dockerfile, native_runner, resolve_native_image, validate_native_check,
)
from .ollama import ModelError, Ollama, STRING, STRINGS, check_schema, record
from .obligations import observations_for
from .project import project_manifests, runtime_strategy
from .python_evidence import ExampleConflict
from .python_instruments import compile_instrument
from .python_operations import compile_measurement, compile_observation
from .python_source import exclusion_list, source_check
from .provenance import (
    code_snapshot, environment_snapshot, file_digest, input_snapshot, json_digest, ollama_digest, write_json,
)
from .quality import consumed_targets, criterion_expectation, java_preflight, native_observation, public_requirements
from .review import (
    FINDING_OBLIGATION, SOURCE_FRAGMENT_CONDITION, TEXT_REPORT_CONDITION, UNSUPPORTED_LITERAL,
    ReportContract, verified_finding_count,
)
from .solution import read_solution
from .source_contract import (
    REPORT_SUFFIX, named_path, numbered_excerpt, public_excerpt, public_patch_paths, reconcile_report,
    report_evidence, resolve_source_language, source_language_signals, target_action,
)

ASSETS = Path(__file__).parent
MAX_ATTEMPTS = 3
MODEL_TRANSPORT_ERRORS = {"model_unavailable", "model_http_server"}
RECOVERABLE_MODEL_ERRORS = MODEL_TRANSPORT_ERRORS | {
    "model_schema", "model_incomplete", "model_min_items", "model_max_items",
}
BUILTIN_RUNTIMES = {"python", "java", "javascript"}
REVIEW_INTEGRITY = "review_inputs_preserved"
REVIEW_CARDINALITY = "review_report_cardinality"
REVIEW_SOURCE_LINK = "review_source_linkage"
CASE_SCHEMA = record(
    language=STRING,
    task_kind={"type": "string", "enum": ["code", "review"]},
    title=STRING, targets=STRINGS,
    report_format={"type": "string", "enum": ["markdown", "json", "text", "unspecified"]},
    report_path=STRING,
)
SECTION_ROLE = {"type": "string", "enum": ["requirement", "constraint", "example", "background"]}
LANGUAGE_NAMES = {"python": "Python", "java": "Java", "javascript": "JavaScript", "typescript": "TypeScript", "sql": "SQL"}
INPUT_FORMAT_HEADING = re.compile(
    r"^(?:требования к запросу|формат (?:запроса|входных данных|входа)|"
    r"(?:input|request) (?:format|requirements))$", re.I,
)
DIFF_TRANSPORT_LINE = re.compile(
    r"^\s*(?:the input (?:is )?(?:supplied|provided) as (?:a )?(?:git )?diff"
    r"|входн\w* данн\w* предоставля\w* в (?:виде|формате) (?:git )?(?:diff|дифф\w*))[.!]?\s*$",
    re.I,
)
FINDINGS_EXAMPLE_HEADING = re.compile(
    r"^(?:примеры? (?:\w+ )?замечани\w*|(?:examples?|samples?) (?:of )?(?:review )?findings)$", re.I,
)
FIX_EXAMPLE_HEADING = re.compile(r"^(?:примеры? исправлен\w*|(?:examples?|samples?) (?:of )?fixes)\b", re.I)
NORMATIVE_SENTENCE = re.compile(
    r"\b(?:must|shall|required|do not|долж\w*|обязатель\w*|укажи\w*|сохран\w*|запиш\w*)\b", re.I,
)
CHAT_DELIVERY = re.compile(
    r"\b(?:в чате|in (?:the )?chat|(?:верни(?:те)?|return|reply)\b[^\n]{0,70}\b(?:блок\w*|block))\b", re.I,
)
CHAT_BLOCK_LINE = re.compile(
    r"^((?:верни(?:те)?|return|reply)\b.*?)\s+(?:in (?:a |one )?(?:single )?(?:code|Markdown(?: code)?) block"
    r"|(?:в )?(?:одним |единым |одном )?блок(?:ом|е)(?: кода)?)[.!]?$", re.I,
)
SOURCE_FILE_SUFFIXES = {".py", ".java", ".js", ".jsx", ".ts", ".tsx", ".kt", ".go", ".rs", ".sql",
                        ".scala", ".c", ".cc", ".cpp", ".cs", ".rb", ".sh", ".bash", ".php"}
SOURCE_FENCE_LANGUAGES = {suffix[1:] for suffix in SOURCE_FILE_SUFFIXES} | {
    "python", "javascript", "typescript", "kotlin", "rust",
}
LANGUAGE_LABELS = {
    **{name: name for name in LANGUAGE_NAMES}, "js": "javascript", "ts": "typescript", "py": "python",
    **{name: name for name in ("kotlin", "scala", "groovy", "go", "rust", "c", "c++", "c#", "ruby", "php", "swift")},
    "golang": "go", "csharp": "c#", "cpp": "c++", "cxx": "c++", "rs": "rust",
}
LANGUAGE_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?:(?:для|for)\s+)?\*\*([^*]+)\*\*\s*:", re.I)
RULE_DECISION = record(
    role={"type": "string", "enum": ["public", "internal", "irrelevant", "conflict", "unsupported"]},
    reason=STRING,
)
INTERNAL_ARTIFACT = re.compile(r"\b(?:oracle|verifier|reward(?:\.txt)?|tests/test\.sh|solution/solve\.sh)\b", re.I)
PRIVATE_RULE = re.compile(
    r"\b(?:hidden (?:tests?|checks?)|reference solution|internal scoring|"
    r"скрыт\w* (?:тест\w*|проверк\w*)|эталонн\w* решени\w*)\b", re.I,
)
RULE_DISCLOSURE_ACTION = re.compile(
    r"^\s*(?:(?:[-*+]|\d+[.)])\s+)?(?:include|copy|publish|reveal|share|expose|"
    r"включ\w*|скопиру\w*|опублику\w*|раскро\w*|покаж\w*)\s", re.I,
)
PUBLIC_RULE_DESTINATION = re.compile(r"\b(?:instruction\.md|tested agent|проверяем\w+ агент\w*)\b", re.I)
EXTRA_PACKAGE_ARTIFACT = re.compile(
    r"\b(?:basket|package)\s+(?:must|shall)\s+(?:include|contain)\b[^\n]*"
    r"\b(?:additional|new)\b[^\n]*\b(?:file|directory)\b"
    r"|\bкорзин\w*\s+должн\w*\s+содержать\b[^\n]*"
    r"\b(?:дополнительн\w*|нов\w*)\b[^\n]*\b(?:файл\w*|каталог\w*)\b",
    re.I,
)
CHECK_SCHEMA = record(id=STRING, requirements=STRINGS, criterion=STRING, code=STRING)
TEST_SCHEMA = record(
    fail_to_pass={"type": "array", "items": CHECK_SCHEMA},
    pass_to_pass={"type": "array", "items": CHECK_SCHEMA},
    anti_cheat=STRINGS,
)
CHECK_GROUPS = ("fail_to_pass", "pass_to_pass")
STAGES = (
    "study_case", "study_rules", "write_instruction", "prepare_repository", "create_tests",
    "create_dockerfile", "create_test_script", "prepare_solution", "write_task_config",
)


def runtime_asset(language: str, filename: str) -> Path:
    runtime = ASSETS / "runtime"
    if language == "java" and filename != "runner.py":
        runtime /= "java17"
    if language == "javascript" and filename == "Dockerfile":
        runtime /= "node22"
    return runtime / filename


def file_delivery(line: str, targets) -> str | None:
    """Translate a standalone request to paste a source file into a file deliverable."""
    match = re.fullmatch(
        r"(?:полный текст файла|(?:the )?(?:full|complete) (?:contents? of )?file)\s+"
        r"`?([\w./+-]+)`?\s+(?:в (?:одном|едином) блоке(?: кода)?|in (?:one|a single) (?:code )?block)"
        r"(?:\s+`{3}[\w+#.-]*)?[.!]?", line.strip(), re.I,
    )
    if match:
        paths = [PurePosixPath(t) for t in targets]
        selected = [p for p in paths if match[1] in (str(p), p.name) and p.suffix in SOURCE_FILE_SUFFIXES]
        if len(selected) == 1:
            return f"Сохрани полный текст файла `{selected[0]}` без обрамляющего Markdown-блока."
    return None


def contract_paragraphs(document: str) -> list[str]:
    paragraphs = []
    for paragraph in re.split(r"\n[ \t]*\n", "\n".join(document.splitlines()).strip()):
        heading, newline, body = paragraph.partition("\n")
        if newline and re.match(r" {0,3}#{1,6}\s", heading) and re.match(r" {0,3}(?:`{3,}|~{3,})", body):
            paragraphs.extend((heading, body))
        elif paragraph.strip():
            paragraphs.append(paragraph)
    return paragraphs


def rule_fragments(document: str):
    heading = ""
    lines = []
    fence = ""
    for line in document.splitlines():
        marker = re.match(r" {0,3}(`{3,}|~{3,})(.*)", line)
        if fence:
            lines.append(line)
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        is_heading = re.match(r" {0,3}#{1,6}\s", line)
        boundary = is_heading or marker or not line.strip() or re.match(r"(?:[-*+] |\d+[.)] )", line)
        if boundary and lines:
            yield heading, "\n".join(lines)
            lines = []
        if is_heading:
            heading = line
            yield heading, heading
        elif line.strip():
            lines.append(line)
            if marker:
                fence = marker[1]
    if lines:
        yield heading, "\n".join(lines)


def with_lf(value: str) -> str:
    return value.rstrip() + "\n"


def canonical_language(value: str) -> str:
    language = " ".join(value.casefold().split())
    return LANGUAGE_LABELS.get(language, language)


def repository_path_key(path: PurePosixPath) -> str:
    return normalize("NFC", str(path).casefold())


def markdown_lines(body: str):
    fence = ""
    for line in body.splitlines():
        marker = re.match(r" {0,3}(`{3,}|~{3,})(.*)", line)
        if marker:
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        yield line, bool(fence or marker)


def review_language_criteria(body: str, language: str) -> str:
    lines = []
    omitted_indent = None
    for line, in_fence in markdown_lines(body):
        indent = len(line[:len(line) - len(line.lstrip(" \t"))].expandtabs(4))
        if omitted_indent is not None:
            if not line.strip():
                lines.append(line)
                continue
            if indent > omitted_indent:
                continue
            omitted_indent = None
        match = LANGUAGE_BULLET.match(line) if not in_fence else None
        if match:
            labels = re.split(r"\s*(?:/|,)\s*", match[1].casefold().strip())
            names = [LANGUAGE_LABELS.get(label) for label in labels]
            if all(names) and language not in names:
                omitted_indent = indent
                continue
        lines.append(line)
    return "\n".join(lines)


def review_task_body(sections: dict[str, str], roles: dict[str, str], *, reconstructed: bool, language: str) -> str:
    paragraphs = []
    omitted_level = fix_examples_level = None
    findings_example = False
    for key, fragment in sections.items():
        heading = re.match(r" {0,3}(#{1,6})\s+([^\n]+)", fragment)
        if heading:
            level = len(heading[1])
            title = " ".join(re.findall(r"[^\W_]+", heading[2].casefold()))
            if omitted_level is not None and level <= omitted_level:
                omitted_level = None
                findings_example = False
            if fix_examples_level is not None and level <= fix_examples_level:
                fix_examples_level = None
            if omitted_level is None:
                replaced_diff_description = (
                    reconstructed and INPUT_FORMAT_HEADING.fullmatch(title)
                    and re.search(r"\b(?:diff|дифф)\b", fragment, re.I)
                )
                findings_example = bool(FINDINGS_EXAMPLE_HEADING.fullmatch(title))
                background_role = title in {"роль", "role"} and roles[key] == "background"
                if background_role or replaced_diff_description or findings_example:
                    omitted_level = level
                elif FIX_EXAMPLE_HEADING.match(title):
                    fix_examples_level = level
        if omitted_level is not None:
            if heading:
                fragment = fragment.partition("\n")[2]
            if findings_example and roles[key] not in {"constraint", "requirement"}:
                fragment = " ".join(
                    sentence for sentence in re.split(r"(?<=[.!?])\s+", fragment)
                    if NORMATIVE_SENTENCE.search(sentence) and not re.search(
                        r"^\s*(?:for example|example|sample|например|пример)\b", sentence, re.I,
                    )
                ) if not fragment.lstrip().startswith(("```", "~~~")) else ""
            elif roles[key] not in {"constraint", "requirement"}:
                fragment = ""
            fragment = "\n".join(line for line in fragment.splitlines() if not (
                reconstructed and DIFF_TRANSPORT_LINE.fullmatch(line)
            ))
        if not fragment.strip():
            continue
        fence = re.match(r" {0,3}(?:`{3,}|~{3,})[ \t]*(\w+)", fragment)
        if (fix_examples_level is not None and roles[key] == "example" and fence
                and fence[1].casefold() in SOURCE_FENCE_LANGUAGES):
            continue
        paragraphs.append(fragment)
    body = "\n\n".join(paragraphs)
    if language in LANGUAGE_NAMES:
        body = re.sub(r"(\[(?:Язык|Language)\s*:\s*)\{[^{}\n]+\}(\])", rf"\g<1>{language}\2", body, flags=re.I)
        body = review_language_criteria(body, language)
    return body


def validate_checks(plan: dict) -> None:
    for group, minimum in (("fail_to_pass", 2), ("pass_to_pass", 1)):
        if len(plan[group]) < minimum:
            raise CaseError(f"неподходящее число проверок в {group}")
    validate_check_entries(plan)


def validate_check_entries(plan: dict) -> None:
    identifiers = set()
    for group in CHECK_GROUPS:
        for check in plan[group]:
            name = check["id"]
            if not CHECK_ID.fullmatch(name) or name in identifiers:
                raise CaseError("недопустимый или повторяющийся идентификатор проверки")
            identifiers.add(name)
            if not check["requirements"] or not all(item.strip() for item in check["requirements"]):
                raise CaseError(f"проверка {name} не привязана к требованиям")
            if not check["criterion"].strip():
                raise CaseError(f"проверка {name} не содержит критерия")


class CheckAuthoringError(CaseError):
    """The writer failed to produce a complete, validated script or predicate."""


class CoverageUnresolved(CaseError):
    """An audit completed but found obligations that still need checks."""


class StageRetryError(CaseError):
    """The stage can try another answer to a specific public prompt."""

    def __init__(self, reason: str, prompt: str):
        super().__init__(reason)
        self.prompt = prompt


def recoverable_stage_error(exc: Exception) -> bool:
    return isinstance(exc, StageRetryError) or isinstance(exc, ModelError) and exc.code in RECOVERABLE_MODEL_ERRORS


def propagate_model_failure(exc: Exception) -> None:
    """Local content repair cannot fix transport, configuration or a full input window."""
    if isinstance(exc, ModelError) and exc.code in MODEL_TRANSPORT_ERRORS | {"model_http", "model_context"}:
        raise exc


class Build:
    def __init__(
        self, source: Input, run_dir: Path, metadata: Path | None, extra_rules: list[Path],
        model: Ollama, retry_from: Path | None = None, *, debug: bool = False,
    ):
        self.source = source
        self.run_dir = run_dir
        self.candidate = run_dir / "candidate"
        self.metadata_path = metadata
        self.extra_rules = extra_rules
        self.model = model
        self.retry_from = retry_from
        self.debug = debug
        self.stage = None
        self.stage_retry = None
        self.failed_prompt = None
        self.resumed_coverage = None
        self.pending_repairs = {}
        self.check_designs = {}
        self.regrouping = None

    def event(self, event: str, **fields) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "stage": self.stage,
            "event": event,
            **fields,
        }
        with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run(
        self, *, analysis_only: bool = False, write_instruction: bool = False, prepare_repository: bool = False,
    ) -> Path:
        self.full_build = not analysis_only
        self.run_dir.mkdir(parents=True, exist_ok=False)
        if not analysis_only or write_instruction or prepare_repository:
            self.candidate.mkdir()
        self.event("run_started", model=self.model.model, num_ctx=self.model.num_ctx, debug=self.debug)
        self.update_run_manifest(
            version=1, input=self.input_identity, code=self.code_identity,
            model=self.model_identity, platform=environment_snapshot(),
            retry_from=str(self.retry_from) if self.retry_from else None,
        )
        stages = STAGES[:4 if prepare_repository else 3 if write_instruction else 2] if analysis_only else STAGES
        for index, stage in enumerate(stages, start=1):
            self.run_stage(index, stage)
        self.stage = None
        if analysis_only:
            if prepare_repository:
                repository = "candidate/environment/repo"
                self.event("repository_prepared", next_stage=STAGES[4], repository=repository)
                write_json(self.run_dir / "status.json", {
                    "status": "repository_prepared", "next_stage": STAGES[4], "repository": repository,
                })
            elif write_instruction:
                instruction = "candidate/instruction.md"
                self.event("instruction_created", next_stage=STAGES[3], instruction=instruction)
                write_json(self.run_dir / "status.json", {
                    "status": "instruction_created", "next_stage": STAGES[3], "instruction": instruction,
                })
            else:
                self.event("analysis_completed", next_stage=STAGES[2])
                write_json(self.run_dir / "status.json", {"status": "analyzed", "next_stage": STAGES[2]})
            return self.run_dir
        self.event("candidate_created")
        write_json(self.run_dir / "status.json", {"status": "candidate"})
        return self.candidate

    def run_stage(self, index: int, stage: str) -> None:
        self.stage = stage
        self.stage_retry = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.failed_prompt = None
            start = monotonic()
            self.event("started", step=index, attempt=attempt)
            write_json(self.run_dir / "status.json", {
                "status": "running", "stage": stage, "step": index, "attempt": attempt,
            })
            try:
                getattr(self, stage)()
            except KeyboardInterrupt:
                self.event("interrupted", step=index, attempt=attempt)
                write_json(self.run_dir / "status.json", {
                    "status": "interrupted", "stage": stage, "step": index, "attempt": attempt,
                    "code": "interrupted", "reason": "прервано пользователем",
                })
                raise
            except (OSError, ValueError, BadZipFile, KeyError, TypeError, RecursionError, OverflowError) as exc:
                detail = str(exc) if isinstance(exc, CaseError) else f"ошибка обработки ({type(exc).__name__})"
                code = getattr(exc, "code", "case_rejected" if isinstance(exc, CaseError) else "processing_error")
                diagnosis = {"stage": stage, "step": index, "attempt": attempt, "code": code, "reason": detail}
                if attempt < MAX_ATTEMPTS and recoverable_stage_error(exc):
                    self.stage_retry = {
                        "attempt": attempt + 1, "reason": detail, "prompt": getattr(exc, "prompt", self.failed_prompt),
                    }
                    self.event("stage_retry_scheduled", step=index, attempt=attempt,
                               next_attempt=attempt + 1, reason=detail, code=code)
                    write_json(self.run_dir / "status.json", {"status": "retrying", **diagnosis})
                    continue
                self.event("failed", step=index, attempt=attempt, code=code, reason=detail)
                write_json(self.run_dir / "status.json", {"status": "failed", **diagnosis})
                raise CaseError(f"шаг {index} ({stage}): {detail}") from None
            self.event("completed", step=index, attempt=attempt, duration_sec=round(monotonic() - start, 3))
            self.stage_retry = None
            return

    @cached_property
    def code_identity(self) -> dict[str, str]:
        return code_snapshot(ASSETS)

    @cached_property
    def input_identity(self) -> dict:
        return {
            "source": input_snapshot(self.source),
            "external_metadata": file_digest(self.metadata_path)
            if self.metadata_path is not None and self.metadata_path.is_file() else None,
            "external_rules": [file_digest(path) if path.is_file() else None for path in self.extra_rules],
        }

    @cached_property
    def model_identity(self) -> dict:
        return {
            "tag": self.model.model,
            "digest": ollama_digest(self.model.url, self.model.model) if isinstance(self.model, Ollama) else None,
            "backend": "ollama" if isinstance(self.model, Ollama) else "test_double",
            "endpoint": getattr(self.model, "url", None), "num_ctx": self.model.num_ctx,
            "auto_context": getattr(self.model, "grow_analysis_context", None),
            "temperature": 0, "think": False,
        }

    def update_run_manifest(self, **fields) -> None:
        path = self.run_dir / "run-manifest.json"
        previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        write_json(path, {**previous, **fields})

    def ask(self, values: dict, schema: dict, *, output: int = 2048) -> dict:
        return self.ask_prompt(self.stage, values, schema, output=output)

    def ask_prompt(self, stage: str, facts: dict, schema: dict | None, *, output: int) -> dict | str:
        if not self.run_dir.is_dir():
            return self.model.ask(stage, facts, schema, self.event, output=output)
        if self.stage_retry and self.stage_retry["prompt"] == stage:
            facts = {**facts, "stage_retry": {
                "attempt": self.stage_retry["attempt"], "reason": self.stage_retry["reason"],
            }}
        # Public analysis can reuse compatible responses. Generated checks use their own checkpoint.
        reusable = stage in {"study_case", "study_rules", "extract_case_contract", "plan_native_checks"}
        cache = self.run_dir / "model-checkpoints"
        key = None
        if reusable or self.debug:
            key = json_digest({
                "prompt": stage, "facts": facts, "schema": schema, "output": output,
                "model": self.model_identity, "code": self.code_identity,
            })
            cache.mkdir(exist_ok=True)
        previous = None
        if reusable and self.stage_retry and (cache / f"{key}.json").is_file():
            previous = cache / f"{key}.json"
        elif reusable and self.retry_from and self.model_identity["digest"] is not None:
            previous = self.retry_from / cache.name / f"{key}.json"
        if previous is not None:
            try:
                saved = json.loads(previous.read_text(encoding="utf-8"))
                if not isinstance(saved, dict) or "error" in saved:
                    raise CaseError("сохранённый запрос завершился с ошибкой")
                response = saved["response"]
                if schema is not None:
                    check_schema(response, schema)
                elif not isinstance(response, str) or not response.strip():
                    raise CaseError("пустой сохранённый ответ")
            except (OSError, ValueError, KeyError, TypeError):
                self.event("model_checkpoint_missed", prompt=stage, request=key)
            else:
                write_json(cache / previous.name, {"prompt": stage, "response": response})
                self.event("model_checkpoint_reused", prompt=stage, request=key)
                return response
        try:
            response = self.model.ask(stage, facts, schema, self.event, output=output)
        except CaseError as exc:
            self.failed_prompt = stage
            if self.debug:
                diagnostic = {"prompt": stage, "error": str(exc)}
                if isinstance(exc, ModelError) and exc.response is not None:
                    diagnostic["response"] = exc.response
                write_json(cache / f"{key}.json", diagnostic)
            raise
        if key is not None:
            write_json(cache / f"{key}.json", {"prompt": stage, "response": response})
        return response

    @cached_property
    def confirmed_metadata(self) -> dict:
        if self.metadata_path is not None:
            if not self.metadata_path.is_file():
                raise CaseError("файл, указанный в --metadata, отсутствует")
            return parse_config(self.metadata_path)
        if self.roles.metadata is None:
            return {}
        try:
            return tomllib.loads(self.source.text(self.roles.metadata))
        except (tomllib.TOMLDecodeError, UnicodeError) as exc:
            raise CaseError(f"невалидные метаданные в {self.roles.metadata}") from exc

    @cached_property
    def provided_metadata(self) -> dict:
        config = self.confirmed_metadata
        return section(config, "metadata") if "metadata" in config else {}

    def study_case(self) -> None:
        self.roles = self.source.identify()
        self.raw_task = self.source.text(self.roles.task)
        if not self.raw_task.strip():
            raise CaseError("пустая постановка задачи")
        self.raw_context = self.source.text(self.roles.context) if self.roles.context else ""
        repository_paths = [name.removeprefix(self.roles.repository_prefix) for name in self.roles.repository]
        numbered_diff = self.raw_context.startswith("oldPath: <old_file_not_found>")
        reconstructed = None
        if numbered_diff:
            original, target = context_paths(self.raw_context, root=self.roles.context_root)
            _, reconstructed = new_file_from_context(self.raw_context, root=self.roles.context_root)
            existing = self.roles.repository_prefix + target.as_posix()
            if existing in self.roles.repository and self.source.read(existing) != reconstructed:
                raise CaseError(f"противоречащие версии стартового файла: {existing} и {self.roles.context}")
            repository_paths = sorted(set(repository_paths) | {str(target)})
        self.case_source_paths = repository_paths
        self.numbered_source = numbered_diff
        write_json(self.run_dir / "inventory.json", {
            "files": [asdict(entry) for entry in self.source.entries.values()],
            "roles": asdict(self.roles),
            "source_paths": repository_paths,
            "recovered_file": {
                "source": self.roles.context, "original_path": str(original), "target_path": str(target),
                "context_root": self.roles.context_root,
            } if numbered_diff else None,
        })
        confirmed_language = ""
        if self.roles.metadata is not None or self.metadata_path is not None:
            try:
                language = self.provided_metadata.get("language")
                if isinstance(language, str):
                    confirmed_language = canonical_language(language)
            except CaseError as exc:
                if self.full_build:
                    raise
                self.event("source_metadata_unavailable", reason=str(exc))
        inventory_signals = source_language_signals(repository_paths, "starter")
        patch_signals = source_language_signals(public_patch_paths(self.raw_context), "diff", artifact=self.roles.context)
        self.public_documents = {self.roles.task: self.raw_task}
        if self.roles.context and not numbered_diff:
            self.public_documents[self.roles.context] = self.raw_context
        previews, preview_spans = {}, {}
        budget = self.model.num_ctx // 8
        candidates = sorted(
            self.roles.repository,
            key=lambda name: (PurePosixPath(name).name not in self.raw_task, name),
        )
        for name in candidates:
            if self.source.entries[name].size > 1_000_000:
                continue
            path = name.removeprefix(self.roles.repository_prefix)
            linked_document = (
                PurePosixPath(path).suffix.casefold() in {".json", ".txt", ".md", ".rst", ".yaml", ".yml"}
                and named_path(self.raw_task, path)
            )
            if not budget and not linked_document:
                continue
            contents = self.source.read(name, limit=1_000_000)
            if PurePosixPath(path).suffix.casefold() in {".diff", ".patch", ".txt"}:
                patch_signals.extend(source_language_signals(
                    public_patch_paths(contents.decode("utf-8-sig", errors="replace")), "diff", artifact=path,
                ))
            if linked_document and b"\0" not in contents:
                try:
                    self.public_documents[name] = contents.decode("utf-8-sig")
                except UnicodeError:
                    pass
            fragment, spans = public_excerpt(path, contents, min(budget, 1600), self.raw_task)
            if fragment:
                previews[path] = fragment
                preview_spans[path] = spans
                budget = max(0, budget - len(fragment.encode("utf-8")))
        if numbered_diff and str(target) not in previews:
            excerpt, spans = public_excerpt(str(target), reconstructed, min(budget, 1600), self.raw_task)
            if excerpt:
                previews[str(target)] = excerpt
                preview_spans[str(target)] = spans
        materials = {
            "task_name": self.roles.task, "task_text": self.raw_task,
            "context_name": self.roles.context, "context": self.raw_context,
            "context_type": (
                "complete_numbered_new_file" if numbered_diff
                else "provided_context" if self.raw_context.strip() else "absent"
            ),
            "repo_paths": repository_paths, "source_excerpts": previews, "source_excerpt_lines": preview_spans,
            "confirmed_source_language": confirmed_language,
            "source_language_signals": [*patch_signals, *inventory_signals][:24],
        }
        self.spec = self.ask(materials, CASE_SCHEMA)
        kind = self.spec["task_kind"]
        if kind == "review":
            primary = patch_signals or [
                item for item in inventory_signals if named_path(self.raw_task, item["path"])
            ]
        else:
            primary = source_language_signals(
                (path for path in self.spec["targets"] if named_path(self.raw_task, path.removeprefix("/app/"))),
                "requested_output",
            )
        proposed = canonical_language(self.spec["language"])
        try:
            decision = resolve_source_language(kind, proposed, confirmed_language, primary, inventory_signals)
        except CaseError as exc:
            write_json(self.run_dir / "case-spec.json", {
                **self.spec, "source_task": self.raw_task, "conflict": str(exc),
                "language_evidence": {"suggested": proposed, "confirmed": confirmed_language,
                                      "primary": primary, "inventory": inventory_signals},
            })
            raise
        self.spec["language"] = decision["language"]
        self.spec["language_evidence"] = decision
        if proposed != decision["language"]:
            self.event("source_language_resolved", suggested=proposed, language=decision["language"],
                       basis=decision["basis"])
        language = decision["language"]
        report_path = self.spec.pop("report_path")
        if self.spec["task_kind"] == "review":
            self.model_report_path = report_path
            evidence = report_evidence(self.public_documents)
            self.spec["report_evidence"] = evidence
            try:
                report_path, self.spec["report_format"] = reconcile_report(
                    self.public_documents, report_path, self.spec["report_format"], evidence,
                )
            except CaseError as exc:
                write_json(self.run_dir / "case-spec.json", {**self.spec, "source_task": self.raw_task, "conflict": str(exc)})
                raise
            self.spec["targets"] = [report_path]
        self.spec["targets"] = [target.removeprefix("/app/") for target in self.spec["targets"]]
        if numbered_diff:
            self.spec["targets"] = [
                str(target) if name == str(original) else name
                for name in self.spec["targets"]
            ]
        self.target_actions = {name: target_action(self.public_documents, name) for name in self.spec["targets"]}
        self.spec["target_actions"] = self.target_actions
        documents = {"task": self.raw_task}
        if self.raw_context.strip() and not numbered_diff:
            documents["context"] = self.raw_context
        sections = {}
        for name, document in documents.items():
            sections[name] = {
                f"{name}_{number}": paragraph
                for number, paragraph in enumerate(contract_paragraphs(document), 1)
            }
        contract_sources = {key: value for document in sections.values() for key, value in document.items()}
        contract = self.extract_case_contract(materials, sections, contract_sources)
        roles = contract.pop("section_roles")
        for key, paragraph in sections["task"].items():
            heading, _, body = paragraph.partition("\n")
            match = re.fullmatch(r" {0,3}#{1,6}\s+(.+)", heading)
            if (self.spec["task_kind"] == "code" and not (match and NORMATIVE_SENTENCE.search(heading))
                    and file_delivery(body if match else paragraph, self.spec["targets"])):
                roles[key] = "background"
                continue
            if not match:
                continue
            title = match[1].casefold()
            words = " ".join(re.findall(r"[^\W_]+", title))
            if body.strip() and words in {"задача", "цель", "task", "objective", "goal"}:
                contract["goal"] = body.strip()
            # A heading can specify the required format of the illustration below it.
            if not body and roles[key] in {"background", "example"} and re.search(
                r"\((?:с указанием|укажите|указать|include|specify|provide)\s+[^)]+\)", title,
            ):
                roles[key] = "requirement"
        self.spec.update(contract, requirements=[
            paragraph for key, paragraph in contract_sources.items() if roles[key] == "requirement"
        ], constraints=[
            paragraph for key, paragraph in contract_sources.items() if roles[key] == "constraint"
        ])
        self.context_conditions = [
            paragraph for key, paragraph in sections.get("context", {}).items()
            if roles[key] in {"requirement", "constraint"}
        ]
        self.task_sections = sections["task"]
        self.section_roles = roles
        use_source = not self.spec["requirements"]
        if use_source:
            self.event("contract_source_fallback")
        write_json(self.run_dir / "case-spec.json", {
            **self.spec, "source_task": self.raw_task, "contract_status": "partial" if use_source else "grounded",
            "section_roles": roles, "source_sections": sections,
        })
        if not self.spec["targets"]:
            raise StageRetryError("ответ не содержит целевых файлов проверяемого результата", "study_case")
        if not self.spec["goal"].strip():
            raise StageRetryError("ответ не выделил цель из исходной постановки", "extract_case_contract")
        if self.spec["ambiguities"]:
            raise CaseError("в исходной постановке есть существенные неоднозначности, см. case-spec.json")
        self.validate_targets()

    def extract_case_contract(self, materials: dict, sections: dict, sources: dict) -> dict:
        batches = [{}]
        limit = self.model.num_ctx // 2
        volume = 0
        for key, paragraph in sources.items():
            if batches[-1] and volume + len(paragraph) > limit:
                batches.append({})
                volume = 0
            batches[-1][key] = paragraph
            volume += len(paragraph)
        contract = {"goal": "", "ambiguities": [], "section_roles": {}}
        for index, batch in enumerate(batches, 1):
            context = {**materials, "task_text": sections["task"], "case": self.spec}
            if "context" in sections:
                context["context"] = sections["context"]
            if len(batches) > 1:
                context = {
                    "case": self.spec, "repo_paths": materials["repo_paths"],
                    "task_text": {key: value for key, value in batch.items() if key.startswith("task_")},
                    "context": {key: value for key, value in batch.items() if key.startswith("context_")},
                    "batch": {"index": index, "total": len(batches), "previous_goal": contract["goal"]},
                }
            schema = record(goal=STRING, ambiguities=STRINGS, section_roles=record(**dict.fromkeys(batch, SECTION_ROLE)))
            result = self.ask_prompt("extract_case_contract", context, schema, output=2048)
            contract["goal"] = contract["goal"] or result["goal"]
            contract["section_roles"].update(result["section_roles"])
            contract["ambiguities"] = list(dict.fromkeys([*contract["ambiguities"], *result["ambiguities"]]))
        return contract

    def validate_targets(self) -> None:
        self.targets = [transfer_path(name) for name in self.spec["targets"]]
        repository_paths = self.case_source_paths
        if len({repository_path_key(path) for path in self.targets}) != len(self.targets):
            raise StageRetryError("целевые файлы дублируются", "study_case")
        for path in self.targets:
            action = self.target_actions[str(path)]["action"]
            if action == "unsupported":
                raise CaseError(f"удаление, перенос или переименование результата пока не поддерживается: {path}")
            if action == "modify" and str(path) not in repository_paths:
                alternatives = get_close_matches(str(path), repository_paths, n=3)
                detail = f". Близкие пути: {', '.join(alternatives)}" if alternatives else ""
                raise CaseError(f"в задании требуется изменить отсутствующий файл {path}{detail}")
            if action == "create" and str(path) in repository_paths:
                raise CaseError(f"в задании требуется создать уже существующий файл {path}")
        if self.spec["task_kind"] == "review":
            if self.targets[0].suffix.casefold() not in REPORT_SUFFIX.values():
                raise CaseError("для ревью требуется один файл отчёта JSON, Markdown или TXT")
            if str(self.targets[0]) in repository_paths and self.target_actions[str(self.targets[0])]["action"] != "modify":
                raise CaseError("файл отчёта совпадает с входным файлом для ревью")

    def study_rules(self) -> None:
        self.rules = (ASSETS / "prompts/bkas-1.1.md").read_text(encoding="utf-8")
        supplied = {name: self.source.text(name) for name in self.roles.rules}
        for index, file in enumerate(self.extra_rules, 1):
            if file.stat().st_size > 65_536:
                raise CaseError("внешняя инструкция превышает допустимый размер")
            supplied[f"external_{index}"] = file.read_text(encoding="utf-8")
        self.language = self.spec["language"]
        self.kind = self.spec["task_kind"]
        self.runtime_language = "python" if self.kind == "review" else self.language
        fragments = {}
        for source, contents in supplied.items():
            for heading, text in rule_fragments(contents):
                fragments[f"rule_{len(fragments) + 1}"] = {"source": source, "heading": heading, "text": text}
        case = {
            **{key: self.spec[key] for key in ("goal", "task_kind", "language", "report_format", "targets")},
            "source_paths": self.case_source_paths,
        }
        report = {
            "bkas_rules": self.rules, "case_rules": [],
            "sources": list(supplied), "decisions": [], "conflicts": [],
            "unsupported": [], "case": case, "instruction_ready": False,
            "test_runtime": {
                "language": self.runtime_language,
                "supported": True if self.runtime_language in BUILTIN_RUNTIMES else None,
                "strategy": "builtin" if self.runtime_language in BUILTIN_RUNTIMES else "native",
            },
        }
        try:
            decisions = {}
            if fragments:
                decisions = self.ask(
                    {
                        "case": case, "task_text": self.raw_task, "context_conditions": self.context_conditions,
                        "bkas_rules": self.rules, "case_rules": fragments,
                    },
                    record(**dict.fromkeys(fragments, RULE_DECISION)),
                )
            classified = [{**fragment, **decisions[key], "id": key} for key, fragment in fragments.items()]
            for item in classified:
                rule = item["text"]
                private = PRIVATE_RULE.search(rule) or INTERNAL_ARTIFACT.search(rule)
                destination = PUBLIC_RULE_DESTINATION.search(rule)
                if private and destination and private.start() < destination.start() and RULE_DISCLOSURE_ACTION.match(rule):
                    item.update(role="conflict", reason="Правило требует раскрыть артефакты оценки в публичной инструкции.")
                elif EXTRA_PACKAGE_ARTIFACT.search(rule) and not private:
                    item.update(
                        role="unsupported",
                        reason="Сборщик не создаёт произвольные дополнительные файлы или каталоги корзины.",
                    )
            self.case_rules = [item["text"] for item in classified if item["role"] == "public"]
            conflicts = [item for item in classified if item["role"] == "conflict"]
            unsupported = [item for item in classified if item["role"] == "unsupported"]
            report.update(case_rules=self.case_rules, decisions=classified, conflicts=conflicts, unsupported=unsupported)
            if conflicts:
                raise CaseError("противоречие между постановкой и применимыми инструкциями, см. applicable-rules.json")
            if unsupported:
                raise CaseError("правила требуют неподдерживаемых изменений корзины, см. applicable-rules.json")
            for item in classified:
                if item["role"] == "public":
                    self.public_documents[item["source"] + "#" + item["id"]] = item["text"]
            if self.kind == "review":
                evidence = report_evidence(self.public_documents)
                report["report_evidence"] = evidence
                path, report_format = reconcile_report(
                    self.public_documents, self.model_report_path, self.spec["report_format"], evidence,
                )
                self.spec.update(targets=[path], report_format=report_format, report_evidence=evidence)
                self.target_actions = {path: target_action(self.public_documents, path)}
                self.spec["target_actions"] = self.target_actions
                self.validate_targets()
                case.update(targets=[path], report_format=report_format)
                case_file = self.run_dir / "case-spec.json"
                write_json(case_file, {**json.loads(case_file.read_text(encoding="utf-8")), **self.spec})
            self.draft_instruction = self.render_instruction()
        except CaseError as exc:
            report["blocked_reason"] = str(exc)
            raise
        else:
            report["instruction_ready"] = True
        finally:
            write_json(self.run_dir / "applicable-rules.json", report)

    def render_instruction(self) -> str:
        body = self.raw_task.strip()
        if not body:
            raise CaseError("постановка не содержит проверяемой задачи")
        title = "Ревью кода" if self.kind == "review" else " ".join(self.spec["title"].split()) or "Задача"
        if self.kind == "review":
            body = review_task_body(
                self.task_sections, self.section_roles, reconstructed=self.numbered_source,
                language=self.language if len(self.case_source_paths) == 1 else "",
            ).strip()
            if not body:
                raise CaseError("в постановке ревью отсутствуют требования к работе")
        if body.startswith("# "):
            title_line, _, body = body.partition("\n")
            body = body.strip()
        else:
            title_line = f"# {title}"
        input_notes = []
        targets = ", ".join(f"`{target}`" for target in self.targets)
        if self.kind == "review":
            if not self.case_source_paths and not self.raw_context.strip():
                raise CaseError("для ревью требуется исходный код или дифф")
            if self.roles.context and not self.numbered_source and self.targets[0] == PurePosixPath("case-context.txt"):
                raise CaseError("файл отчёта совпадает с входным файлом для ревью")
            report_format = self.spec["report_format"]
            if report_format in REPORT_SUFFIX and self.targets[0].suffix.casefold() != REPORT_SUFFIX[report_format]:
                raise CaseError("расширение файла отчёта не соответствует формату результата")
            format_name = {".md": "Markdown", ".json": "JSON", ".txt": "обычного текста"}[self.targets[0].suffix.casefold()]
            deliverable = f"Сохрани отчёт в {targets} в формате {format_name}. Сохрани проверяемые исходники без изменений."
            protected_paths = [name for name in self.case_source_paths if name != str(self.targets[0])]
            if len(protected_paths) == 1:
                input_notes.append(f"Проверь файл `{protected_paths[0]}` в стартовом репозитории.")
            if self.numbered_source:
                input_notes.append("Файл содержит полный текст добавленного исходника. Для замечаний используй номера строк в файле.")
            if len(protected_paths) == 1 and self.language in LANGUAGE_NAMES:
                input_notes.append(f"Применяй общие критерии и критерии для {LANGUAGE_NAMES[self.language]}.")
        else:
            deliverable = f"Сохрани результат в {targets} в стартовом репозитории."
            body = "\n".join(
                line if in_fence else file_delivery(line, self.targets) or line
                for line, in_fence in markdown_lines(body)
            )
        if CHAT_DELIVERY.search(body):
            deliverable += " Указания к содержимому ответа из постановки примени к файлам результата."
            if all(target.suffix in SOURCE_FILE_SUFFIXES or target.suffix == ".json" for target in self.targets):
                deliverable += " Сохрани содержимое файлов без обрамляющего Markdown-блока."
                body = "\n".join(
                    line if in_fence else CHAT_BLOCK_LINE.sub(
                        lambda match: match[1] + (" в " if re.match(r"верни", match[1], re.I) else " in ") + targets + ".",
                        line,
                    )
                    for line, in_fence in markdown_lines(body)
                )
        if self.raw_context and not self.numbered_source:
            input_notes.append("Дополнительный контекст находится в `case-context.txt`.")
        parts = [title_line]
        if input_notes:
            parts.append("## Входные данные\n\n" + " ".join(input_notes))
        parts.append("## Результат\n\n" + deliverable)
        if body:
            parts.append("## Постановка\n\n" + body)
        if self.case_rules:
            if any(PRIVATE_RULE.search(text) for text in self.case_rules):
                raise CaseError("дополнительное правило упоминает внутренние артефакты оценки")
            parts.append("## Дополнительные требования\n\n" + "\n\n".join(self.case_rules))
        instruction = "\n\n".join(part for part in parts if part)
        if INTERNAL_ARTIFACT.search(instruction):
            raise CaseError("инструкция упоминает внутренние артефакты оценки")
        return with_lf(instruction)

    def write_instruction(self) -> None:
        self.instruction = self.draft_instruction
        (self.candidate / "instruction.md").write_text(self.instruction, encoding="utf-8")

    def prepare_repository(self) -> None:
        entries = {transfer_path(name.removeprefix(self.roles.repository_prefix)): name for name in self.roles.repository}
        if sum(self.source.entries[name].size for name in entries.values()) > 96_000_000:
            raise CaseError("суммарный размер стартового репозитория превышает лимит")
        files = {path: self.source.read(name) for path, name in entries.items()}
        directories = {
            transfer_path(name.removeprefix(self.roles.repository_prefix))
            for name in self.source.directories if name.startswith(self.roles.repository_prefix)
        }
        provenance = {str(path): name for path, name in entries.items()}
        if self.numbered_source:
            path, content = new_file_from_context(self.raw_context, root=self.roles.context_root)
            files[path] = content
            provenance.setdefault(str(path), self.roles.context)
        elif self.roles.context:
            path = PurePosixPath("case-context.txt")
            if path in files:
                raise CaseError("исходный контекст конфликтует с файлом стартового репозитория")
            files[path] = self.source.read(self.roles.context)
            provenance[str(path)] = self.roles.context
        if self.kind == "review" and not files:
            raise CaseError("для ревью требуется исходный код или дифф")
        if not files:
            files[PurePosixPath(".gitkeep")] = b""
        aliases = {}
        for path in sorted(files.keys() | directories):
            if path.parts[0].casefold() in {"solution", "verifier"}:
                raise CaseError("файл проверки или решения в составе стартового репозитория")
            for component_path in (path, *path.parents):
                if component_path in files and (component_path != path or path in directories):
                    raise CaseError(f"путь стартового репозитория одновременно файл и каталог: {component_path}")
                name = repository_path_key(component_path)
                if aliases.setdefault(name, component_path) != component_path:
                    raise CaseError(f"неоднозначные пути стартового репозитория: {aliases[name]} и {component_path}")
        for path in self.targets:
            for part in (path, *path.parents):
                existing = aliases.get(repository_path_key(part))
                if existing is None:
                    continue
                if existing != part or (part == path and existing not in files) or (part != path and existing in files):
                    raise CaseError(f"целевой путь {path} конфликтует со стартовым путём {existing}")
        repo = self.candidate / "environment/repo"
        repo.parent.mkdir(parents=True, exist_ok=True)
        if repo.exists() or repo.is_symlink():
            raise CaseError("стартовый репозиторий уже подготовлен")
        previews, preview_spans = {}, {}
        budget = self.model.num_ctx // 3
        # A report template or a format guide must not consume the source evidence budget.
        review_exclusions = set()
        if self.kind == "review":
            review_exclusions.update(self.targets)
            review_exclusions.update(
                PurePosixPath(proof["source"].removeprefix(self.roles.repository_prefix))
                for proof in self.spec.get("report_evidence", [])
                if proof["source"] in self.roles.repository
            )
        ordered = sorted(files, key=lambda path: (
            path not in self.targets if self.kind != "review" else path.suffix.casefold() in {".md", ".json", ".rst"},
            not named_path(self.raw_task, str(path)), str(path),
        ))
        focus = self.raw_task + "\n" + "\n".join(self.case_rules)
        with TemporaryDirectory(dir=repo.parent) as temporary:
            staged = Path(temporary) / "repo"
            staged.mkdir()
            for path in sorted(directories):
                (staged / path).mkdir(parents=True, exist_ok=True)
            for path in ordered:
                contents = files[path]
                dest = staged / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(contents)
                entry = self.source.entries.get(provenance.get(str(path), ""))
                if path in entries and entry.executable:
                    dest.chmod(0o755)
                if path in review_exclusions:
                    continue
                excerpt, spans = public_excerpt(str(path), contents, min(budget, 6400), focus)
                if excerpt:
                    previews[str(path)] = excerpt
                    preview_spans[str(path)] = spans
                    budget = max(0, budget - len(excerpt.encode("utf-8")))
            staged.rename(repo)
        self.source_paths = set(files)
        self.source_hashes = {str(path): sha256(content).hexdigest() for path, content in files.items()}
        self.protected_source_hashes = {
            path: digest for path, digest in self.source_hashes.items()
            if PurePosixPath(path) not in self.targets
        } if self.kind == "review" else self.source_hashes
        self.previews = previews
        self.preview_spans = preview_spans
        write_json(self.run_dir / "repository.json", {
            str(path): {
                "source": provenance.get(str(path)), "sha256": self.source_hashes[str(path)],
                "executable": path in entries and self.source.entries[entries[path]].executable,
            }
            for path in files
        })
        if self.debug:
            write_json(self.run_dir / "repository-context.json", {
                "source_lines": preview_spans, "empty_directories": sorted(str(path) for path in directories),
                "files_without_excerpt": sorted(str(path) for path in files if str(path) not in previews),
            })

    def numbered_source_excerpts(self) -> dict[str, str]:
        spans = getattr(self, "preview_spans", {})
        return {
            path: numbered_excerpt(excerpt, spans.get(path, [[1, len(excerpt.splitlines())]]))
            for path, excerpt in self.previews.items()
        }

    @cached_property
    def requirement_registry(self) -> dict[str, dict]:
        documents = {}
        # The rendered instruction governs visibility. Include original locators for
        # retained source passages and broader context that is genuinely public.
        public = " ".join(self.instruction.split())
        raw_task = getattr(self, "raw_task", "")
        original_task = {
            key: quote for key, quote in getattr(self, "task_sections", {}).items()
            if " ".join(quote.split()) in public
        }
        if raw_task and len(original_task) == len(getattr(self, "task_sections", {})):
            documents[self.roles.task] = raw_task
        documents["instruction.md"] = self.instruction
        context = "\n\n".join(getattr(self, "context_conditions", ()))
        if context:
            documents[self.roles.context or "case-context.txt"] = self.raw_context
        spec = getattr(self, "spec", {})
        required = [*spec.get("requirements", ()), *spec.get("constraints", ())]
        required.extend(
            quote for quote in getattr(self, "case_rules", ())
            if re.search(r"\b(?:must|shall|never|долж\w*|нельзя|запрещ\w*)\b", quote, re.I)
        )
        registry = public_requirements(documents, required, split_lists=self.kind == "code")
        for source in registry.values():
            if raw_task and source["path"] == "instruction.md" and source["quote"] in raw_task:
                start = raw_task.index(source["quote"])
                source.update(path=self.roles.task, line_start=raw_task.count("\n", 0, start) + 1,
                              line_end=raw_task.count("\n", 0, start + len(source["quote"])) + 1)
        return registry

    def configure_test_runtime(self) -> None:
        manifests = project_manifests(self.candidate / "environment/repo", self.source_paths)
        image = self.provided_metadata.get("runtime_image")
        if image is not None and (not isinstance(image, str) or not image.strip()):
            raise CaseError("metadata.runtime_image должен содержать имя Docker-образа")
        self.test_strategy, signals = (
            ("builtin", []) if self.kind == "review"
            else runtime_strategy(
                self.runtime_language, self.source_paths, manifests, image, BUILTIN_RUNTIMES,
                repository=self.candidate / "environment/repo",
            )
        )
        self.runtime_details = {"strategy": self.test_strategy, "language": self.runtime_language, "signals": signals,
                    "manifests": list(manifests), "configured_image": image}
        self.update_run_manifest(task_kind=self.kind, source_language=self.language, runtime=self.runtime_details)
        self.manifests = manifests

    def create_tests(self) -> None:
        self.validate_retry_identity()
        self.configure_test_runtime()
        preflight = (
            java_preflight(self.candidate / "environment/repo")
            if self.test_strategy == "builtin" and self.runtime_language == "java" else None
        )
        self.java_test_preflight = preflight
        try:
            self.create_test_suite()
        finally:
            if preflight is not None:
                preflight.close()

    def create_test_suite(self) -> None:
        write_json(self.run_dir / "requirements.json", self.requirement_registry)
        facts = {
            "requirement_registry": {key: item["quote"] for key, item in self.requirement_registry.items()},
            "instruction": self.instruction,
            "goal": self.spec["goal"],
            "contract": {
                "requirements": self.spec["requirements"],
                "constraints": self.spec["constraints"],
                "case_rules": self.case_rules,
            },
            "task_kind": self.kind,
            "test_language": self.runtime_language,
            "source_language": self.language,
            "context_conditions": self.context_conditions,
            "targets": [str(path) for path in self.targets],
            "review_result_exists": self.kind == "review" and self.targets[0] in self.source_paths,
            "repo_paths": sorted(str(path) for path in self.source_paths),
            "source_excerpts": self.previews,
        }
        if self.kind == "review":
            facts["source_excerpts"] = self.numbered_source_excerpts()
            facts["review_format"] = "json" if self.targets[0].suffix.casefold() == ".json" else "text"
            if facts["review_format"] == "json":
                facts["declared_array_pointers"] = declared_report_arrays(self.instruction)
                contract = self.report_contract
                facts["report_structure"] = [{
                    "path": path, "fields": sorted(fields),
                    "minimum_text_lengths": contract.text_lengths.get(path, {}),
                    "allowed_values": contract.options.get(path, {}),
                    "record_counts": sorted(contract.declared_record_counts(path)),
                    "casefold": sorted(contract.casefold.get(path, ())),
                } for path, fields in sorted(contract.arrays.items())]
                facts["report_paths"] = sorted(contract.paths)
        self.native_test_plan = None
        facts["project_manifests"] = self.manifests
        facts["runtime_strategy"] = self.runtime_details
        if self.test_strategy == "native":
            feedback = {}
            for attempt in range(1, MAX_ATTEMPTS + 1):
                layout = None
                try:
                    layout = self.ask_prompt("plan_native_checks", {**facts, **feedback}, NATIVE_LAYOUT_SCHEMA, output=500)
                    self.native_test_plan = validate_native_check(layout, self.source_paths | set(self.targets))
                except CaseError as exc:
                    propagate_model_failure(exc)
                    feedback = {"feedback": str(exc), "previous_layout": layout}
                    self.event("native_test_plan_retry" if attempt < MAX_ATTEMPTS else "native_test_plan_unavailable",
                               reason=str(exc), attempt=attempt)
                else:
                    facts["native"] = self.native_test_plan
                    facts["test_language"] = self.native_test_plan["test_language"]
                    self.update_run_manifest(native_test_plan=self.native_test_plan)
                    break
        fingerprint = self.generation_fingerprint(facts)
        write_json(self.run_dir / "test-identity.json", {"fingerprint": fingerprint})
        verification_retry = self.retry_status.get("status") == "verification_failed"
        if verification_retry:
            stored = self.retry_from / "test-identity.json"
            identity = json.loads(stored.read_text(encoding="utf-8")) if stored.is_file() else None
            if not isinstance(identity, dict) or identity.get("fingerprint") != fingerprint:
                raise CaseError("предыдущие исходы Docker относятся к другим требованиям или тестовой среде")
        plan = self.generate_tests(facts)
        if self.test_strategy == "native" and self.native_test_plan is None:
            write_json(self.run_dir / "test-draft.json", plan)
            self.event("test_draft_unverified", language=self.runtime_language)
            raise CaseError(f"сохранён test-draft.json с F2P и P2P, требуется команда их запуска: {feedback['feedback']}")
        record_rule = None
        if self.kind == "review":
            prose = " ".join(line.strip() for line, in_fence in markdown_lines(self.instruction) if not in_fence)
            record_rule = single_report_record(prose) if self.targets[0].suffix.casefold() == ".json" else None
        if self.kind == "code" and self.uses_builtin_python and not verification_retry and self.resumed_coverage is None:
            default = python_default_check(self.instruction, None, self.previews)
            if default:
                stub = python_stub_defaults(self.previews, facts["targets"], facts["requirement_registry"])
                if stub and any(item["code"] == stub["code"] for item in plan["pass_to_pass"]):
                    default = None
            if default and all(default[1] != check["code"] for group in CHECK_GROUPS for check in plan[group]):
                name = "preserve_declared_default"
                identifiers = {check["id"] for group in CHECK_GROUPS for check in plan[group]}
                suffix = 0
                while name in identifiers:
                    suffix += 1
                    name = f"preserve_declared_default_{suffix}"
                criterion, body = default
                plan["pass_to_pass"].append({
                    "id": name, "requirements": [criterion], "criterion": criterion, "code": body,
                })
        self.merge_identical_checks(plan, record_rule)
        draft_path = self.run_dir / "test-draft.json"
        write_json(draft_path, plan)
        if self.kind == "review" and self.targets[0].suffix.casefold() == ".json" and getattr(self.report_contract, "unresolved_comparisons", ()):
            raise CaseError("не разрешены правила сравнения полей отчёта, см. report-comparison.json")
        if self.kind == "code" and self.uses_builtin_python:
            self.validate_literal_expectations(check for group in CHECK_GROUPS for check in plan[group])
        if not self.reuse_coverage_after_regrouping(plan):
            try:
                self.audit_test_coverage(facts, plan, record_rule, fingerprint)
            except CoverageUnresolved as exc:
                if self.native_test_plan is None:
                    raise
                report_path = self.run_dir / "test-coverage.json"
                if not report_path.is_file():
                    raise
                audit = json.loads(report_path.read_text(encoding="utf-8"))
                write_json(report_path, {**audit, "status": "unresolved", "reason": str(exc)})
                self.event("native_coverage_unresolved", reason=str(exc))
        validate_checks(plan)
        write_json(draft_path, plan)
        suite = self.candidate / "tests"
        (suite / "checks").mkdir(parents=True)
        if self.test_strategy == "builtin" and self.runtime_language in {"java", "javascript"}:
            (suite / self.runtime_language).mkdir()
        if self.native_test_plan is not None:
            (suite / "native").mkdir()
        names = {}
        trace = {}
        for group in ("fail_to_pass", "pass_to_pass"):
            names[group] = []
            for check in plan[group]:
                name = check["id"]
                body = check["code"]
                if self.kind == "review" and name != REVIEW_INTEGRITY:
                    body = review_script(self.targets[0], body)
                if self.native_test_plan is not None:
                    extension = PurePosixPath(self.native_test_plan["test_path"]).suffix
                    (suite / "native" / (name + extension)).write_text(with_lf(body), encoding="utf-8")
                    body = native_check(name, self.native_test_plan)
                elif self.runtime_language == "java":
                    source, body = java_check(name, body)
                    (suite / "java" / f"BkasCheck_{name}.java").write_text(source, encoding="utf-8")
                elif self.runtime_language == "javascript":
                    (suite / "javascript" / f"{name}.mjs").write_text(with_lf(body), encoding="utf-8")
                    body = javascript_check(name)
                artifacts = consumed_targets(check, self.targets) if name != REVIEW_INTEGRITY else []
                absent = [path for path in artifacts if path not in self.source_paths]
                if group == "fail_to_pass" and absent:
                    body = artifact_guard(absent) + body
                trace[name] = {
                    "group": group,
                    "criterion": check["criterion"],
                    "artifacts": [str(path) for path in artifacts],
                    "requirement_ids": [
                        identifier for identifier, source in self.requirement_registry.items()
                        if source["quote"] in check["requirements"]
                    ],
                    "observation": self.check_observation(check),
                }
                if self.kind == "review" and name != REVIEW_INTEGRITY:
                    evidence = json.loads(check["code"]).get("source_evidence")
                    if evidence:
                        trace[name]["source_evidence"] = evidence
                try:
                    compile(body, name, "exec")
                except SyntaxError:
                    raise CaseError(f"проверка {name} несовместима с исполнителем") from None
                (suite / "checks" / f"{name}.py").write_text(with_lf(body), encoding="utf-8")
                names[group].append(name)
        self.test_names = names
        constraints = {}
        planned_constraints = {" ".join(quote.split()) for quote in plan["anti_cheat"]}
        for identifier, source in self.requirement_registry.items():
            quote = source["quote"]
            if " ".join(quote.split()) not in planned_constraints:
                continue
            covered = [name for name, info in trace.items() if identifier in info["requirement_ids"]]
            constraints[identifier] = {"quote": quote, "checks": covered}
        unsupported = [identifier for identifier, item in constraints.items() if not item["checks"]]
        write_json(self.run_dir / "test-trace.json", {"checks": trace, "anti_cheat": constraints})
        if unsupported:
            raise CaseError("ограничения anti_cheat потеряли проверку: " + ", ".join(unsupported))
        self.anti_cheat = [item["quote"] for item in constraints.values()]
        self.update_run_manifest(
            test_draft_sha256=json_digest(plan), coverage_sha256=file_digest(self.run_dir / "test-coverage.json"),
        )
        write_json(suite / "plan.json", names)
        if self.debug:
            write_json(self.run_dir / "test-plan.json", {
                group: [{key: value for key, value in check.items() if key != "code"} for check in plan[group]]
                for group in names
            })
        if self.native_test_plan is not None:
            controller = native_runner(runtime_asset("python", "runner.py").read_text(encoding="utf-8"))
            (suite / "runner.py").write_text(controller, encoding="utf-8")
        else:
            self.copy_runtime("runner.py", "tests/runner.py")

    def review_check_signature(self, check: dict, record_rule: tuple[str, set[str]] | None) -> str:
        encoded = json.loads(check["code"])
        assertions = review_assertions(encoded)
        if record_rule:
            array, required_fields = record_rule
            for index, (path, operation, expected) in enumerate(assertions):
                if path != [array]:
                    continue
                if operation == "item_includes" and expected.keys() == required_fields:
                    operation = "item_includes_once"
                elif operation == "record_matches" and expected["values"].keys() == required_fields:
                    operation = "record_matches_once"
                encoded["assertions"][index]["op"] = operation
                assertions[index] = (path, operation, expected)
            check["code"] = json.dumps(encoded, ensure_ascii=False)
        normalized = []
        for path, operation, expected in assertions:
            if operation in {"all_items_keys", "distinct_by"}:
                expected = sorted(set(expected))
            if operation in VALUE_SET_OPERATIONS:
                ignore_case = operation == "all_items_values_in_casefold"
                expected = {
                    key: sorted({
                        json.dumps(value.casefold() if ignore_case else value, ensure_ascii=False)
                        for value in options
                    }) for key, options in expected.items()
                }
            normalized.append((path, operation, expected))
        return json.dumps(normalized, sort_keys=True, ensure_ascii=False)

    @property
    def uses_builtin_python(self) -> bool:
        return self.runtime_language == "python" and getattr(self, "test_strategy", "builtin") == "builtin"

    def check_observation(self, check: dict) -> dict | None:
        if self.kind == "review":
            return None
        if self.uses_builtin_python:
            observed = python_call_observation(check["code"])
            if observed is not None:
                return observed
            literal = literal_call_expectation(check["code"])
            if literal is not None:
                call, expected = literal
                return {"call": call, "expected": repr(expected), "operation": "equals"}
            return None
        return native_observation(check["code"], self.language)

    def check_signature(self, check: dict, record_rule: tuple[str, set[str]] | None) -> str:
        if self.kind == "review" and check["id"] != REVIEW_INTEGRITY:
            return self.review_check_signature(check, record_rule)
        if self.kind == "code" and self.uses_builtin_python:
            direct = python_call_observation(check["code"], direct=True)
            if direct:
                return repr(direct)
        observation = self.check_observation(check)
        if observation is not None:
            return repr(observation)
        if self.uses_builtin_python:
            return ast.dump(ast.parse(check["code"]))
        return check["code"]

    def merge_identical_checks(self, plan: dict, record_rule: tuple[str, set[str]] | None) -> None:
        for group in CHECK_GROUPS:
            distinct = {}
            for check in plan[group]:
                key = self.check_signature(check, record_rule)
                if key in distinct:
                    retained = distinct[key]
                    self.event("duplicate_check_removed", removed=check["id"], retained=retained["id"],
                               unconfirmed_requirements=sorted(set(check["requirements"]) - set(retained["requirements"])))
                else:
                    distinct[key] = check
            plan[group] = list(distinct.values())

        # Identical scripts cannot have opposite starter outcomes. Preserve format minima
        # while Docker determines the category of the retained script.
        if self.kind == "code":
            functional, regressions = (plan[group] for group in CHECK_GROUPS)
            signatures = {self.check_signature(check, record_rule): check for check in functional}
            for regression in list(regressions):
                equivalent = signatures.get(self.check_signature(regression, record_rule))
                if equivalent is None:
                    continue
                if len(regressions) > 1:
                    regressions.remove(regression)
                    retained, removed = equivalent, regression
                elif len(functional) > 2:
                    functional.remove(equivalent)
                    retained, removed = regression, equivalent
                else:
                    raise CaseError("одинаковые проверки в F2P и P2P нельзя считать независимыми")
                self.event("duplicate_check_removed", removed=removed["id"], retained=retained["id"],
                           unconfirmed_requirements=sorted(set(removed["requirements"]) - set(retained["requirements"])))

    def validate_literal_expectations(self, checks) -> None:
        values = {}
        for check in checks:
            expectation = literal_call_expectation(check["code"])
            if expectation is None:
                continue
            call, expected = expectation
            if values.setdefault(call, expected) != expected:
                raise CaseError(f"проверка {check['id']} противоречит другому ожиданию для того же вызова")

    @cached_property
    def retry_status(self) -> dict:
        if self.retry_from is None:
            return {}
        status_path = self.retry_from / "status.json"
        if not status_path.is_file():
            raise CaseError("в предыдущем запуске отсутствует status.json")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if not isinstance(status, dict):
            raise CaseError("невалидный статус предыдущего запуска")
        return status

    def validate_retry_identity(self) -> None:
        if self.retry_from is None:
            return
        current = json.loads((self.run_dir / "run-manifest.json").read_text(encoding="utf-8"))
        path = self.retry_from / "run-manifest.json"
        if not path.is_file():
            raise CaseError("в предыдущем запуске нет паспорта, нужна новая сборка")
        previous = json.loads(path.read_text(encoding="utf-8"))
        for field in ("version", "input", "code", "model"):
            if not isinstance(previous, dict) or previous.get(field) != current[field]:
                raise CaseError(f"изменились входы, модель или генератор ({field}). Запустите новую генерацию")
        if current["model"]["backend"] == "ollama" and current["model"]["digest"] is None:
            raise CaseError("для возобновления нужен подтверждённый digest модели Ollama")

    def generation_fingerprint(self, facts: dict) -> str:
        return json_digest({
            "facts": facts, "source_hashes": self.source_hashes,
            "model": self.model_identity, "code": self.code_identity,
        })

    def save_test_checkpoint(self, fingerprint: str, plan: dict, coverage: dict | None = None) -> None:
        # A newly accepted check and the gap it addresses must survive together.
        state = {"fingerprint": fingerprint, "plan": plan, "coverage": coverage, "repairs": self.pending_repairs,
                 "designs": self.check_designs}
        write_json(self.run_dir / "test-checkpoint.json", {**state, "state_sha256": json_digest(state)})

    @cached_property
    def review_integrity_ids(self) -> set[str]:
        if self.kind != "review" or not getattr(self, "protected_source_hashes", self.source_hashes):
            return set()
        return {
            key for key, source in self.requirement_registry.items()
            if re.search(r"исходн\w*\s+(?:файл\w*|код)|\bsource (?:file|code)\b", source["quote"], re.I)
            and re.search(r"сохран\w*|без изменений|unchanged|preserv", source["quote"], re.I)
            and not re.search(r"[,;]|\b(?:и|and|или|or)\b", source["quote"], re.I)
        }

    def planning_batch(self, prompt: str, request: dict, schema: dict, output: int) -> tuple[dict, list[str]]:
        """Recover independent valid scenarios only from a complete, well-formed envelope."""
        try:
            batch = self.ask_prompt(prompt, request, schema, output=output)
        except ModelError as exc:
            if exc.code not in {"model_schema", "model_min_items", "model_max_items"} or not isinstance(exc.response, dict):
                raise
            batch = exc.response
        fields = schema["properties"]
        if not isinstance(batch, dict) or batch.keys() != fields.keys():
            check_schema(batch, schema)
        check_schema(batch["anti_cheat_ids"], fields["anti_cheat_ids"], "$.anti_cheat_ids")
        accepted = {"anti_cheat_ids": batch["anti_cheat_ids"]}
        errors = []
        envelope_error = None
        for group in CHECK_GROUPS:
            if group not in fields:
                continue
            items, spec = batch[group], fields[group]
            accepted[group] = []
            if (not isinstance(items, list) or len(items) < spec.get("minItems", 0)
                    or "maxItems" in spec and len(items) > spec["maxItems"]):
                try:
                    check_schema(items, spec, f"$.{group}")
                except ModelError as exc:
                    envelope_error = exc
                    errors.append(str(exc))
                    self.event("planned_group_rejected", group=group, reason=str(exc))
                    continue
            item_schema = spec["items"]
            if self.kind == "code" and "requirement" in item_schema["properties"]:
                # Constrain decoding to IDs. If a backend echoed a whole quote,
                # merge_planned_checks still verifies the exact unique mapping.
                item_schema = record(**{**item_schema["properties"], "requirement": STRING})
            for index, item in enumerate(items):
                try:
                    check_schema(item, item_schema, f"$.{group}[{index}]")
                except ModelError as exc:
                    errors.append(str(exc))
                    self.event("planned_scenario_rejected", group=group, index=index, reason=str(exc))
                else:
                    accepted[group].append(item)
        if errors and not any(accepted.get(group) for group in CHECK_GROUPS):
            raise envelope_error or ModelError(errors[0], "model_schema")
        return accepted, errors

    def initial_test_plan(self, facts: dict) -> dict:
        registry = {
            key: source["quote"] for key, source in self.requirement_registry.items()
            if key not in self.review_integrity_ids
        }
        if not registry:
            raise CaseError("нет публичных требований для поведенческих проверок")
        required = {key for key in registry if self.requirement_registry[key]["required"]}
        regression = None
        if self.kind == "code" and facts.get("test_language") == "python" and self.uses_builtin_python:
            excerpts = facts.get("source_excerpts", {})
            # A selected excerpt can hide implemented public APIs. Only a complete
            # single-file starter can justify replacing the behavioral P2P request.
            if len(self.source_hashes) == 1 and all(
                self.source_hashes.get(path) == sha256(text.encode()).hexdigest() for path, text in excerpts.items()
            ):
                regression = python_stub_defaults(excerpts, facts.get("targets", []), registry)
            if regression:
                # This checks only the public defaults. All functional obligations
                # still have to be planned, executed and audited independently.
                validate_python_assertion(regression["code"], regression["id"], self.previews, facts["targets"])
                facts = {**facts, "provided_regression": regression["criterion"]}
        needs_regression = not regression if self.kind == "code" else facts["review_result_exists"]
        groups = CHECK_GROUPS if needs_regression else ("fail_to_pass",)
        draft = {**{group: [] for group in CHECK_GROUPS}, "anti_cheat_ids": []}
        review_format = facts.get("review_format")
        condition = self.report_contract.model_schema(None) if review_format == "json" else TEXT_REPORT_CONDITION
        # These limits partition requests, leaving the number of checks up to the contract.
        width = 4 if review_format else 8
        input_limit = self.model.num_ctx // 3
        keys = [key for key in registry if not review_format or not required or key in required]
        batches = [[]]
        size = 0
        for key in keys:
            quote = registry[key]
            if batches[-1] and (len(batches[-1]) >= width or size + len(quote) > input_limit):
                batches.append([])
                size = 0
            batches[-1].append(key)
            size += len(quote)
        pending = [(batch, "", "normal") for batch in batches]
        modes = dict.fromkeys(keys, "normal")
        single_criteria = set()
        supplement = False
        budget = 3000 if review_format else 2400 if self.kind == "review" else 1900
        path = self.run_dir / "planned-checks.json"
        fingerprint = self.generation_fingerprint(facts)
        previous = path if self.stage_retry and path.is_file() else None
        if previous is None and self.retry_from:
            previous = self.retry_from / path.name
        if previous is not None and previous.is_file():
            saved = json.loads(previous.read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or saved.get("fingerprint") != fingerprint:
                raise CaseError("сохранённый план относится к другим входам или настройкам")
            if not (draft.keys() | {"pending", "modes", "single_criteria", "supplement"}) <= saved.keys():
                raise CaseError("неполная контрольная точка planned-checks.json")
            draft = {key: saved[key] for key in draft}
            state = {key: value for key, value in saved.items() if key != "state_sha256"}
            if saved.get("state_sha256") != json_digest(state):
                raise CaseError("нарушена целостность planned-checks.json")
            modes, supplement = saved["modes"], saved["supplement"]
            allowed_modes = ("normal", "compact", "criteria") if review_format else ("normal", "compact")
            if review_format == "text" and facts.get("source_excerpts"):
                allowed_modes += ("source",)
            if (
                not isinstance(modes, dict) or set(modes) != set(keys) or type(supplement) is not bool
                or any(mode not in allowed_modes for mode in modes.values())
                or not isinstance(saved["single_criteria"], list)
                or any(key not in keys for key in saved["single_criteria"])
            ):
                raise CaseError("повреждены режимы планирования в planned-checks.json")
            single_criteria = set(saved["single_criteria"])
            stored_checks = PLANNED_CHECKS
            if self.kind == "code":
                # The separate preservation-only planner has no observation tags.
                base = PLANNED_CHECKS["items"]
                stored_checks = {"type": "array", "items": {"anyOf": [
                    record(**base["properties"], observations=MEASUREMENTS), base,
                ]}}
            if review_format:
                stored_checks = {"type": "array", "items": record(
                    id=STRING, requirement=STRING, criterion=STRING, code=STRING,
                )}
            check_schema(draft, record(**dict.fromkeys(CHECK_GROUPS, stored_checks), anti_cheat_ids=STRINGS))
            pending = saved.get("pending")
            if not isinstance(pending, list) or any(
                not isinstance(entry, list) or len(entry) != 3 or not isinstance(entry[0], list) or not entry[0]
                or not all(isinstance(key, str) and key in keys for key in entry[0])
                or not isinstance(entry[1], str) or entry[2] not in allowed_modes
                or entry[2] in ("criteria", "source") and len(entry[0]) != 1
                for entry in pending
            ):
                raise CaseError("повреждена очередь требований в planned-checks.json")
            accepted_ids = {item["requirement"] for group in CHECK_GROUPS for item in draft[group]}
            queued_ids = {key for scope, _, _ in pending for key in scope}
            if (not accepted_ids <= set(keys) or required - accepted_ids - queued_ids
                    or supplement and required - accepted_ids):
                raise CaseError("сохранённый план не соответствует реестру обязательных требований")
            self.event("plan_resumed", pending=len(pending), accepted=sum(len(draft[g]) for g in CHECK_GROUPS))

        def save(remaining: list) -> None:
            state = {**draft, "fingerprint": fingerprint, "pending": remaining,
                     "modes": modes, "single_criteria": sorted(single_criteria), "supplement": supplement}
            write_json(path, {**state, "state_sha256": json_digest(state)})

        save(pending)
        last_reason = ""
        attempt = 0
        while attempt < MAX_ATTEMPTS:
            attempt += 1
            retries = []
            rejected_in_round = {}
            queue = deque(pending)
            while queue:
                scope, feedback, mode = queue.popleft()
                if supplement and len(draft["fail_to_pass"]) >= 2:
                    break
                modes.update(dict.fromkeys(scope, mode))
                scope_set = set(scope)
                covered_before = {item["requirement"] for group in CHECK_GROUPS for item in draft[group]}
                uncovered = (scope_set & required) - covered_before
                focus = scope[0] if len(scope) == 1 else None
                checks_schema = PLANNED_CHECKS if focus is None else {
                    "type": "array", "items": record(id=STRING, criterion=STRING),
                }
                typed = review_format if mode != "criteria" else None
                limit = max(1, 2 - len(draft["fail_to_pass"]))
                if self.kind == "code":
                    binding = {} if focus is not None else {"requirement": {**STRING, "enum": scope}}
                    checks_schema = {"type": "array", "items": record(
                        id=STRING, **binding, criterion=STRING, observations=MEASUREMENTS,
                    )}
                    # A focused retry seeds coverage. Do not let an umbrella
                    # clause regenerate the whole plan under a single ID.
                    if focus and feedback:
                        checks_schema["maxItems"] = 2
                if typed:
                    binding = {} if focus is not None else {"requirement": {**STRING, "enum": scope}}
                    # A batch supplies starting scenarios. The coverage audit can add further checks.
                    if mode == "normal" and not supplement:
                        limit = len(scope) + 2
                    predicate = SOURCE_FRAGMENT_CONDITION if mode == "source" else condition
                    checks_schema = {
                        "type": "array", "maxItems": limit, "items": record(id=STRING, **binding, condition=predicate),
                    }
                elif mode == "criteria":
                    checks_schema = {**checks_schema, "maxItems": 1 if focus in single_criteria else limit}
                fields = dict.fromkeys(groups, checks_schema)
                if supplement or uncovered and groups == ("fail_to_pass",):
                    fields["fail_to_pass"] = {**checks_schema, "minItems": 1}
                    if supplement and self.kind == "code":
                        fields["fail_to_pass"]["maxItems"] = limit
                schema = record(**fields, anti_cheat_ids={**STRINGS, "maxItems": len(scope)})
                compact = mode != "normal" or scope_set != registry.keys() or bool(feedback)
                request = {
                    **facts, "requirement_registry": {key: registry[key] for key in scope},
                    "required_ids": [key for key in scope if key in uncovered],
                }
                if feedback:
                    request["planning_round"] = attempt
                if focus is not None:
                    request["focus_requirement"] = {"id": focus, "quote": registry[focus]}
                if compact:
                    request.pop("instruction", None)
                    request.pop("contract", None)
                    request.pop("context_conditions", None)
                    request["feedback"] = feedback
                    request["accepted_checks"] = [
                        {key: value for key, value in {**item, "group": group}.items() if key != "code"}
                        for group in CHECK_GROUPS for item in draft[group]
                        if item["requirement"] in scope_set
                    ]
                    if self.kind == "code":
                        request["other_criteria"] = [
                            item["criterion"][:180] for group in CHECK_GROUPS for item in draft[group]
                            if item["requirement"] not in scope_set
                        ][:10]
                try:
                    output = min(budget, 1800) if review_format and focus is not None else budget
                    if not review_format and mode == "compact":
                        output += 800 * max(1, attempt - 1)
                    planning_prompt = f"plan_{typed}_review_tests" if typed else "plan_tests"
                    if review_format:
                        request = {key: value for key, value in request.items() if key in {
                            "targets", "source_excerpts", "report_structure", "report_paths", "requirement_registry",
                            "required_ids", "focus_requirement", "feedback", "accepted_checks", "review_result_exists",
                            "planning_round", "review_format", "task_kind",
                        }}
                    if mode == "source":
                        request["source_only"] = True
                    if mode == "criteria":
                        output = min(output, 600)
                    if supplement:
                        request["missing_fail_to_pass"] = 2 - len(draft["fail_to_pass"])
                    batch, errors = self.planning_batch(planning_prompt, request, schema, output)
                    if uncovered and not any(batch[group] for group in groups):
                        raise ModelError("план не содержит сценариев для обязательных требований", "model_min_items")
                except ModelError as exc:
                    last_reason = str(exc)
                    if exc.code == "model_min_items":
                        last_reason = "Модель вернула пустой план для обязательных требований. " + last_reason
                        missing_ids = [key for key in scope if key in uncovered] or scope
                        retry_note = "Верни хотя бы один исполняемый сценарий для этой публичной нормы."
                        retries.extend(([key], retry_note, mode) for key in missing_ids)
                        self.event("plan_empty_batch", requirements=missing_ids, attempt=attempt, reason=last_reason)
                    elif exc.code in {"model_length", "model_context", "model_max_items"}:
                        if len(scope) > 1:
                            middle = len(scope) // 2
                            # Repeated splits strictly reduce scope, so a deep partition
                            # can reach individual requirements within the retry budget.
                            parts = [(part, "Спланируй только эти требования.", mode)
                                     for part in (scope[:middle], scope[middle:])]
                            if attempt == 1:
                                retries.extend(parts)
                            else:
                                queue.extendleft(reversed(parts))
                            self.event("plan_partitioned", requirements=len(scope), attempt=attempt, reason=last_reason)
                        elif typed and (mode in ("compact", "source") or exc.code in {"model_length", "model_context"}):
                            # Separate intent from the nested predicate instead of asking
                            # Qwen for the same oversized object with a larger output cap.
                            fallback = (scope, "Опиши краткие критерии без кода и condition. "
                                        "Условия будут проверены по отдельности.", "criteria")
                            if attempt == MAX_ATTEMPTS:
                                queue.appendleft(fallback)
                            else:
                                retries.append(fallback)
                            self.event("plan_criteria_fallback", requirement=focus, reason=last_reason)
                        elif exc.code == "model_context" and compact:
                            raise
                        elif mode == "criteria":
                            small = (scope, "Верни один краткий критерий без condition.", mode)
                            if checks_schema["maxItems"] > 1:
                                single_criteria.add(focus)
                                queue.appendleft(small)
                            else:
                                retries.append(small)
                        else:
                            retry_note = "Верни только самые важные проверки в пределах лимита схемы." if review_format else (
                                "Умести сценарии в компактный JSON."
                            )
                            if typed and attempt == MAX_ATTEMPTS:
                                queue.appendleft((scope, retry_note, "compact"))
                            else:
                                retries.append((scope, retry_note, "compact"))
                    elif exc.code in MODEL_TRANSPORT_ERRORS:
                        raise
                    elif recoverable_stage_error(exc):
                        retries.append((scope, last_reason, mode))
                    else:
                        raise
                    save([*retries, *queue])
                    self.event("check_plan_retry", reason=last_reason, attempt=attempt)
                    continue

                if focus is not None:
                    for group in groups:
                        batch[group] = [{**item, "requirement": focus} for item in batch[group]]
                if errors:
                    self.event("plan_partial_response", errors=len(errors), requirements=scope)
                rejected = self.merge_planned_checks(
                    draft, batch, groups, scope_set, review_format=typed, review_sources=facts.get("source_excerpts"),
                    deferred=mode == "criteria",
                    stub_failure=bool(regression and "NotImplementedError" not in facts.get("instruction", "")
                                      and not any("NotImplementedError" in quote for quote in registry.values())),
                )
                if errors:
                    for key in scope:
                        rejected.setdefault(key, []).extend(errors[:2])
                rejected_in_round.update(rejected)
                if typed == "text" and facts.get("source_excerpts"):
                    for key, reasons in rejected.items():
                        if UNSUPPORTED_LITERAL in reasons:
                            modes[key] = "source"
                if self.kind == "code" and facts.get("test_language") == "python" and self.uses_builtin_python:
                    self.classify_source_checks(draft, facts, registry)
                covered = {item["requirement"] for group in CHECK_GROUPS for item in draft[group]}
                missing = (scope_set & required) - covered
                retry_scope = [key for key in scope if key in missing]
                if retry_scope:
                    last_reason = "Нужны дополнительные сценарии для " + ", ".join(retry_scope)
                    reasons = [reason for key in retry_scope for reason in rejected.get(key, ())]
                    if reasons:
                        last_reason += ". " + "; ".join(dict.fromkeys(reasons))
                    if len(missing) > 1 and (missing == uncovered or any(modes[k] == "source" for k in retry_scope)):
                        retries.extend(([key], last_reason, modes[key]) for key in retry_scope)
                        self.event("plan_partitioned", requirements=len(retry_scope), attempt=attempt, reason=last_reason)
                    else:
                        retries.append((retry_scope, last_reason, modes[retry_scope[0]]))
                    self.event("check_plan_retry", requirements=retry_scope, reason=last_reason, attempt=attempt)
                save([*retries, *queue])
                self.event("plan_batch_saved", requirements=scope, attempt=attempt,
                           accepted=sum(len(draft[g]) for g in CHECK_GROUPS))

            if supplement and len(draft["fail_to_pass"]) >= 2:
                retries = []
            if not retries and len(draft["fail_to_pass"]) < 2:
                if not supplement:
                    supplement = True
                    attempt = 0
                focus = list(dict.fromkeys(item["requirement"] for item in draft["fail_to_pass"]))
                focus = focus or [key for key in keys if key in required] or keys
                last_reason = "Добавь недостающие независимые F2P-сценарии."
                reasons = [reason for key in focus for reason in rejected_in_round.get(key, ())]
                if reasons:
                    last_reason += " " + "; ".join(dict.fromkeys(reasons))
                retries = [([key], last_reason, modes[key]) for key in focus]
                save(retries)
            if not retries:
                break
            pending = retries
        else:
            unresolved = list(dict.fromkeys(key for scope, _, _ in pending for key in scope))
            self.event("plan_unresolved", requirements=unresolved)
            raise CaseError(
                f"не удалось составить план тестов за {MAX_ATTEMPTS} попытки. "
                f"Остались группы требований: {', '.join(unresolved)}. Подробности в planned-checks.json"
            )

        if self.kind == "code" and not draft["pass_to_pass"] and not regression:
            feedback = {}
            reserved = {item["id"] for item in draft["fail_to_pass"]}
            number = 1
            while (identifier := f"preserved_behavior_{number}") in reserved:
                number += 1
            for attempt in range(1, MAX_ATTEMPTS + 1):
                self.event("planning_preserved_behavior", attempt=attempt)
                try:
                    preserved = self.ask_prompt(
                        "plan_regression", {**facts, **feedback}, REGRESSION_PLAN_SCHEMA, output=400,
                    )
                    rejected = self.merge_planned_checks(
                        draft, {"pass_to_pass": [dict(preserved, id=identifier)], "anti_cheat_ids": []},
                        ("pass_to_pass",), set(registry),
                    )
                    if draft["pass_to_pass"]:
                        break
                    reason = next(iter(rejected.values()), ["нужен сценарий сохранения поведения"])[0]
                    raise CaseError(reason)
                except CaseError as exc:
                    propagate_model_failure(exc)
                    if attempt == MAX_ATTEMPTS:
                        raise CaseError(str(exc)) from exc
                    feedback = {"feedback": str(exc)}
        save([])
        return self.plan_from_draft(draft, regression=regression)

    def classify_source_checks(self, draft: dict, facts: dict, registry: dict) -> None:
        """A missing implementation may already respect a structural restriction."""
        pending = [(group, item) for group in CHECK_GROUPS for item in draft[group]]
        for group, item in pending:
            clause = registry[item["requirement"]]
            modes = set(item.get("observations", []))
            if modes - {"source", "result", "behavior"} or not exclusion_list(clause):
                continue
            result = source_check(facts, [clause], self.source_hashes)
            if result:
                item["observations"] = ["source"]
                if result[0] != group:
                    draft[group].remove(item)
                    draft[result[0]].append(item)
                    self.event("source_check_classified", name=item["id"], group=result[0])

    def merge_planned_checks(
        self, draft: dict, batch: dict, groups: tuple[str, ...], scope: set[str],
        *, review_format: str | None = None, review_sources: dict[str, str] | None = None, deferred: bool = False,
        stub_failure: bool = False,
    ) -> dict:
        existing = {
            item["id"]: (group, item)
            for group in CHECK_GROUPS for item in draft[group]
        }

        def observation(item: dict) -> str:
            if item.get("code"):
                return json.dumps(review_assertions(json.loads(item["code"])), ensure_ascii=False, sort_keys=True)
            return item["criterion"].strip()

        observations = {observation(item): (group, item["requirement"]) for group, item in existing.values()}
        quoted = {}
        for key in scope:
            quote = " ".join(self.requirement_registry[key]["quote"].split())
            quoted.setdefault(quote, []).append(key)
        rejected = {}
        for group in groups:
            for item in batch[group]:
                name, key = item["id"], item["requirement"]
                if key not in scope:
                    matches = quoted.get(" ".join(key.split()), ())
                    if len(matches) != 1 or key in self.requirement_registry:
                        self.event("planned_scenario_rejected", name=name, requirement=key,
                                   reason="нет ID или однозначной публичной цитаты текущего требования")
                        continue
                    key = matches[0]
                    self.event("planned_requirement_resolved", name=name, requirement=key)
                if deferred:
                    item = {**item, "code": ""}
                if review_format:
                    try:
                        if review_format == "json":
                            encoded = self.report_contract.compile_model(item["condition"], None, review_sources)
                        else:
                            encoded = self.report_contract.compile_text(item["condition"], review_sources or {})
                    except CaseError as exc:
                        reason = str(exc)
                        rejected.setdefault(key, []).append(reason)
                        self.event("planned_scenario_rejected", name=name, requirement=key, reason=reason)
                        continue
                    parts = [
                        f"{op} ({'/'.join(path) or 'отчёт целиком'})" for path, op, _ in review_assertions(encoded)
                    ]
                    item = {"id": name, "requirement": key, "criterion": ", ".join(parts),
                            "code": json.dumps(encoded, ensure_ascii=False)}
                criterion = item["criterion"].strip()
                observed = observation(item)
                previous = observations.get(observed)
                if previous == (group, key):
                    continue
                if stub_failure and "NotImplementedError" in criterion:
                    reason = "Опиши результат готовой функции без привязки к исключению заглушки."
                elif self.kind == "code" and group == "fail_to_pass" and extra_exceptions(
                    criterion, self.requirement_registry[key]["quote"],
                ):
                    reason = "Не требуй конкретный класс исключения вне цитаты. Укажи только заявленное поведение."
                elif not criterion:
                    reason = f"сценарий {name!r} требует проверяемый критерий"
                elif previous is not None:
                    reason = f"сценарий {name!r} повторяет уже принятый критерий"
                else:
                    if (
                        not CHECK_ID.fullmatch(name) or name in (REVIEW_INTEGRITY, REVIEW_CARDINALITY, REVIEW_SOURCE_LINK)
                        or name in existing
                    ):
                        base = "check_" + json_digest([group, key, observed])[:16]
                        new_name = base
                        suffix = 1
                        while new_name in existing:
                            suffix += 1
                            new_name = f"{base}_{suffix}"
                        self.event("planned_scenario_id_assigned", original=name, name=new_name, requirement=key)
                        name = new_name
                    bound = {**item, "id": name, "requirement": key}
                    draft[group].append(bound)
                    existing[name] = group, bound
                    observations[observed] = group, key
                    continue
                rejected.setdefault(key, []).append(reason)
                self.event("planned_scenario_rejected", name=name, requirement=key, reason=reason)
        draft["anti_cheat_ids"] = list(dict.fromkeys([
            *draft["anti_cheat_ids"], *(key for key in batch["anti_cheat_ids"] if key in scope),
        ]))
        return rejected

    def restore_test_plan(self, path: Path, fingerprint: str, *, strict: bool = False) -> dict | None:
        if not path.is_file():
            return None
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("fingerprint") != fingerprint or "plan" not in saved:
            if strict:
                raise CaseError("изменились входы, модель или генератор. Запустите новую генерацию")
            return None
        plan = saved["plan"]
        state = {key: value for key, value in saved.items() if key != "state_sha256"}
        if saved.get("state_sha256") != json_digest(state):
            raise CaseError("нарушена целостность test-checkpoint.json")
        self.resumed_coverage = saved.get("coverage")
        self.pending_repairs = saved["repairs"]
        self.check_designs = saved.get("designs", {})
        if not isinstance(self.check_designs, dict):
            raise CaseError("повреждены критерии в test-checkpoint.json")
        for state in self.check_designs.values():
            validate_design_state(state)
        check_schema(plan, TEST_SCHEMA)
        unfinished = {check["id"] for group in CHECK_GROUPS for check in plan[group] if not check["code"]}
        if not isinstance(self.pending_repairs, dict) or not self.pending_repairs.keys() <= unfinished:
            raise CaseError("повреждена очередь ремонта в test-checkpoint.json")
        if self.resumed_coverage is None:
            validate_checks(plan)
        else:
            if (not isinstance(self.resumed_coverage, dict)
                    or self.resumed_coverage.get("plan_sha256") != json_digest(plan)
                    or unfinished != self.pending_repairs.keys()):
                raise CaseError("повреждено состояние аудита в test-checkpoint.json")
            # Deduplication may have left an incomplete suite for the audit to extend.
            # The full minima are enforced again before writing the executable suite.
            validate_check_entries(plan)
        if self.kind == "review":
            for check in (*plan["fail_to_pass"], *plan["pass_to_pass"]):
                if check["id"] != REVIEW_INTEGRITY and check["code"]:
                    review_assertions(json.loads(check["code"]))
        self.event("test_generation_resumed", reused=sum(
            bool(check["code"]) for group in CHECK_GROUPS for check in plan[group]
        ))
        return plan

    def generate_tests(self, facts: dict) -> dict:
        fingerprint = self.generation_fingerprint(facts)
        checkpoint = self.run_dir / "test-checkpoint.json"
        plan = self.restore_test_plan(checkpoint, fingerprint, strict=True) if self.stage_retry else None
        if self.retry_status.get("status") == "verification_failed":
            if plan is None:
                plan = self.repair_tests(fingerprint)
        elif self.retry_from is not None:
            if (
                self.retry_status.get("status") not in {"failed", "interrupted", "running", "retrying"}
                or self.retry_status.get("stage") != "create_tests"
            ):
                raise CaseError("для возобновления генерации нужен запуск, остановленный на шаге 5")
            if plan is None:
                plan = self.restore_test_plan(self.retry_from / checkpoint.name, fingerprint, strict=True)
                if plan is None and (self.retry_from / "test-coverage.json").exists():
                    raise CaseError("для возобновления аудита отсутствует test-checkpoint.json")
        if plan is None:
            plan = self.initial_test_plan(facts)
        self.save_test_checkpoint(fingerprint, plan, self.resumed_coverage)
        rejected = []
        for pair in zip_longest(*(plan[group] for group in CHECK_GROUPS)):
            for group, check in zip(CHECK_GROUPS, pair):
                if check is None or check["code"]:
                    continue
                try:
                    if self.kind == "code":
                        self.author_planned_check(facts, group, check, plan, fingerprint)
                    elif check["id"] in self.pending_repairs:
                        self.repair_check(facts, group, check)
                    else:
                        self.generate_check(facts, group, check)
                    if check["id"] in self.pending_repairs:
                        del self.pending_repairs[check["id"]]
                        if self.debug:
                            write_json(self.run_dir / "test-repair-draft.json", plan)
                except CaseError as exc:
                    propagate_model_failure(exc)
                    attempts = self.check_designs.get(check["id"], {}).get("failures", [])
                    rejected.append({"name": check["id"], "group": group, "reason": str(exc),
                                     **({"attempts": attempts} if attempts else {})})
                    write_json(self.run_dir / "test-generation-errors.json", rejected)
                    self.event("check_draft_failed", name=check["id"], group=group, reason=str(exc))
                else:
                    if self.resumed_coverage is not None:
                        self.resumed_coverage["plan_sha256"] = json_digest(plan)
                    self.save_test_checkpoint(fingerprint, plan, self.resumed_coverage)
        if rejected:
            write_json(self.run_dir / "test-draft.json", plan)
            counts = ", ".join(f"{label} {sum(bool(c['code']) for c in plan[g])}/{len(plan[g])}"
                               for label, g in zip(("F2P", "P2P"), CHECK_GROUPS))
            raise CaseError("ошибки написания тестов " + ", ".join(item["name"] for item in rejected)
                            + f". Готово {counts}. Причины в test-generation-errors.json")
        (self.run_dir / "test-generation-errors.json").unlink(missing_ok=True)
        return plan

    def author_planned_check(self, facts: dict, group: str, check: dict, plan: dict, fingerprint: str) -> None:
        """Only commit a candidate to the plan after its independent review succeeds."""
        name = check["id"]
        accepted = [item for field in CHECK_GROUPS for item in plan[field] if item["code"]]
        state = self.check_designs.setdefault(name, {"original": check["criterion"]})
        if state["original"] != check["criterion"]:
            raise CaseError("сохранённый замысел проверки относится к другому критерию")
        first_revision = 1 if state.get("retry") else 0
        for revision in range(first_revision, 2):
            candidate = {**check, "criterion": state.get("rejected_criterion", check["criterion"])}
            phase = "design"
            try:
                if "design" not in state:
                    ctx = self.check_context(facts, group, candidate)
                    state["design"] = design_check(
                        self.ask_prompt, ctx, accepted, python=self.uses_builtin_python,
                        observations=state.get("observations"), feedback=state.get("feedback", ""),
                        writer_failure=bool(state.get("failures") and state["failures"][-1]["phase"] == "writer"),
                    )
                    self.save_test_checkpoint(fingerprint, plan, self.resumed_coverage)
                    self.event("test_design_checked", name=name, revision=revision,
                               observations=state["design"]["observations"], decision=state["design"]["decision"])
                design = state["design"]
                candidate["criterion"] = design["criterion"]
                scoped = {**facts, "design": design}
                finding = {"criterion": candidate["criterion"], "initial_proposal": state["original"]}
                if state.get("retry") in {"script", "design"}:
                    scoped["feedback"] = state["feedback"]
                    if self.uses_builtin_python and state["retry"] == "script":
                        scoped["probe"] = {"finding": finding, "counterexample": state["feedback"],
                                           "previous_script": state["rejected_code"]}
                phase = "writer"
                if "pending_code" in state:
                    candidate["code"] = state["pending_code"]
                else:
                    if name in self.pending_repairs:
                        self.repair_check(scoped, group, candidate)
                    else:
                        self.generate_check(scoped, group, candidate)
                    # The complete script can survive a transport failure during
                    # review. Until approval the executable plan stays untouched.
                    state["pending_code"] = candidate["code"]
                    self.save_test_checkpoint(fingerprint, plan, self.resumed_coverage)
                phase = "validation"
                signature = self.check_signature(candidate, None)
                if state.get("retry") == "script" and signature == self.check_signature(
                    {**candidate, "code": state["rejected_code"]}, None,
                ):
                    raise ExampleConflict("повторное отклонение без изменения проверяемого условия")
                duplicate = next((p for p in accepted if self.check_signature(p, None) == signature), None)
                if duplicate:
                    raise ExampleConflict(f"наблюдение уже реализовано в {duplicate['id']}, выбери иной сценарий")
                if self.uses_builtin_python:
                    self.validate_literal_expectations([*accepted, candidate])
                phase = "proof"
                if state.get("retry") == "proof":
                    finding["review_feedback"] = state["feedback"]
                state["proof"] = verify_script(
                    self.ask_prompt, self.check_context(scoped, group, candidate), python=self.uses_builtin_python,
                    finding=finding,
                )
            except CaseError as exc:
                propagate_model_failure(exc)
                record_failure(state, phase, exc, candidate["criterion"])
                self.event("test_check_rejected", name=name, phase=phase, reason=state["feedback"],
                           candidate_sha256=json_digest(candidate["code"]) if candidate.get("code") else None,
                           retry=state["retry"] if not revision else None)
                self.save_test_checkpoint(fingerprint, plan, self.resumed_coverage)
                if revision:
                    raise
            else:
                for key in ("pending_code", "retry", "rejected_code", "feedback", "rejected_criterion"):
                    state.pop(key, None)
                check.update(candidate)
                self.event("test_script_reviewed", name=name, revision=revision)
                return

    def generate_check(self, facts: dict, group: str, check: dict) -> None:
        prompt = "create_review_check" if self.kind == "review" else f"create_{self.runtime_language}_check"
        if getattr(self, "test_strategy", "builtin" if self.runtime_language in BUILTIN_RUNTIMES else "native") == "native":
            prompt = "create_unverified_check"
        name = check["id"]
        self.event("generating_check", name=name, group=group)
        check["code"] = self.write_check(name, prompt, self.check_context(facts, group, check))

    @staticmethod
    def confirmed_report(root: Path) -> dict | None:
        try:
            manifest = json.loads((root / "run-manifest.json").read_text(encoding="utf-8"))
            payload = (root / "test-coverage.json").read_bytes()
            coverage = json.loads(payload)
            if (
                sha256(payload).hexdigest() != manifest["coverage_sha256"]
                or coverage["plan_sha256"] != manifest["test_draft_sha256"]
                or coverage["status"] != "no_gaps_reported" or coverage["open_gaps"] != []
                or coverage["unallocated_requirements"] != [] or not coverage["rounds"]
            ):
                return None
            return coverage
        except (OSError, KeyError, TypeError, ValueError, RecursionError):
            return None

    def coverage_confirmed(self) -> bool:
        return self.confirmed_report(self.run_dir) is not None

    def reuse_coverage_after_regrouping(self, plan: dict) -> bool:
        # Set only by repair_tests after validating the measured package and both trials.
        if self.regrouping is None or self.retry_from is None or self.resumed_coverage is not None:
            return False
        expected, fingerprint = self.regrouping
        coverage = self.confirmed_report(self.retry_from)
        if (coverage is None or coverage.get("fingerprint") != fingerprint
                or json_digest(plan) != expected or coverage.get("contract") != {
                    key: item["quote"] for key, item in self.requirement_registry.items()
                }):
            return False
        updated = {**coverage, "plan_sha256": expected, "reused_from": str(self.retry_from)}
        self.save_test_checkpoint(fingerprint, plan, updated)
        write_json(self.run_dir / "test-coverage.json", updated)
        self.event("test_coverage_reused", source=str(self.retry_from), checks=sum(len(plan[g]) for g in CHECK_GROUPS))
        return True

    def ask_coverage(self, prompt: str, facts: dict, schema: dict, *, output: int) -> list:
        try:
            answer = self.ask_prompt(prompt, facts, schema, output=output)
            check_schema(answer, schema)
            return answer["gaps"]
        except ModelError as exc:
            identifiers = list(facts["contract"])
            if exc.code not in {"model_context", "model_length"}:
                raise
            if not identifiers:
                raise
            if len(identifiers) == 1:
                # Do not split one obligation's evidence or accept a partial negative audit.
                expanded = min(output + output // 2, self.model.num_ctx // 2)
                if exc.code != "model_length" or expanded <= output:
                    raise
                self.event("coverage_output_expanded", requirement=identifiers[0], output=expanded)
                answer = self.ask_prompt(prompt, facts, schema, output=expanded)
                check_schema(answer, schema)
                return answer["gaps"]
            self.event("coverage_partitioned", requirements=len(identifiers), reason=str(exc))

        gaps = []
        middle = len(identifiers) // 2
        for keys in (identifiers[:middle], identifiers[middle:]):
            key_set = set(keys)
            scoped = {**facts, "contract": {key: facts["contract"][key] for key in keys}, "partitioned": True}
            scoped["checks"] = [
                check for check in facts["checks"]
                if not check["requirements"] or key_set.intersection(check["requirements"])
            ]
            for name in ("previous_gaps", "feedback"):
                scoped[name] = [item for item in facts[name] if item["source"] in key_set]
            if "coverage_evidence" in facts:
                scoped["coverage_evidence"] = {
                    gap["id"]: facts["coverage_evidence"][gap["id"]] for gap in scoped["previous_gaps"]
                    if gap["id"] in facts["coverage_evidence"]
                }
            scoped["unallocated_requirements"] = [
                key for key in facts["unallocated_requirements"] if key in key_set
            ]
            if scoped.get("source_linkage_requirement") not in key_set:
                scoped.pop("source_linkage_requirement", None)
            schema_fields = schema["properties"]["gaps"]["items"]["properties"]
            batch_schema = record(gaps={"type": "array", "items": record(
                **{**schema_fields, "source": {"type": "string", "enum": keys}},
            )})
            gaps.extend(self.ask_coverage(prompt, scoped, batch_schema, output=output))
        return gaps

    def audit_test_coverage(
        self, facts: dict, plan: dict, record_rule: tuple[str, set[str]] | None, fingerprint: str,
    ) -> None:
        registry = self.requirement_registry
        sections = {key: item["quote"] for key, item in registry.items()}
        audit_facts = {key: value for key, value in facts.items() if key not in {
            "instruction", "context_conditions", "requirement_registry",
        }}
        audit_facts["contract"] = sections
        prompt = "audit_review_coverage" if self.kind == "review" else "audit_test_coverage"
        allowed_groups = list(CHECK_GROUPS) if self.kind != "review" or facts["review_result_exists"] else ["fail_to_pass"]
        gap_fields = {
            "source": {"type": "string", "enum": list(sections)}, "id": STRING,
            "group": {"type": "string", "enum": allowed_groups},
            "reason": STRING, "criterion": STRING,
        }
        schema = record(gaps={"type": "array", "items": record(**gap_fields)})
        path = self.run_dir / "test-coverage.json"
        report = {"status": "pending", "fingerprint": fingerprint, "contract": sections, "rounds": [], "open_gaps": []}
        excerpts = facts.get("source_excerpts", {})
        source_requirement = None
        if self.kind == "review":
            report["evaluation"] = "executable predicates with model coverage audit"
            report["text_limit"] = "Lexical predicates cover measured forms, including declared paraphrase groups."
            source_requirement = next((
                key for key, item in registry.items() if item["required"] and FINDING_OBLIGATION.search(item["quote"])
            ), None)
            if source_requirement:
                audit_facts["source_linkage_requirement"] = source_requirement
        open_gaps = {}
        feedback = []
        authored = set()
        awaiting_review = set()
        prior_rounds = []
        saved = self.resumed_coverage
        if saved is not None:
            if (saved.get("fingerprint") != fingerprint or saved.get("contract") != sections
                    or saved.get("plan_sha256") != json_digest(plan)):
                raise CaseError("аудит относится к другому плану или контракту")
            if saved.get("status") == "unresolved":
                for gap in saved.get("open_gaps", []):
                    check_schema(gap, schema["properties"]["gaps"]["items"])
                    open_gaps[gap["id"]] = gap
                prior_rounds = saved.get("rounds", [])
                if prior_rounds:
                    feedback = prior_rounds[-1].get("rejected", [])
                    successful = {
                        check["id"] for group in CHECK_GROUPS for check in plan[group]
                        if check["code"] and (gap := open_gaps.get(check["id"]))
                        and gap["group"] == group and sections[gap["source"]] in check["requirements"]
                    }
                    authored = successful.intersection(saved["editable_checks"])
                    awaiting_review = authored.intersection(prior_rounds[-1]["added"])
                self.event("coverage_state_resumed", pending=len(open_gaps))
        if prior_rounds:
            report.update(status="unresolved", open_gaps=list(open_gaps.values()), rounds=prior_rounds)

        attempted = set(saved.get("rejected_requests", [])) if saved else set()
        repairs = dict(saved.get("repairable_requests", {})) if saved else {}
        revised = set(saved.get("revised_requests", [])) if saved else set()
        proposals = dict(saved.get("pending_revisions", {})) if saved else {}
        failures = dict(saved.get("rejection_reasons", {})) if saved else {}

        def save_audit() -> None:
            digest = json_digest(plan)
            changed = report.get("plan_sha256") != digest
            report["plan_sha256"] = digest
            report["editable_checks"] = sorted(authored)
            report["rejected_requests"] = sorted(attempted)
            report["rejection_reasons"] = failures.copy()
            report["repairable_requests"] = repairs.copy()
            report["revised_requests"] = sorted(revised)
            report["pending_revisions"] = proposals.copy()
            self.save_test_checkpoint(fingerprint, plan, report)
            if changed:
                write_json(self.run_dir / "test-draft.json", plan)
            write_json(path, report)

        save_audit()
        for index in range(1, 5):
            # Only unchanged checks can support a gap. Evidence is advisory until
            # the next full audit, including after an interrupted generation.
            evidence = {}
            if report["rounds"]:
                for key, proof in report["rounds"][-1].get("evidence", {}).items():
                    gap = open_gaps.get(key)
                    if gap and any(
                        item["id"] == proof["check"] and sections[gap["source"]] in item["requirements"]
                        and json_digest(item["code"]) == proof["sha256"]
                        for item in plan[gap["group"]]
                    ):
                        evidence[key] = proof
                        awaiting_review.add(key)
                    else:
                        awaiting_review.discard(key)
            checks = []
            allocated = set()
            for group in CHECK_GROUPS:
                for check in plan[group]:
                    name = check["id"]
                    code = check["code"]
                    allocated.update(check["requirements"])
                    if name == REVIEW_INTEGRITY:
                        code = "Checks the SHA-256 of each protected file against the initial snapshot."
                    source_evidence = None
                    verified_findings = 0
                    if self.kind == "review" and name != REVIEW_INTEGRITY:
                        condition = json.loads(code)
                        source_evidence = condition.get("source_evidence")
                        verified_findings = verified_finding_count(condition, excerpts)
                        code = [
                            {"path": path, "op": operation, "expected": expected}
                            for path, operation, expected in review_assertions(condition)
                        ]
                    entry = {"id": name, "group": group, "criterion": check["criterion"]}
                    if self.kind == "review":
                        entry["verified_source_findings"] = verified_findings
                    if source_evidence:
                        entry["source_evidence"] = source_evidence
                    if (observation := self.check_observation(check)) is None:
                        entry["code"] = code
                    else:
                        entry["observed_assertions"] = observation
                    entry["requirements"] = [
                        key for key, quote in sections.items() if quote in check["requirements"]
                    ]
                    checks.append(entry)
            unallocated = [
                key for key, source in registry.items() if source["required"] and source["quote"] not in allocated
            ]
            gaps = self.ask_coverage(
                prompt, {
                    **audit_facts, "checks": checks,
                    **({"coverage_evidence": evidence} if evidence else {}),
                    "feedback": [item for item in feedback
                                 if self.kind != "review" or item["id"] != REVIEW_SOURCE_LINK],
                    "previous_gaps": [gap for gap in open_gaps.values()
                                      if self.kind != "review" or gap["id"] != REVIEW_SOURCE_LINK],
                    "unallocated_requirements": unallocated,
                },
                schema, output=1200 if self.kind == "code" else 2000,
            )
            if self.kind == "review":
                linked = [check["id"] for check in checks if check["verified_source_findings"]]
                report["source_linkage"] = {"requirement": source_requirement, "checks": linked}
                if any(gap["id"] == REVIEW_SOURCE_LINK for gap in gaps):
                    raise StageRetryError("ID проверки связи с исходником зарезервирован сборщиком", prompt)
                if source_requirement and not linked:
                    gaps.append({
                        "id": REVIEW_SOURCE_LINK, "source": source_requirement, "group": "fail_to_pass",
                        "reason": "Форма отчёта может пройти без замечаний, подтверждённых исходником.",
                        "criterion": (
                            "Замечание в отчёте связывает элемент исходника с конкретной конструкцией "
                            "и её следствием, подтверждёнными цитатой из входного файла."
                        ),
                    })
            if len({gap["id"] for gap in gaps}) != len(gaps):
                raise StageRetryError("аудит вернул повторяющиеся идентификаторы пробелов", prompt)
            if any(
                gap["id"] in open_gaps and any(gap[field] != open_gaps[gap["id"]][field] for field in ("source", "group"))
                for gap in gaps
            ):
                raise StageRetryError("аудит изменил норму или группу существующего пробела", prompt)
            if self.kind == "review":
                # Only the builder can supply the source-linkage obligation.
                reserved = [gap for gap in gaps if gap["id"] == REVIEW_SOURCE_LINK]
                gaps, aliases = reconcile_gaps(
                    {key: gap for key, gap in open_gaps.items() if key != REVIEW_SOURCE_LINK},
                    [gap for gap in gaps if gap["id"] != REVIEW_SOURCE_LINK],
                )
                gaps.extend(reserved)
            else:
                gaps, aliases = reconcile_gaps(open_gaps, gaps)
            outstanding = {gap["id"]: gap for gap in gaps}
            for identifier, gap in open_gaps.items():
                if self.kind == "review" and identifier == REVIEW_SOURCE_LINK:
                    continue
                if identifier not in outstanding and identifier not in awaiting_review:
                    outstanding[identifier] = gap
            open_gaps = outstanding
            authored.intersection_update(open_gaps)
            awaiting_review.clear()
            feedback = []
            round_report = {"reviewed": [check["id"] for check in checks], "gaps": gaps, "added": [], "rejected": feedback}
            if aliases:
                round_report["aliases"] = aliases
            report["rounds"].append(round_report)
            report["open_gaps"] = list(open_gaps.values())
            report["unallocated_requirements"] = unallocated
            self.event("test_coverage_reviewed", round=index, checks=len(checks), gaps=len(open_gaps))
            if not open_gaps:
                proposals.clear()
                report["status"] = "unresolved"
                if unallocated:
                    save_audit()
                    raise CoverageUnresolved(
                        "обязательные нормы остались без исполняемой проверки: "
                        + ", ".join(unallocated) + ", см. requirements.json и test-coverage.json"
                    )
                report["status"] = "no_gaps_reported"
                save_audit()
                return
            report["status"] = "unresolved"
            save_audit()
            if index == 4:
                report["reason"] = f"остались непокрытые сценарии ({len(open_gaps)}), исчерпаны раунды аудита"
                save_audit()
                raise CoverageUnresolved(report["reason"] + ", см. test-coverage.json")
            reviewed_state = json_digest(checks)
            repeated = 0
            for gap in open_gaps.values():
                request = [reviewed_state, gap["source"], gap["group"], gap["id"] == REVIEW_SOURCE_LINK]
                if self.kind == "code" and self.uses_builtin_python:
                    request.extend([gap["criterion"].strip(), gap["reason"].strip()])
                else:
                    request.append(" ".join(gap["criterion"].split()))
                key = json_digest(request)
                # Another gap may have changed the suite without changing the
                # failed writer's inputs. Its recovery must still change strategy.
                repair_key = json_digest([gap["source"], gap["group"], gap["criterion"], gap["reason"]])
                repair = repairs.get(repair_key) if repair_key not in revised else None
                if key in attempted and not repair:
                    repeated += 1
                    feedback.append({**gap, "rejected_because": failures.get(key, "критерий уже отклонён"),
                                     "skipped_repeat": True})
                    continue
                try:
                    proposal = gap
                    if repair:
                        if repair_key not in proposals:
                            proposals[repair_key] = self.revise_gap(facts, gap, sections[gap["source"]], checks, repair)
                            save_audit()
                        proposal = {**proposals[repair_key], "id": gap["id"]}
                        round_report.setdefault("revisions", {})[gap["id"]] = proposal["criterion"]
                    if self.kind == "code" and (len(proposal["criterion"]) > 280 or len(proposal["reason"]) > 220):
                        raise CheckAuthoringError("сформулируй один проверяемый сценарий и короткую причину")
                    proof = self.add_coverage_check(
                        facts, plan, sections, proposal, record_rule, replace=gap["id"] in authored,
                        allow_existing=not repair and gap["id"] not in evidence,
                        original=gap if repair else None,
                    )
                except CaseError as exc:
                    propagate_model_failure(exc)
                    if not repair and isinstance(exc, CheckAuthoringError) and gap["id"] != REVIEW_SOURCE_LINK:
                        repairs[repair_key] = str(exc)[:520]
                    attempted.add(key)
                    failures[key] = str(exc)[:520]
                    feedback.append({**gap, "rejected_because": str(exc)})
                else:
                    if proof:
                        round_report.setdefault("evidence", {})[gap["id"]] = proof
                    if not proof or proof["check"] == gap["id"]:
                        round_report["added"].append(gap["id"])
                        authored.add(gap["id"])
                    awaiting_review.add(gap["id"])
                if repair:
                    proposals.pop(repair_key, None)
                    revised.add(repair_key)
                save_audit()
            if repeated == len(open_gaps):
                detail = ("аудит не вернул замечаний, но прежние пробелы не получили подтверждения"
                          if not gaps else "для оставшихся пробелов нет новых вариантов после отказов")
                report["reason"] = f"остались непокрытые сценарии ({len(open_gaps)}), {detail}"
                self.event("coverage_stalled", round=index, gaps=list(open_gaps))
                save_audit()
                raise CoverageUnresolved(report["reason"] + ", см. test-coverage.json")

    def revise_gap(self, facts: dict, gap: dict, quote: str, checks: list[dict], reason: str) -> dict:
        """One targeted reformulation per failed request. The original gap stays open."""
        request = {
            "check": {"requirements": [quote], "criterion": gap["criterion"]},
            "reason": gap["reason"], "feedback": reason, "group": gap["group"],
            "task_kind": self.kind, "targets": facts["targets"],
            "source_excerpts": facts.get("source_excerpts", {}),
            "covered_criteria": [item["criterion"] for item in checks if gap["source"] in item["requirements"]],
        }
        for field in ("report_structure", "review_format", "test_language", "source_language"):
            if field in facts:
                request[field] = facts[field]
        shorten_reason = self.kind == "code" and len(gap["reason"]) > 220
        schema = record(criterion=STRING, **({"reason": STRING} if shorten_reason else {}))
        answer = self.ask_prompt("revise_test_criterion", request, schema, output=450)
        check_schema(answer, schema)
        criterion = answer["criterion"].strip()
        if not quote.strip() or not criterion or " ".join(criterion.split()) == " ".join(gap["criterion"].split()):
            raise CaseError("исправленный критерий должен предлагать другое наблюдение той же нормы")
        reason = answer["reason"].strip() if shorten_reason else gap["reason"]
        return {**gap, "criterion": criterion, "reason": reason}

    def add_coverage_check(
        self, facts: dict, plan: dict, sections: dict[str, str], gap: dict, record_rule: tuple[str, set[str]] | None,
        *, replace: bool = False, allow_existing: bool = True, original: dict | None = None,
    ) -> dict | None:
        name, group, criterion = gap["id"], gap["group"], gap["criterion"].strip()
        existing = [check for field in CHECK_GROUPS for check in plan[field]]
        if replace:
            previous_check = next((check for check in plan[group] if check["id"] == name), None)
            if previous_check is None or sections.get(gap["source"]) not in previous_check["requirements"]:
                raise CaseError("при исправлении проверки нельзя менять её группу или требование")
            existing = [check for check in existing if check["id"] != name]
        if (
            not CHECK_ID.fullmatch(name) or name in (REVIEW_INTEGRITY, REVIEW_CARDINALITY)
            or name in {check["id"] for check in existing}
        ):
            raise CaseError("нужен новый уникальный идентификатор проверки")
        if gap["source"] not in sections or not criterion or not gap["reason"].strip():
            raise CaseError("укажи раздел контракта и конкретный отсутствующий сценарий")
        if self.kind == "code" and group == "fail_to_pass" and extra_exceptions(criterion, sections[gap["source"]]):
            if not allow_existing or replace:
                raise CheckAuthoringError("класс исключения не указан в этой норме, исправь критерий")
            try:
                return assess_claim(self.ask_prompt, gap, sections[gap["source"]], plan[group],
                                    python=self.uses_builtin_python)
            except CaseError as exc:
                propagate_model_failure(exc)
                raise CheckAuthoringError(str(exc)) from exc
        focused = self.kind == "code" and self.uses_builtin_python and (
            python_call_scenario(criterion, self.previews) is not None
            or any(python_call_observation(item["code"]) for item in existing)
        )
        normalized = " ".join(criterion.casefold().split())
        if not focused and any(normalized == " ".join(check["criterion"].casefold().split()) for check in existing):
            raise CaseError("предложенный критерий уже проверяется")
        if self.kind == "review" and group == "pass_to_pass" and not facts["review_result_exists"]:
            raise CaseError("проверки нового отчёта относятся к fail_to_pass")
        check = {"id": name, "requirements": [sections[gap["source"]]], "criterion": criterion, "code": ""}
        if self.kind == "review" and name == REVIEW_SOURCE_LINK:
            facts = {**facts, "require_source_finding": True}
        proof = None
        finding = {**original, "proposed_criterion": criterion} if original else gap
        if focused:
            probe = {"finding": finding}
            candidate = matching_call(gap, sections[gap["source"]], plan[group], self.previews)
            if candidate:
                probe["previous_script"] = candidate["code"]
                if allow_existing and not replace:
                    try:
                        return review_probe(self.ask_prompt, self.check_context(facts, group, candidate),
                                            candidate["code"], finding=finding)
                    except CaseError as exc:
                        propagate_model_failure(exc)
                        probe["counterexample"] = str(exc)
            if replace:
                probe["previous_script"] = previous_check["code"]
            facts = {**facts, "probe": probe}
        if self.kind == "code":
            try:
                context = self.check_context(facts, group, check)
                design = design_check(self.ask_prompt, context, existing, python=self.uses_builtin_python)
            except CaseError as exc:
                propagate_model_failure(exc)
                raise CheckAuthoringError(str(exc)) from exc
            facts = {**facts, "design": design}
            check["criterion"] = design["criterion"]
        signatures = {self.check_signature(item, record_rule) for item in existing}
        for attempt in range(2 if self.kind == "code" else 1):
            if not check["code"]:
                try:
                    self.generate_check(facts, group, check)
                except CaseError as exc:
                    propagate_model_failure(exc)
                    raise CheckAuthoringError(str(exc)) from exc
            try:
                signature = self.check_signature(check, record_rule)
                if replace and signature == self.check_signature(previous_check, record_rule):
                    raise CaseError("повторная генерация не изменила наблюдаемое условие проверки")
                if signature in signatures:
                    raise CaseError("предложенный код дублирует существующую проверку")
                if self.kind == "code" and self.uses_builtin_python:
                    self.validate_literal_expectations([*existing, check])
                if self.kind == "code":
                    try:
                        proof = verify_script(self.ask_prompt, self.check_context(facts, group, check),
                                              python=self.uses_builtin_python, finding=finding)
                    except CaseError as exc:
                        propagate_model_failure(exc)
                        if not attempt and isinstance(exc, ModelError):
                            finding = {**finding, "review_feedback": str(exc)[:520]}
                            self.event("coverage_proof_retry", name=name, reason=str(exc))
                            continue
                        raise CheckAuthoringError(str(exc)) from exc
                break
            except CaseError as exc:
                propagate_model_failure(exc)
                if not focused or attempt:
                    raise
                facts = {**facts, "probe": {"finding": finding, "previous_script": check["code"],
                                            "counterexample": str(exc)}}
                check["code"] = ""
                self.event("coverage_probe_retry", name=name, reason=str(exc))
        if replace:
            for field in CHECK_GROUPS:
                plan[field] = [previous for previous in plan[field] if previous["id"] != name]
        plan[group].append(check)
        return proof

    def plan_from_draft(self, draft: dict, *, regression: dict | None = None) -> dict:
        registry = self.requirement_registry
        integrity = self.review_integrity_ids
        linked = integrity | {item["requirement"] for group in CHECK_GROUPS for item in draft[group]}
        plan = {
            "fail_to_pass": [],
            "pass_to_pass": [],
            "anti_cheat": [registry[key]["quote"] for key in draft["anti_cheat_ids"] if key in linked],
        }
        for group in CHECK_GROUPS:
            for item in draft[group]:
                if item["requirement"] in integrity:
                    continue
                if self.kind == "code" and "observations" in item:
                    self.check_designs[item["id"]] = {
                        "original": item["criterion"], "observations": item["observations"],
                    }
                plan[group].append({
                    "id": item["id"], "requirements": [registry[item["requirement"]]["quote"]],
                    "criterion": item["criterion"], "code": item.get("code", ""),
                })
        if regression:
            reserved = {item["id"] for group in CHECK_GROUPS for item in plan[group]}
            name = regression["id"]
            suffix = 1
            while name in reserved:
                suffix += 1
                name = f"{regression['id']}_{suffix}"
            plan["pass_to_pass"].append({**regression, "id": name})
        if self.kind == "review" and (protected := getattr(self, "protected_source_hashes", self.source_hashes)):
            plan["pass_to_pass"].append({
                "id": REVIEW_INTEGRITY, "requirements": [
                    source["quote"] for key, source in registry.items() if key in integrity
                ] or ["Проверяемые входные артефакты сохраняются при ревью."],
                "criterion": "Путь и SHA-256 каждого исходного файла совпадают со снимком среды.",
                "code": (
                    "from hashlib import sha256\nfrom pathlib import Path\n"
                    f"for name, expected in {protected!r}.items():\n"
                    "    source = Path('/app') / name\n"
                    "    assert source.is_file() and sha256(source.read_bytes()).hexdigest() == expected\n"
                ),
            })
        validate_checks(plan)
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
        return {
            "test_language": facts["test_language"], "group": group, "check": check,
            "source_language": facts.get("source_language", self.language),
            "instruction": facts["instruction"], "contract": facts["contract"],
            "source_excerpts": sources, "targets": facts["targets"],
            **({"goal": facts["goal"]} if facts.get("goal") else {}),
            **({"probe": facts["probe"]} if "probe" in facts else {}),
            **({"feedback": facts["feedback"]} if "feedback" in facts else {}),
            **({"design": facts["design"]} if "design" in facts else {}),
            **({"native": facts["native"]} if "native" in facts else {}),
        }

    @cached_property
    def review_documents(self) -> dict[str, str]:
        documents = {"instruction.md": self.instruction}
        repo = self.candidate / "environment/repo"
        pending = set(self.source_paths)
        budget = 2_000_000
        while pending:
            corpus = "\n".join(documents.values())
            linked = sorted(path for path in pending if named_path(corpus, path.as_posix()))
            if not linked:
                break
            pending.difference_update(linked)
            for path in linked:
                if path in self.targets or path.suffix.casefold() not in {".json", ".txt", ".md", ".rst", ".yaml", ".yml"}:
                    continue
                file = repo / path
                size = file.stat().st_size
                if size > min(1_000_000, budget):
                    self.event("review_document_unread", source=path.as_posix(), size=size)
                    continue
                try:
                    content = file.read_text(encoding="utf-8-sig")
                except UnicodeError:
                    continue
                # Source diffs retain their own line evidence. Their contents do not define output schema.
                if "\0" not in content and not content.lstrip().startswith(("diff --git ", "oldPath: ")):
                    documents[f"repo/{path.as_posix()}"] = content
                    budget -= size
        return documents

    def review_prompt_documents(self, focus: str) -> dict[str, str]:
        excerpts = {}
        budget = self.model.num_ctx // 3
        for path, document in self.review_documents.items():
            contents = document.encode("utf-8")
            excerpt, _ = public_excerpt(path, contents, min(budget, 4800), focus)
            if excerpt:
                excerpts[path] = excerpt
                budget -= len(excerpt.encode("utf-8"))
        return excerpts

    def ask_review_values(self, facts: dict, declared: list | None, feedback: dict) -> dict:
        schema = REVIEW_VALUES_BINDING if declared is not None else REVIEW_VALUES_SCHEMA
        criterion = facts["check"]["criterion"]
        path = self.report_contract.array_for(criterion)
        fields = schema["properties"]
        if path is not None:
            pointer = "".join("/" + part.replace("~", "~0").replace("/", "~1") for part in path)
            fields = {**fields, "pointer": {**STRING, "enum": [pointer]}}
            keys = self.report_contract.fields_for(path, criterion)
            if len(keys) == 1:
                fields["field"] = {**STRING, "enum": keys}
        return self.ask_prompt(
            "create_review_values_check", {
                "criterion": criterion, "requirements": facts["check"]["requirements"],
                "documents": self.review_prompt_documents(criterion), "declared_values": declared, **feedback,
            }, record(**fields), output=500,
        )

    @cached_property
    def report_contract(self) -> ReportContract:
        contract = ReportContract(self.review_documents)
        contract.infer_comparison()
        # apply_comparison rejects every ambiguous rule and every rule without
        # candidates. Those are exactly the rules infer_comparison leaves open.
        write_json(self.run_dir / "report-comparison.json", {
            "bindings": contract.comparison_evidence, "unresolved": contract.unresolved_comparisons, "attempts": [],
        })
        return contract

    def write_json_review_check(self, name: str, facts: dict) -> str:
        check = facts["check"]
        criterion = check["criterion"]
        contract = self.report_contract
        require_source = facts.get("require_source_finding", False)
        encoded = None if require_source else contract.compile_public(criterion)
        if encoded is not None:
            assertions = review_assertions(encoded)
            self.event("review_condition_compiled", name=name, operation=assertions[0][1])
            return json.dumps(encoded, ensure_ascii=False)

        declared = None if require_source else explicit_review_alternatives(criterion)
        schema = contract.model_schema(None if require_source else criterion)
        if require_source:
            schema = {"anyOf": [
                variant for variant in schema["anyOf"]
                if variant["properties"]["op"]["enum"][0] in {"source_records", "unsupported"}
            ]}
        selected_path = contract.array_for(criterion)
        arrays = {
            path: {
                "path": path, "fields": sorted(fields), "text_minimums": contract.text_lengths.get(path, {}),
                "allowed_values": contract.options.get(path, {}),
            }
            for path, fields in sorted(contract.arrays.items())
        }
        context = {
            "criterion": criterion, "requirements": check["requirements"],
            "source_excerpts": facts.get("source_excerpts", {}),
            "arrays": list(arrays.values()) if selected_path is None else [arrays[selected_path]],
            "paths": sorted(contract.paths),
            "array_for_criterion": selected_path,
        }
        if require_source:
            context["require_source_finding"] = True
        if "oracle_outcome" in facts:
            context["prior_outcomes"] = {"base": facts.get("base_outcome"), "oracle": facts["oracle_outcome"]}
        revise = False
        for attempt in range(1, MAX_ATTEMPTS + 1):
            raw = None
            try:
                if declared is not None:
                    raw = self.ask_review_values(facts, declared, (
                        {"feedback": context["feedback"]} if "feedback" in context else {}
                    ))
                    path, op, expected = review_assertions(review_values_condition(raw, declared, self.review_documents))[0]
                    if raw["field"] not in contract.arrays.get(tuple(path), ()):
                        raise CaseError("путь допустимых значений отсутствует в публичном JSON-формате")
                    comparison = "case_insensitive" if raw["field"] in contract.casefold.get(tuple(path), ()) else "exact"
                    if raw["comparison"] != comparison:
                        raise CaseError("предложенный режим сравнения расходится с правилом для этого поля")
                    encoded = review_spec(path, op, expected)
                elif revise:
                    revision_schema = contract.model_schema(criterion, revision=True)
                    request = {**context, "arrays": list(arrays.values()), "group": facts.get("group"),
                               "target": facts["targets"][0]}
                    request.pop("array_for_criterion")
                    raw = self.ask_prompt("revise_review_json_check", request, revision_schema, output=1300)
                    check_schema(raw, revision_schema)
                    if raw["op"] == "unsupported":
                        raise CaseError("не найдено исполняемое условие отчёта для исходного требования")
                    revised = " ".join(raw["criterion"].split())
                    if not revised or revised.casefold() == " ".join(criterion.casefold().split()):
                        raise CaseError("нужен новый наблюдаемый критерий отчёта по тому же требованию")
                    condition = {key: value for key, value in raw.items() if key != "criterion"}
                    encoded = contract.compile_model(condition, revised, context["source_excerpts"])
                    check["criterion"] = revised
                    self.event("check_criterion_revised", name=name, operation=raw["op"], attempt=attempt)
                else:
                    budget = 1300 if require_source or "source_records" in contract.model_operations(criterion) else 350
                    raw = self.ask_prompt("create_review_json_check", context, schema, output=budget)
                    check_schema(raw, schema)
                    encoded = contract.compile_model(
                        raw, None if require_source else criterion, context["source_excerpts"],
                    )
                if require_source and not verified_finding_count(encoded, context["source_excerpts"]):
                    raise CaseError("проверка должна требовать хотя бы одно объяснённое замечание с цитатой исходника")
                return json.dumps(encoded, ensure_ascii=False)
            except CaseError as exc:
                propagate_model_failure(exc)
                if self.debug and raw is not None:
                    write_json(self.run_dir / f"rejected-check-{name}-{attempt}.json", {"reason": str(exc), "response": raw})
                if attempt == MAX_ATTEMPTS:
                    raise CaseError(f"проверка {name}: {exc}") from None
                unsupported = isinstance(raw, dict) and raw.get("op") == "unsupported"
                if not require_source and "oracle_outcome" not in facts and declared is None and (attempt >= 2 or unsupported):
                    revise = True
                context.update(feedback=str(exc), attempt=attempt + 1)
                self.event("check_generation_retry", name=name, reason=str(exc), attempt=attempt)

    def write_text_review_check(self, name: str, facts: dict) -> str:
        context = {
            "criterion": facts["check"]["criterion"], "requirements": facts["check"]["requirements"],
            "targets": facts["targets"], "source_excerpts": facts.get("source_excerpts", {}),
        }
        require_source = facts.get("require_source_finding", False)
        schema = TEXT_REPORT_CONDITION
        if require_source:
            context["require_source_finding"] = True
            schema = {"anyOf": [SOURCE_FRAGMENT_CONDITION]}
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                raw = self.ask_prompt("create_text_review_check", context, schema, output=800)
                check_schema(raw, schema)
                encoded = self.report_contract.compile_text(raw, context["source_excerpts"])
                if require_source and not verified_finding_count(encoded, context["source_excerpts"]):
                    raise CaseError("проверка должна требовать хотя бы одно объяснённое замечание с цитатой исходника")
                return json.dumps(encoded, ensure_ascii=False)
            except CaseError as exc:
                propagate_model_failure(exc)
                if attempt == MAX_ATTEMPTS:
                    raise CaseError(f"проверка {name}: {exc}") from None
                if context.get("feedback") == str(exc):
                    raise CaseError(f"проверка {name}: повторное отклонение без изменений: {exc}") from exc
                if str(exc) == UNSUPPORTED_LITERAL and context["source_excerpts"]:
                    context["source_only"] = True
                    schema = SOURCE_FRAGMENT_CONDITION
                context["feedback"] = str(exc)
                self.event("check_generation_retry", name=name, reason=str(exc), attempt=attempt)

    def write_check(self, name: str, prompt: str, facts: dict) -> str:
        feedback = {}
        raw_python = False
        scenario = None
        binding = None
        bound = False
        alias = False
        probe = facts.get("probe")
        split = False
        parts = {}
        reject_stub_error = False
        review = prompt == "create_review_check"
        if review and PurePosixPath(facts["targets"][0]).suffix.casefold() == ".json":
            return self.write_json_review_check(name, facts)
        if review and facts.get("review_format") == "text":
            return self.write_text_review_check(name, facts)
        expectation_schema = PYTHON_CALL_SCHEMA
        exact_result_type = True
        if prompt in {"create_python_check", "repair_test"} and self.uses_builtin_python:
            criterion = facts["check"]["criterion"]
            observations = set(facts.get("design", {}).get("observations", []))
            if observations == {"source"} and not probe and "previous_failed_check" not in facts:
                static = source_check(facts, facts["check"]["requirements"], getattr(self, "source_hashes", {}))
                if static and static[0] == facts["group"]:
                    validate_python_assertion(static[1], name, self.previews, facts["targets"])
                    self.event("python_source_check_compiled", name=name, group=static[0])
                    return static[1]
            if not probe and not observations - {"result", "exception"}:
                scenario = python_call_scenario(criterion, facts["source_excerpts"])
            binding = python_test_binding(facts["source_excerpts"], facts["targets"])
            bound = bool(binding and (probe or "/" in binding[0]))
            reject_stub_error = bool(
                binding and python_stub(binding[1]) and facts.get("group") == "fail_to_pass"
                and "NotImplementedError" not in facts["instruction"]
                and not any("NotImplementedError" in quote for quote in facts["check"]["requirements"])
            )
            exact_result_type = bool(re.search(
                r"\btype\s*\(|\bisinstance\b|return type|тип (?:результата|возвращаемого значения)|"
                r"\breturns?\s+(?:an?\s+)?(?:int|float|bool|str|bytes|list|tuple|dict|set)\b",
                " ".join((criterion, *facts["check"]["requirements"])), re.I,
            ))
            if not exact_result_type:
                expectation_schema = record(**{
                    **PYTHON_CALL_SCHEMA["properties"],
                    "outcome": {"type": "string", "enum": ["value", "exception", "unsupported"]},
                })
            compilers = []
            if binding and not binding[1].decorator_list and "previous_failed_check" not in facts:
                # Prefer literal data and builder-owned instrumentation. A custom
                # fixture is still useful for APIs outside the built-in tools.
                if observations in ({"relative_order"}, {"relation"}):
                    compilers = [compile_instrument]
                elif observations and observations <= {"cost", "interaction"}:
                    compilers = [compile_instrument, compile_measurement]
                    if not observations_for(facts["check"]["requirements"], criterion, []):
                        compilers.reverse()
                elif not probe and (observations == {"exception"} or observations & {"identity", "state"}
                                    and observations <= {"result", "identity", "state"}):
                    compilers = [compile_observation]
                elif not probe and observations == {"behavior"} and reject_stub_error:
                    compilers = [compile_measurement]
            for compiler in compilers:
                try:
                    body = compiler(self.ask_prompt, binding, {**facts, **feedback})
                    if body:
                        validate_python_assertion(body, name, self.previews, facts["targets"],
                                                  reject_stub_error=reject_stub_error)
                        self.event("python_operation_compiled", name=name, compiler=compiler.__name__,
                                   observations=sorted(observations))
                        return body
                    self.event("python_operation_fallback", name=name, compiler=compiler.__name__,
                               reason="script requested")
                except (CaseError, SyntaxError) as exc:
                    propagate_model_failure(exc)
                    # A template is an optimization, never a reason to drop a
                    # valid criterion or to approve a partial observation.
                    feedback = {"feedback": str(exc)[:400]}
                    self.event("python_operation_fallback", name=name, compiler=compiler.__name__,
                               reason=feedback["feedback"])
                bound, scenario = True, None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            raw = None
            previous_strategy = (raw_python, bound, alias, split, bool(parts), scenario)
            try:
                schema = REVIEW_CONDITION_SCHEMA if review else CHECK_CODE_SCHEMA
                if scenario is not None:
                    expectation_facts = {
                        "instruction": facts["instruction"], **public_python_context(facts),
                        "call": scenario[2], "function": scenario[1], "check": facts["check"], **feedback,
                    }
                    if "design" in facts:
                        # The second derivation must not be primed by a proposed answer.
                        expectation_facts["check"] = {"requirements": facts["check"]["requirements"]}
                    if "previous_failed_check" in facts:
                        expectation_facts["previous_failed_check"] = facts["previous_failed_check"]
                    raw = self.ask_prompt(
                        "expect_python_call", expectation_facts, expectation_schema, output=340,
                    )
                    if "design" not in facts and raw["outcome"] == "value" and (
                        expression := criterion_expectation(facts["check"]["criterion"])
                    ):
                        raw = {**raw, "expected": expression}
                    if raw["outcome"] == "value" and not raw["expected"].strip():
                        expression = self.ask_prompt(
                            "expect_python_value", expectation_facts, None, output=150,
                        )
                        raw = {**raw, "expected": expression}
                    if raw["outcome"] != "unsupported":
                        if raw["outcome"] == "exception" and facts.get("group") == "fail_to_pass" and extra_exceptions(
                            raw["expected"], "\n".join(facts["check"]["requirements"]),
                        ):
                            raise CaseError("не требуй не указанное в этой норме исключение, сверь аргументы с контрактом")
                        if not exact_result_type:
                            raw = {**raw, "result_type": "any"}
                        body = python_call_check(scenario, raw)
                        validate_python_assertion(body, name, self.previews, facts["targets"],
                                                  reject_stub_error=reject_stub_error)
                        self.event("python_expectation_compiled", name=name, call=scenario[2], **raw)
                        return body
                    scenario = None
                    # The expected value cannot express the requested observation.
                    probe = {"finding": {"criterion": criterion}}
                    bound = binding is not None
                script_facts = {**facts, **feedback}
                if bound:
                    module, function = binding
                    symbol = "_subject" if alias else function.name
                    prelude = python_import(module, function.name, symbol if alias else None)
                    script_facts = bound_context(script_facts, function, symbol)
                if probe:
                    script_facts["probe"] = probe
                if split:
                    raw = split_script(self.ask_prompt, script_facts,
                                       facts.get("test_language", self.runtime_language), prompt, parts)
                elif probe:
                    raw = self.ask_prompt("create_python_probe", script_facts, None, output=950)
                elif bound:
                    budget = 1000 if observations & {"interaction", "behavior", "cost", "source", "identity"} else 550
                    raw = self.ask_prompt("create_bound_python_check", script_facts, None, output=budget)
                elif raw_python:
                    raw = self.ask_prompt("repair_python_syntax", script_facts, None, output=750)
                else:
                    raw = self.ask_prompt(prompt, script_facts, schema, output=750)
                if review:
                    encoded = review_condition(raw, report_name=facts["targets"][0])
                    review_assertions(encoded)
                    return json.dumps(encoded, ensure_ascii=False)
                body = code_body(raw if raw_python or bound or probe or split else raw["code"],
                                 facts.get("test_language", self.runtime_language))
                if prompt == "create_unverified_check":
                    if "native" in facts and (FAILURE_MARKER not in body or body.count(SUCCESS_MARKER) != 1):
                        raise CaseError("требуется один BKAS_CHECK_PASSED в выполняемом тесте и BKAS_CHECK_FAILED при ошибке")
                elif self.uses_builtin_python:
                    body = require_expected_exception(invoke_standalone_check(body))
                    if bound:
                        body = retain_identity_input(body, symbol)
                        body = bind_python_check(body, prelude, symbol, facts["targets"][0])
                    validate_python_assertion(body, name, self.previews, facts["targets"],
                                              reject_stub_error=reject_stub_error)
                    if "design" not in facts and "probe" not in facts and (probe or bound and reject_stub_error):
                        try:
                            review_probe(self.ask_prompt, facts, body)
                        except CaseError as exc:
                            propagate_model_failure(exc)
                            probe = {"finding": {"criterion": criterion}, "counterexample": str(exc),
                                     "previous_script": body}
                            raise
                elif self.runtime_language == "javascript":
                    body = javascript_project_imports(
                        body, {str(path) for path in self.source_paths | set(self.targets)},
                    )
                    if not re.search(r"\bassert\b", body):
                        raise CaseError("в JavaScript-проверке отсутствует утверждение")
                elif self.runtime_language == "java":
                    if not re.search(r"\b(?:assert|AssertionError)\b", body):
                        raise CaseError("в проверке отсутствует утверждение")
                    if (
                        re.search(r"\.\s*getMessage\s*\(\s*\)\s*(?:\.\s*(?:equals|contains|matches|startsWith|endsWith)\s*\(|[!=]=)",
                                  body)
                        and not re.search(r"\bmessage\b|сообщени", self.instruction, re.I)
                    ):
                        raise CaseError("контракт не требует сравнивать сообщение исключения")
                    self.check_java_syntax(name, body, facts["group"])
                return body
            except (CaseError, SyntaxError) as exc:
                propagate_model_failure(exc)
                reason = str(exc) if isinstance(exc, CaseError) else f"синтаксическая ошибка Python на строке {exc.lineno}: {exc.msg}"
                if self.debug and raw is not None:
                    write_json(self.run_dir / f"rejected-check-{name}-{attempt}.json", {"reason": reason, "response": raw})
                if attempt == MAX_ATTEMPTS:
                    raise CaseError(f"проверка {name}: {reason}") from None
                next_raw = scenario is None and not review and self.uses_builtin_python and isinstance(exc, SyntaxError)
                if scenario is not None and getattr(exc, "code", None) == "model_length":
                    scenario = None
                    probe = {"finding": {"criterion": criterion}}
                    bound = binding is not None
                    self.event("python_expectation_fallback", name=name, reason=reason)
                elif (binding and not bound and scenario is None
                        and (isinstance(exc, PythonBindingError) or getattr(exc, "code", None) == "model_length")):
                    bound = True
                    self.event("python_binding_retry", name=name, reason=reason)
                elif bound and split and isinstance(exc, PythonBindingError):
                    # A second alias will not repair an attempted implementation
                    # in setup. Return to the designer while its retry remains.
                    raise CaseError(f"проверка {name}: {reason}") from exc
                elif bound and not alias and isinstance(exc, PythonBindingError):
                    alias = True
                    parts.clear()
                    self.event("python_alias_retry", name=name, reason=reason)
                elif (not review and not split and scenario is None
                      and (isinstance(exc, PythonBindingError) or getattr(exc, "code", None) == "model_length")):
                    split = True
                    self.event("check_generation_split", name=name, reason=reason)
                if bound:
                    next_raw = False
                next_feedback = {"feedback": reason, "rejected_code": raw}
                if previous_strategy == (next_raw, bound, alias, split, bool(parts), scenario) and feedback == next_feedback:
                    raise CaseError(f"проверка {name}: повторное отклонение без изменений: {reason}") from exc
                raw_python, feedback = next_raw, next_feedback
                self.event("check_generation_retry", name=name, reason=reason, attempt=attempt)

    def check_java_syntax(self, name: str, body: str, group: str) -> None:
        preflight = getattr(self, "java_test_preflight", None)
        if preflight is None:
            self.event("java_preflight_deferred", name=name, reason="локальный javac недоступен")
            return
        try:
            preflight.check(name, body)
        except CaseError as exc:
            if group != "fail_to_pass" or "cannot find symbol" not in str(exc):
                raise
            if all(target in self.source_paths for target in self.targets):
                raise CaseError(
                    f"{exc}\nЕсли контракт вводит новый API, проверь его через reflection "
                    "и явно оформи ожидаемое отсутствие нового метода на стартовом проекте как AssertionError."
                ) from None
            self.event("java_preflight_deferred", name=name, reason=str(exc))

    def repair_tests(self, fingerprint: str) -> dict:
        from .docker import repair_measurements

        previous = self.retry_from
        candidate = previous / "candidate"
        status = json.loads((previous / "status.json").read_text(encoding="utf-8"))
        if (
            not isinstance(status, dict) or status.get("status") != "verification_failed"
            or (candidate / "instruction.md").read_bytes() != (self.candidate / "instruction.md").read_bytes()
            or (previous / "repository.json").read_bytes() != (self.run_dir / "repository.json").read_bytes()
        ):
            raise CaseError("повтор требует отчёт о провале проверки того же исходного кейса")
        previous_manifest = json.loads((previous / "run-manifest.json").read_text(encoding="utf-8"))
        if package_snapshot(candidate) != previous_manifest.get("candidate"):
            raise CaseError("предыдущий кандидат изменился после измерения Docker")
        plan = json.loads((previous / "test-draft.json").read_text(encoding="utf-8"))
        if json_digest(plan) != previous_manifest.get("test_draft_sha256"):
            raise CaseError("изменён test-draft.json предыдущего прогона")
        check_schema(plan, TEST_SCHEMA)
        validate_checks(plan)
        names = {group: [check["id"] for check in plan[group]] for group in CHECK_GROUPS}
        if names != json.loads((candidate / "tests/plan.json").read_text(encoding="utf-8")):
            raise CaseError("группы проверок в черновике не совпадают с проверенным планом")
        digests = status.get("trial_sha256")
        if not isinstance(digests, dict) or set(digests) != {"base", "oracle"}:
            raise CaseError("нет контрольных сумм измерений Docker, нужна новая проверка")
        evidence = repair_measurements(
            previous / "evidence", names, digests=digests, image=previous_manifest.get("docker_image"),
        )
        coverage_bytes = (previous / "test-coverage.json").read_bytes()
        if sha256(coverage_bytes).hexdigest() != previous_manifest.get("coverage_sha256"):
            raise CaseError("изменён отчёт покрытия предыдущего прогона")
        coverage = json.loads(coverage_bytes)
        if (coverage["plan_sha256"] != json_digest(plan) or coverage["fingerprint"] != fingerprint
                or coverage["status"] not in {"unresolved", "no_gaps_reported"}):
            raise CaseError("аудит не соответствует измеренному набору проверок")
        passed = {name for name, result in evidence["base"].items() if result == "passed"}
        oracle_passed = all(result == "passed" for result in evidence["oracle"].values())
        if oracle_passed and passed == set(names["pass_to_pass"]):
            raise CaseError("исходы base и oracle не требуют ремонта тестов")
        revised = {"fail_to_pass": [], "pass_to_pass": [], "anti_cheat": plan["anti_cheat"]}
        self.pending_repairs = {}
        moves_left = len(names["fail_to_pass"]) - 2
        for group in CHECK_GROUPS:
            for check in plan[group]:
                name = check["id"]
                base = evidence["base"][name]
                oracle = evidence["oracle"][name]
                requirement = " ".join(check["requirements"])
                preservation = name == REVIEW_INTEGRITY or bool(re.search(
                    r"\b(?:unchanged|preserv\w*|compatib\w*|без изменений|сохрани\w*)\b", requirement, re.I,
                ))
                if oracle != "passed" and group == "pass_to_pass" and preservation:
                    raise CaseError(f"проверка {name}: эталон нарушил требование о сохранении: {requirement}")
                matching = oracle == "passed" and (base == "passed") == (group == "pass_to_pass")
                if matching:
                    revised[group].append(check)
                    continue
                if moves_left and oracle == "passed" and base == "passed" and group == "fail_to_pass":
                    # The complete test can be a regression only if the specific
                    # public criterion permits preserving an already valid behavior.
                    explicit_change = re.search(
                        r"\b(?:must change|must differ|was incorrect|previously failed|изменить|исправить)\b",
                        check["criterion"], re.I,
                    )
                    if not explicit_change:
                        self.event("check_group_corrected", name=name, group="pass_to_pass", requirement=requirement)
                        revised["pass_to_pass"].append(check)
                        moves_left -= 1
                        continue
                if name == REVIEW_INTEGRITY:
                    raise CaseError("проверка сохранности исходников не подлежит замене")
                self.pending_repairs[name] = {
                    "base_outcome": base, "oracle_outcome": oracle,
                    "previous_failed_check": {"script": check["code"], "oracle_outcome": oracle},
                }
                revised[group].append({**check, "code": ""})
        validate_checks(revised)
        if coverage["status"] == "unresolved":
            # Native trials may run for diagnosis before the coverage audit closes.
            # Regrouping or a repair cannot certify any earlier open gap.
            self.resumed_coverage = {**coverage, "plan_sha256": json_digest(revised)}
        elif oracle_passed and not self.pending_repairs:
            self.regrouping = json_digest(revised), fingerprint
        return revised

    def repair_check(self, facts: dict, group: str, check: dict) -> None:
        name = check["id"]
        self.event("retrying_check", name=name, group=group, requirement=" ".join(check["requirements"]))
        prompt = "create_review_check" if self.kind == "review" else "repair_test"
        if self.runtime_language == "javascript":
            prompt = "create_javascript_check"
        if self.native_test_plan is not None:
            prompt = "create_unverified_check"
        context = self.check_context(facts, group, check)
        check["code"] = self.write_check(name, prompt, {
            **context, "instruction": facts["instruction"], **self.pending_repairs[name],
            "require_source_finding": self.kind == "review" and name == REVIEW_SOURCE_LINK,
        })

    def create_dockerfile(self) -> None:
        if self.native_test_plan is None:
            self.copy_runtime("Dockerfile", "environment/Dockerfile")
            return
        from .docker import docker

        requested_image = self.provided_metadata.get("runtime_image")
        if requested_image is None:
            facts = {
                "native": self.native_test_plan, "source_language": self.language,
                "source_excerpts": self.previews,
                "project_manifests": project_manifests(self.candidate / "environment/repo", self.source_paths),
            }
            for attempt in range(1, MAX_ATTEMPTS + 1):
                answer = self.ask_prompt("plan_native_image", facts, NATIVE_IMAGE_SCHEMA, output=200)
                self.event("native_image_selected", image=answer["image"])
                try:
                    runtime = resolve_native_image(answer["image"], docker)
                except CaseError as exc:
                    if attempt == MAX_ATTEMPTS:
                        raise
                    facts["feedback"] = {"image": answer["image"], "reason": str(exc)}
                else:
                    break
        else:
            runtime = resolve_native_image(requested_image, docker)
        (self.candidate / "environment/Dockerfile").write_text(native_dockerfile(runtime["image"]), encoding="utf-8")
        write_json(self.candidate / "tests/native-runtime.json", {**self.native_test_plan, **runtime})
        self.update_run_manifest(native_image=runtime["image"])
        self.event("native_dockerfile_created", image=runtime["image"])

    def create_test_script(self) -> None:
        if self.native_test_plan is None:
            self.copy_runtime("test.sh", "tests/test.sh", executable=True)
        else:
            script = self.candidate / "tests/test.sh"
            script.write_bytes(runtime_asset("python", "test.sh").read_bytes())
            script.chmod(0o755)

    def prepare_solution(self) -> None:
        solution = self.candidate / "solution"
        solution.mkdir()
        name = self.roles.reference
        source_files = self.roles.reference_files
        script = self.roles.solution_script
        embedded = read_solution(self.source, script) if script else {}
        if name and source_files:
            raise CaseError("переданы два формата эталонного решения")
        if script:
            references = {target: source for target, (source, _) in embedded.items()}
        elif source_files:
            references = {
                transfer_path(filename.removeprefix(self.roles.reference_prefix)): filename
                for filename in source_files
            }
        elif name and len(self.targets) == 1:
            references = {self.targets[0]: name}
        else:
            raise CaseError("нужен предоставленный эталон или каталог reference/ для нескольких файлов")
        if not references.keys() <= set(self.targets):
            raise CaseError("эталон содержит файлы за пределами результата задачи")
        for path in self.targets:
            action = self.target_actions[str(path)]["action"]
            if path not in references and (action != "preserve" or path not in self.source_paths):
                raise CaseError(f"в эталоне отсутствует обязательный файл результата {path}")
        commands = ["#!/bin/sh", "set -eu"]
        provenance = {}
        for target, source in references.items():
            content = embedded[target][1] if script else self.source.read(source)
            source_digest = sha256(self.source.read(source) if script else content).hexdigest()
            if not script and not source_files and PurePosixPath(source).suffix.casefold() != target.suffix.casefold() and target.suffix.casefold() not in ("", ".md", ".txt"):
                labels = {target.suffix[1:].casefold()}
                if self.kind == "code":
                    labels.add(self.language.casefold())
                tags = b"|".join(re.escape(label.encode("utf-8")) for label in sorted(labels))
                blocks = re.findall(rb"(?ims)^```(?:" + tags + rb")[ \t]*\r?\n(.*?)^```[ \t]*\r?$", content)
                if len(blocks) == 1:
                    content = blocks[0]
                elif blocks:
                    raise CaseError("ожидался один блок эталонного кода или отдельный файл")
            empty_intent = any(
                named_path(line, str(target)) and re.search(r"\b(?:empty|пуст\w*)\s+(?:file|файл\w*)\b", line, re.I)
                for document in self.public_documents.values() for line in document.splitlines()
            )
            if not content.strip() and not empty_intent:
                raise CaseError(f"предоставленный эталон пуст для {target}")
            if self.target_actions[str(target)]["action"] == "preserve" and (
                sha256(content).hexdigest() != self.source_hashes.get(str(target))
            ):
                raise CaseError(f"эталон изменяет защищённый файл {target}")
            if target.suffix.casefold() == ".json":
                try:
                    json.loads(content)
                except (ValueError, UnicodeError) as exc:
                    raise CaseError(f"невалидный JSON эталона {target}: {exc}") from None
            if target.suffix.casefold() == ".py":
                try:
                    compile(content, str(target), "exec")
                except SyntaxError:
                    raise CaseError(f"у предоставленного эталона {target} ошибка синтаксиса") from None
            relative = PurePosixPath("files") / target if source_files or len(references) > 1 else PurePosixPath(f"reference{target.suffix}")
            saved = solution / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(content)
            if self.source.entries[source].executable and source != script:
                saved.chmod(0o755)
            mounted = PurePosixPath("/app") / target
            commands.append(f"mkdir -p {shlex.quote(str(mounted.parent))}")
            commands.append(f"cp {shlex.quote(str(PurePosixPath('/solution') / relative))} {shlex.quote(str(mounted))}")
            provenance[str(target)] = {"source": source, "source_sha256": source_digest, "sha256": sha256(content).hexdigest()}
        solve = solution / "solve.sh"
        solve.write_text("\n".join(commands) + "\n", encoding="utf-8")
        solve.chmod(0o755)
        write_json(self.run_dir / "solution.json", provenance)
        self.update_run_manifest(solution=code_snapshot(solution))

    def write_task_config(self) -> None:
        metadata_file = self.confirmed_metadata
        task = section(metadata_file, "task").copy() if "task" in metadata_file else {}
        metadata = self.provided_metadata.copy()
        source_name = self.source.root.name or self.source.root.resolve().name or "case"
        source_stem = Path(source_name).stem if self.source.archive is not None else source_name
        slug = re.sub(r"[^a-z0-9._-]+", "-", source_stem.casefold()).strip("._-")
        task.setdefault("name", f"bkas/{slug or json_digest(self.input_identity)[:12]}")
        task.setdefault("description", " ".join(self.spec["goal"].split()))
        if "authors" not in task or task["authors"] == []:
            task["authors"] = [{"name": DEFAULT_AUTHOR_NAME, "email": ""}]

        build_tool = "none"
        if self.native_test_plan is not None:
            build_tool = PurePosixPath(self.native_test_plan["command"][0]).name
        metadata.setdefault("source", source_name)
        metadata.setdefault("build_tool", build_tool)
        metadata.setdefault("team", "-")
        language = metadata.setdefault("language", self.language)
        if not isinstance(language, str) or canonical_language(language) != self.language:
            raise CaseError("metadata.language расходится с языком стартовой задачи")
        metadata["language"] = self.language

        missing = {
            field: schema for field, schema in {
                "bank_domain": STRING,
                "difficulty": {**STRING, "enum": list(DIFFICULTY_LEVELS)},
            }.items() if field not in metadata
        }
        if missing:
            schema = record(**missing)
            classification = self.ask_prompt("write_task_config", {
                "title": self.spec["title"],
                "goal": self.spec["goal"],
                "contract": self.instruction[:self.model.num_ctx // 6],
                "language": self.language,
                "task_kind": self.kind,
                "targets": self.spec["targets"],
                "build_tool": metadata["build_tool"],
            }, schema, output=180)
            check_schema(classification, schema)
            for field, value in classification.items():
                if not value.strip():
                    raise StageRetryError(f"пустое значение metadata.{field}", "write_task_config")
                metadata[field] = value.strip()
        for group, names in self.test_names.items():
            metadata[group] = [f"tests/checks/{name}.py" for name in names]
        metadata.pop("anti_cheat", None)
        if self.anti_cheat:
            metadata["anti_cheat"] = self.anti_cheat
        write_config(self.candidate / "task.toml", task, metadata)
        config = validate_package(self.candidate)
        check_plan(self.candidate, config["metadata"])
        self.update_run_manifest(candidate=package_snapshot(self.candidate))

    def copy_runtime(self, asset: str, name: str, *, executable: bool = False) -> None:
        path = self.candidate / name
        path.write_bytes(runtime_asset(self.runtime_language, asset).read_bytes())
        if executable:
            path.chmod(0o755)
