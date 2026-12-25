"""Public contract and preflight helpers for test generation."""

import ast
from collections import Counter
import os
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .checks import java_check
from .inputs import CaseError


def requirement_spans(lines: list[str], split_lists: bool):
    """Split only a standalone list. Keep continuations and original line offsets."""
    starts = [0]
    if split_lists and not any(re.match(r"^\s*(?:~{3,}|\x60{3,})", line) for line in lines):
        first = re.match(r"^( {0,3})([-*+]|\d+[.)])\s+\S", lines[0])
        if first:
            bullet = r"\d+[.)]" if first[2][0].isdigit() else re.escape(first[2])
            marker = re.compile(r"^" + first[1] + bullet + r"\s+\S")
            starts.extend(i for i, line in enumerate(lines) if i and marker.match(line))
    for start, end in zip(starts, [*starts[1:], len(lines)]):
        yield start, end, "\n".join(lines[start:end])


def public_requirements(documents: dict[str, str], required: list[str], *, split_lists: bool = False) -> dict[str, dict]:
    """Record addressable public fragments, including prose immediately below headings."""
    registry = {}
    required_quotes = {" ".join(quote.split()) for quote in required}
    for path, document in documents.items():
        pending = []
        first_line = 0
        fenced = ""
        for number, line in enumerate([*document.splitlines(), ""], 1):
            stripped = line.strip()
            marker = re.match(r"`{3,}|~{3,}", stripped)
            if marker:
                if not fenced:
                    fenced = marker[0][0]
                elif marker[0][0] == fenced:
                    fenced = ""
            heading = not fenced and re.match(r"^#{1,6}\s+", stripped)
            if (not stripped and not fenced) or heading:
                if pending:
                    paragraph = " ".join(" ".join(pending).split())
                    standalone = split_lists and any(paragraph in rule for rule in required_quotes)
                    for start, end, quote in requirement_spans(pending, standalone):
                        compact = " ".join(quote.split())
                        identifier = "req_" + sha256(compact.encode("utf-8")).hexdigest()[:16]
                        registry.setdefault(identifier, {
                            "path": path, "line_start": first_line + start, "line_end": first_line + end - 1,
                            "quote": quote,
                            "required": any(compact in rule or rule in compact for rule in required_quotes),
                        })
                    pending.clear()
                if not heading:
                    continue
                # A heading itself may be normative (e.g. "Required fields (include unit)").
                if not re.search(r"\b(?:must|required|include|долж\w*|обяз\w*|укаж\w*)\b", stripped, re.I):
                    continue
            if not pending:
                first_line = number
            pending.append(line)
    return registry


def consumed_targets(check: dict, targets: list[PurePosixPath]) -> list[PurePosixPath]:
    """Require only artifacts used by this check, with a single-output fallback."""
    if len(targets) == 1:
        return targets
    code, criterion = check["code"], check["criterion"]
    filenames = Counter(path.name for path in targets)
    stems = Counter(path.stem for path in targets)
    matched = []
    for path in targets:
        names = {path.as_posix()}
        if filenames[path.name] == 1:
            names.add(path.name)
        package = ".".join(path.with_suffix("").parts)
        found = any(re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w/-])", code + "\n" + criterion) for name in names)
        if len(path.parts) > 1:
            found |= bool(re.search(rf"(?<![\w.]){re.escape(package)}(?![\w])", code))
        if stems[path.stem] == 1:
            found |= bool(re.search(
                rf"(?:\b(?:import|from)\s+{re.escape(path.stem)}\b|\b{re.escape(path.stem)}\s*\.)", code,
            ))
        if found:
            matched.append(path)
    return matched


def criterion_expectation(criterion: str) -> str | None:
    """Preserve the planner's explicit arithmetic or literal rather than asking to recalculate it."""
    match = re.search(r"\)\s*(?:==|equals|равно)\s*(.+?)[.]?\s*\Z", criterion, re.I)
    if not match:
        return None
    expression = match[1]
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    if not any(isinstance(node, ast.Name) for node in ast.walk(tree)):
        return ast.unparse(tree)
    return None


def native_observation(code: str, language: str) -> dict | None:
    """Recognize common single-assertion Go forms from the executed source."""
    if language != "go":
        return None
    call = r"(?P<call>[\w.]+\(\s*(?:[-+]?\d+(?:\.\d+)?|true|false|\"[^\"\\]*\")?\s*\))"
    value = r'(?P<expected>[-+]?\d+(?:\.\d+)?|true|false|"[^"\\]*")'
    comparisons = (
        rf"\bif\s+{call}\s*!=\s*{value}\s*{{",
        rf"\bif\s+(?P<local>\w+)\s*:=\s*{call}\s*;\s*(?P=local)\s*!=\s*{value}\s*{{",
        rf"\b(?P<local>\w+)\s*:=\s*{call}\s*\n\s*if\s+(?P=local)\s*!=\s*{value}\s*{{",
    )
    for comparison in comparisons:
        match = re.search(
            comparison + r'\s*\w+\.(?:Fatal|Error|Fatalf|Errorf)\(\s*"BKAS_CHECK_FAILED"[^\n]*\)\s*(?:return\s*)?}\s*\w+\.Log\("BKAS_CHECK_PASSED"\)\s*}\s*\Z',
            code,
        )
        if not match:
            continue
        prefix = code[:match.start()].rstrip()
        # Extra setup may change the observed input or result. Keep it in the signature.
        return {"setup": prefix, "call": match["call"], "expected": match["expected"], "operation": "equals"}
    return None


class JavaPreflight:
    """Compile the exact generated wrapper and starter API with annotation processing disabled."""

    def __init__(self, repository: Path, compiler: str):
        self.repository = repository
        self.compiler = compiler
        self.workspace = None

    def _compile(self, arguments: list[str], workdir: Path, stage: str) -> None:
        command = [
            self.compiler, "-J-XX:ActiveProcessorCount=1", "-J-XX:+UseSerialGC", "-proc:none",
            "--release", "17", "-encoding", "UTF-8", *arguments,
        ]
        try:
            process = subprocess.run(
                command, cwd=workdir, env={"PATH": os.defpath, "LANG": "C.UTF-8"},
                capture_output=True, encoding="utf-8", errors="replace", timeout=15, check=False,
            )
        except subprocess.TimeoutExpired:
            raise CaseError(f"таймаут javac при компиляции {stage}") from None
        except OSError as exc:
            raise CaseError(f"не удалось запустить javac для {stage}: {exc.strerror}") from None
        if process.returncode:
            diagnostic = (process.stderr or process.stdout).strip()
            raise CaseError(f"javac отклонил {stage}: {diagnostic[:2200]}")

    def _starter_api(self) -> Path:
        if self.workspace is None:
            self.workspace = TemporaryDirectory(prefix="bkas-javac-")
        workspace = Path(self.workspace.name)
        api = workspace / "api"
        if not api.is_dir():
            api.mkdir()
            sources = sorted(self.repository.rglob("*.java"))
            try:
                if sources:
                    self._compile(
                        ["-d", str(api), "-sourcepath", str(workspace), *map(str, sources)], workspace, "стартовый проект",
                    )
            except CaseError:
                shutil.rmtree(api)
                raise
        return api

    def close(self) -> None:
        if self.workspace is not None:
            self.workspace.cleanup()
            self.workspace = None

    def check(self, identifier: str, body: str) -> None:
        api = self._starter_api()
        with TemporaryDirectory(prefix="check-", dir=api.parent) as directory:
            workspace = Path(directory)
            filename = workspace / f"BkasCheck_{identifier}.java"
            filename.write_text(java_check(identifier, body)[0], encoding="utf-8")
            self._compile(
                ["-cp", str(api), "-d", str(workspace), "-sourcepath", str(workspace), str(filename)],
                workspace, f"проверку {identifier}",
            )


def java_preflight(repository: Path) -> JavaPreflight | None:
    compiler = shutil.which("javac")
    return JavaPreflight(repository, compiler) if compiler else None
