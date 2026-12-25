"""Ground file contracts and model context in public input documents."""

import ast
from collections.abc import Iterable
from pathlib import PurePosixPath
import re

from .inputs import CaseError, relative_path


REPORT_SUFFIX = {"markdown": ".md", "json": ".json", "text": ".txt"}
REPORT_PATH = re.compile(r"(?<![\w/])(?P<path>(?:/app/)?[\w.-]+(?:/[\w.-]+)*\.(?:json|md|txt))(?![\w./-])", re.I)
DELIVERY = re.compile(
    r"\b(?:save|write|output|store|put|produce|return|fill|update|edit|сохран\w*|запиш\w*|запис\w*|"
    r"вывед\w*|верни\w*|заполн\w*|обнов\w*)\b", re.I,
)
RESULT = re.compile(r"\b(?:report|result|output|answer|format|отч[её]т\w*|результат\w*|ответ\w*|формат\w*)\b", re.I)
FORMATS = {
    "json": r"(?<![\w.])json(?:[ -](?:файл\w*|file)|\b)",
    "markdown": r"\bmarkdown\b",
    "text": r"\b(?:plain text|ordinary text|обычн\w* текст\w*)\b",
}
FILE_ACTIONS = {
    "modify": r"\b(?:modify|update|edit|fill|patch|change|replace|измени\w*|обнов\w*|исправ\w*|отредакт\w*|заполн\w*|доработ\w*)\b",
    "create": r"\b(?:create|add|new file|созда\w*|добав\w*|нов\w* файл\w*)\b",
    "preserve": r"\b(?:do not (?:modify|change|edit)|leave unchanged|keep unchanged|не (?:измени\w*|изменя\w*|редактиру\w*))\b",
    "unsupported": r"\b(?:delete|remove|rename|move|удали\w*|удалить|переимен\w*|перемест\w*)\s+(?:the |file |файл\w* )?`?(?:/app/)?{path}",
}


SOURCE_LANGUAGE_SUFFIXES = {
    suffix: language
    for language, suffixes in {
        "python": (".py", ".pyw"),
        "java": (".java",),
        "javascript": (".js", ".jsx", ".mjs", ".cjs"),
        "typescript": (".ts", ".tsx", ".mts", ".cts"),
        "c": (".c",),
        "c++": (".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"),
        "c#": (".cs",),
        "go": (".go",),
        "rust": (".rs",),
        "kotlin": (".kt", ".kts"),
        "scala": (".scala",),
        "groovy": (".groovy",),
        "ruby": (".rb",),
        "php": (".php",),
        "swift": (".swift",),
        "sql": (".sql",),
        "bash": (".bash",),
        "lua": (".lua",),
        "dart": (".dart",),
        "r": (".r",),
        "elixir": (".ex", ".exs"),
        "haskell": (".hs",),
    }.items()
    for suffix in suffixes
}
REPORT_LANGUAGE_LABELS = {"json", "jsonl", "markdown", "md", "text", "txt", "plain text", "unspecified", "unknown"}


def source_language_signals(paths: Iterable[str], role: str, *, artifact: str | None = None) -> list[dict]:
    signals = []
    for path in sorted(set(paths)):
        language = SOURCE_LANGUAGE_SUFFIXES.get(PurePosixPath(path).suffix.casefold())
        if language is not None:
            signals.append({"path": path, "language": language, "role": role, "artifact": artifact})
    return signals


def public_patch_paths(document: str) -> list[str]:
    """Read paths from supported diff headers, without interpreting the changed code."""
    document = document.lstrip("\ufeff\r\n")
    if not document.startswith(("oldPath: ", "diff --git ", "--- ")):
        return []
    lines = document.splitlines()
    if len(lines) >= 2 and lines[0].startswith("oldPath: ") and lines[1].startswith("newPath: "):
        old = lines[0].removeprefix("oldPath: ").strip()
        new = lines[1].removeprefix("newPath: ").strip()
        return [path for path in (old, new) if path and not path.startswith("<")]
    if not lines[0].startswith(("diff --git ", "--- ")):
        return []
    paths = []
    for before, after in zip(lines, lines[1:]):
        if not before.startswith("--- ") or not after.startswith("+++ "):
            continue
        path = after[4:].split("\t", 1)[0].strip().strip('"')
        if path == "/dev/null":
            path = before[4:].split("\t", 1)[0].strip().strip('"').removeprefix("a/")
        else:
            path = path.removeprefix("b/")
        paths.append(path)
    return paths


def resolve_source_language(
    kind: str, proposed: str, confirmed: str, primary: list[dict], inventory: list[dict],
) -> dict:
    languages = {item["language"] for item in primary}
    inferred = next(iter(languages)) if len(languages) == 1 else ""
    if kind == "review" and confirmed in REPORT_LANGUAGE_LABELS:
        raise CaseError(f"metadata.language={confirmed} описывает формат отчёта. Укажите язык исходников")
    if confirmed and inferred and inferred != confirmed:
        paths = ", ".join(item["path"] for item in primary[:4])
        raise CaseError(f"metadata.language={confirmed} расходится с языком файлов {inferred}: {paths}")
    if confirmed:
        language, basis = confirmed, "metadata"
    elif inferred:
        language, basis = inferred, "artifact"
    elif proposed and not (kind == "review" and proposed in REPORT_LANGUAGE_LABELS):
        language, basis = proposed, "model"
    else:
        languages = {item["language"] for item in inventory}
        if len(languages) != 1:
            raise CaseError("по артефактам не установлен язык исходников. Укажите metadata.language")
        language, basis = next(iter(languages)), "inventory"
    return {"language": language, "basis": basis, "suggested": proposed, "confirmed": confirmed,
            "primary": primary, "inventory": inventory}


def named_path(text: str, path: str) -> bool:
    return re.search(rf"(?<![\w./-])(?:/app/)?{re.escape(path)}(?![\w./-])", text) is not None


def fragments(text: str):
    """Split headings, lists and paragraphs, retaining line ranges and fenced blocks."""
    start = 1
    current = []
    fence = ""
    for line_number, line in enumerate(text.splitlines(), 1):
        marker = re.match(r" {0,3}(`{3,}|~{3,})(.*)", line)
        if not fence and (
            not line.strip() or marker or re.match(r" {0,3}(?:#{1,6}\s|[-*+]\s|\d+[.)]\s)", line)
        ):
            if current:
                yield start, line_number - 1, "\n".join(current)
                current = []
        if line.strip() or fence:
            if not current:
                start = line_number
            current.append(line)
        if marker:
            if fence and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
                yield start, line_number, "\n".join(current)
                current = []
            elif not fence:
                fence = marker[1]
        elif not fence and re.match(r" {0,3}#{1,6}\s", line):
            yield start, line_number, "\n".join(current)
            current = []
    if current:
        yield start, start + len(current) - 1, "\n".join(current)


def report_evidence(documents: dict[str, str]) -> list[dict]:
    evidence = []
    for name, document in documents.items():
        if document.lstrip().startswith(("diff --git ", "oldPath: ")):
            continue
        for start, end, quote in fragments(document):
            paragraph = " ".join(quote.split())
            if paragraph.startswith(("```", "~~~")):
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
                directive = DELIVERY.search(sentence)
                if directive is None:
                    continue
                # Only the output command contributes candidates. Named input schema and
                # independent descriptions of disallowed output are ordinary context.
                deliverable = re.split(r"\b(?:according to|based on|following|using (?:the )?schema|"
                                       r"строго по|по схеме|согласно|на основе)\b",
                                       sentence[directive.start():], maxsplit=1, flags=re.I)[0]
                paths = [match["path"].removeprefix("/app/") for match in REPORT_PATH.finditer(deliverable)]
                formats = [
                    key for key, pattern in FORMATS.items() if re.search(pattern, deliverable, re.I)
                    and (paths or RESULT.search(deliverable))
                ]
                if paths or formats:
                    evidence.append({"source": name, "lines": [start, end], "quote": quote,
                                     "paths": sorted(set(paths)), "formats": formats})
    return evidence


def reconcile_report(documents: dict[str, str], proposed_path: str, proposed_format: str, evidence: list[dict]):
    paths = {path for proof in evidence for path in proof["paths"]}
    formats = {kind for proof in evidence for kind in proof["formats"]}
    proposed_path = proposed_path.removeprefix("/app/")
    if not paths and proposed_path and any(named_path(text, proposed_path) for text in documents.values()):
        paths.add(proposed_path)
    if len(paths) > 1 or len(formats) > 1:
        raise CaseError("публичные материалы задают несовместимые пути или форматы отчёта")
    path = next(iter(paths), "")
    suffix = PurePosixPath(path).suffix.casefold()
    inferred = next((kind for kind, extension in REPORT_SUFFIX.items() if extension == suffix), "")
    if inferred and formats and inferred not in formats:
        raise CaseError(f"расширение файла {path} противоречит явному формату отчёта")
    report_format = next(iter(formats), inferred or proposed_format)
    if report_format not in REPORT_SUFFIX:
        report_format = "text"
    return path or ("review" + REPORT_SUFFIX[report_format]), report_format


def target_action(documents: dict[str, str], path: str) -> dict:
    found = {}
    for source, document in documents.items():
        for start, end, quote in fragments(document):
            if quote.lstrip().startswith(("```", "~~~")) or not named_path(quote, path):
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", quote):
                if not named_path(sentence, path):
                    continue
                prose = re.sub(r"`[^`]+`|(?<!\w)[\w./-]+[.][\w-]+(?![\w./-])", " ", sentence)
                for action, pattern in FILE_ACTIONS.items():
                    candidate = sentence if action == "unsupported" else prose
                    if re.search(pattern.format(path=re.escape(path)), candidate, re.I):
                        proof = {"action": action, "source": source, "lines": [start, end], "quote": quote}
                        found.setdefault(action, proof)
                        if action == "preserve":
                            break
    if "preserve" in found and "modify" in found and found["preserve"]["quote"] == found["modify"]["quote"]:
        found.pop("modify")
    if "unsupported" in found:
        return found["unsupported"]
    if len(found) == 1:
        return next(iter(found.values()))
    return {"action": "unspecified", "candidates": list(found.values())}


def public_excerpt(path: str, contents: bytes, limit: int, focus: str = "") -> tuple[str, list[list[int]]]:
    """Select complete source lines or Python definitions, with original coordinates."""
    if limit <= 0 or b"\0" in contents:
        return "", []
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeError:
        return "", []
    lines = text.splitlines(keepends=True)
    if len(contents) <= limit:
        return text, [[1, len(lines)]] if lines else []
    words = {word for word in re.findall(r"\b\w{3,}\b", focus.casefold()) if len(word) > 3}
    if PurePosixPath(path).suffix == ".py":
        try:
            parsed = ast.parse(text)
        except SyntaxError:
            return "", []
        spans = [
            (min([node.lineno, *(item.lineno for item in getattr(node, "decorator_list", ()))]), node.end_lineno)
            for node in parsed.body if hasattr(node, "lineno")
        ]
    else:
        spans = [(start, min(len(lines), start + 7)) for start in range(1, len(lines) + 1, 8)]
    scored = sorted(spans, key=lambda span: (
        -len(set(re.findall(r"\b\w{3,}\b", "".join(lines[span[0]-1:span[1]]).casefold())) & words),
        span[0] not in {1, spans[-1][0]}, span[0],
    ))
    selected = []
    for first, last in scored:
        count = len("".join(lines[first-1:last]).encode("utf-8"))
        if count <= limit:
            selected.append([first, last])
            limit -= count
    selected.sort()
    return "".join(line for first, last in selected for line in lines[first-1:last]), selected


def numbered_excerpt(excerpt: str, spans: list[list[int]]) -> str:
    numbers = (number for first, last in spans for number in range(first, last + 1))
    return "\n".join(f"{number}: {line}" for number, line in zip(numbers, excerpt.splitlines(), strict=True))
