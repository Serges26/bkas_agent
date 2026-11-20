"""Read a case directory or a selected subtree of a ZIP without extracting it."""

from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
import re
import stat
from zipfile import ZipFile


class CaseError(ValueError):
    """A run cannot proceed with the current input or stage result."""


def relative_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (
        path.is_absolute() or not path.parts or ".." in path.parts
        or str(path) != name or re.search(r'[\\:\x00-\x1f\x7f]', name)
    ):
        raise CaseError("некорректный относительный путь")
    return path


def transfer_path(name: str) -> PurePosixPath:
    path = relative_path(name)
    if any(
        part in {".git", "__MACOSX", ".DS_Store", ".env", "node_modules",
                 "__pycache__", ".venv", ".pytest_cache", "build", "dist"}
        or part.endswith((".pyc", ".bak", ".xlsx", ".tar"))
        for part in path.parts
    ):
        raise CaseError("служебный файл или данные окружения в стартовом коде")
    return path


@dataclass(frozen=True)
class Entry:
    name: str
    size: int


@dataclass(frozen=True)
class Roles:
    task: str
    context: str | None
    repository: tuple[str, ...]
    rules: tuple[str, ...]
    reference: str | None


class Input:
    def __init__(self, root: Path, entries: dict[str, Entry], archive: ZipFile | None = None):
        self.root = root
        self.entries = entries
        self.archive = archive

    @classmethod
    @contextmanager
    def open(cls, path: Path, source: str | None = None):
        if path.is_dir():
            root = path if source is None else path.joinpath(*relative_path(source).parts)
            if not root.is_dir() or not root.resolve().is_relative_to(path.resolve()):
                raise CaseError("исходный подкаталог отсутствует")
            entries = {}
            for item in sorted(root.rglob("*")):
                name = item.relative_to(root).as_posix()
                if any(part in {".git", "__MACOSX", ".DS_Store"} for part in item.relative_to(root).parts):
                    continue
                if item.is_symlink() or not (item.is_file() or item.is_dir()):
                    raise CaseError("допускаются только обычные файлы и каталоги исходников")
                relative_path(name)
                if item.is_file():
                    entries[name] = Entry(name, item.stat().st_size)
            yield cls(root, entries)
            return
        if not path.is_file() or not path.name.lower().endswith(".zip"):
            raise CaseError("укажите папку исходников или ZIP")
        prefix = relative_path(source).parts if source else ()
        with ZipFile(path) as archive:
            entries = {}
            for info in archive.infolist():
                key = info.filename.removesuffix("/")
                member = relative_path(key)
                if any(part in {"__MACOSX", ".DS_Store"} for part in member.parts):
                    continue
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise CaseError("символическая ссылка в ZIP")
                if info.is_dir() or member.parts[:len(prefix)] != prefix:
                    continue
                name = PurePosixPath(*member.parts[len(prefix):]).as_posix()
                if name == ".":
                    continue
                if name.casefold() in entries:
                    raise CaseError("повторяющийся путь в ZIP")
                entries[name.casefold()] = Entry(name, info.file_size)
            members = {entry.name: entry for entry in entries.values()}
            if not members:
                raise CaseError("в выбранной области ZIP нет исходных файлов")
            instance = cls(path, members, archive)
            instance.prefix = "/".join(prefix) + "/" if prefix else ""
            yield instance

    def read(self, name: str, *, limit: int = 32_000_000) -> bytes:
        if name not in self.entries:
            raise CaseError("файл исходного кейса отсутствует")
        if self.entries[name].size > limit:
            raise CaseError("файл исходного кейса превышает допустимый размер")
        path = relative_path(name)
        if self.archive is not None:
            stream = self.archive.open(self.prefix + name)
        else:
            disk_path = self.root.joinpath(*path.parts)
            if not disk_path.resolve().is_relative_to(self.root.resolve()) or disk_path.is_symlink():
                raise CaseError("путь исходного файла выходит за пределы кейса")
            stream = disk_path.open("rb")
        with stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise CaseError("файл исходного кейса превышает допустимый размер")
        return data

    def text(self, name: str, *, limit: int = 65_536) -> str:
        return self.read(name, limit=limit).decode("utf-8-sig")

    def identify(self) -> Roles:
        if any("/case_" in name and "-main/" in name for name in self.entries):
            raise CaseError("ZIP включает готовую корзину, укажите исходный подкаталог через --source")
        files = sorted(self.entries)
        task = unique_file(files, ("*_in_task", "task.md", "task.txt", "instruction.md"), "постановка")
        if task is None:
            raise CaseError("отсутствует постановка задачи")
        context = unique_file(files, ("*_in_context", "context.txt", "context.diff"), "контекст")
        reference = unique_file(
            files, ("*_out_answer", "answer.md", "answer.txt", "reference.py", "reference.java"),
            "эталон", optional=True,
        )
        repo = tuple(name for name in files if name.startswith("repo/"))
        rules = tuple(name for name in files if PurePosixPath(name).name in ("requirements.md", "rules.md"))
        return Roles(task, context, repo, rules, reference)


def unique_file(files: list[str], patterns: tuple[str, ...], role: str, *, optional: bool = False) -> str | None:
    matches = [
        name for name in files
        if "/" not in name and any(fnmatch(name, pattern) for pattern in patterns)
    ]
    if len(matches) > 1:
        if optional:
            return None
        raise CaseError(f"несколько файлов роли «{role}»")
    return matches[0] if matches else None


def context_paths(context: str) -> tuple[PurePosixPath, PurePosixPath]:
    lines = context.splitlines()
    if len(lines) < 3 or lines[0] != "oldPath: <old_file_not_found>" or not lines[1].startswith("newPath: "):
        raise CaseError("контекст не содержит однозначный полный дифф нового файла")
    original = transfer_path(lines[1].removeprefix("newPath: "))
    parts = original.parts
    target = PurePosixPath(*parts[1:]) if len(parts) > 1 else original
    return original, target


def new_file_from_context(context: str) -> tuple[PurePosixPath, bytes]:
    _, target = context_paths(context)
    lines = context.splitlines()
    content = []
    for number, line in enumerate(lines[2:], 1):
        match = re.fullmatch(r"(\d+) \+(?: (.*))?", line)
        if match is None or int(match[1]) != number:
            raise CaseError("нарушена нумерация или формат строк исходного диффа")
        content.append(match[2] or "")
    return target, ("\n".join(content) + "\n").encode("utf-8")
