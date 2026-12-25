"""Read a case directory or a selected subtree of a ZIP without extracting it."""

from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from posixpath import commonpath
import re
import stat
import tomllib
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
    executable: bool = False


@dataclass(frozen=True)
class Roles:
    task: str
    context: str | None
    repository: tuple[str, ...]
    rules: tuple[str, ...]
    reference: str | None
    reference_files: tuple[str, ...] = ()
    repository_prefix: str = "repo/"
    reference_prefix: str = "reference/"
    metadata: str | None = None
    solution_script: str | None = None
    context_root: str | None = None


class Input:
    def __init__(
        self, root: Path, entries: dict[str, Entry], archive: ZipFile | None = None, *, directories=(),
    ):
        self.root = root
        self.entries = entries
        self.archive = archive
        self.directories = tuple(directories)

    @classmethod
    @contextmanager
    def open(cls, path: Path, source: str | None = None):
        if path.is_dir():
            root = path if source is None else path.joinpath(*relative_path(source).parts)
            if not root.is_dir() or not root.resolve().is_relative_to(path.resolve()):
                raise CaseError("исходный подкаталог отсутствует")
            entries = {}
            directories = []
            for item in sorted(root.rglob("*")):
                name = item.relative_to(root).as_posix()
                if any(part in {".git", "__MACOSX", ".DS_Store"} for part in item.relative_to(root).parts):
                    continue
                if item.is_symlink() or not (item.is_file() or item.is_dir()):
                    raise CaseError("допускаются только обычные файлы и каталоги исходников")
                relative_path(name)
                if item.is_file():
                    info = item.stat()
                    entries[name] = Entry(name, info.st_size, bool(info.st_mode & stat.S_IXUSR))
                else:
                    directories.append(name)
            yield cls(root, entries, directories=directories)
            return
        if not path.is_file() or not path.name.lower().endswith(".zip"):
            raise CaseError("укажите папку исходников или ZIP")
        prefix = relative_path(source).parts if source else ()
        with ZipFile(path) as archive:
            entries = {}
            directories = set()
            for info in archive.infolist():
                key = info.filename.removesuffix("/")
                member = relative_path(key)
                if any(part in {"__MACOSX", ".DS_Store"} for part in member.parts):
                    continue
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise CaseError("символическая ссылка в ZIP")
                if member.parts[:len(prefix)] != prefix:
                    continue
                name = PurePosixPath(*member.parts[len(prefix):]).as_posix()
                if name == ".":
                    continue
                if info.is_dir():
                    directories.add(name)
                    continue
                if name.casefold() in entries:
                    raise CaseError("повторяющийся путь в ZIP")
                executable = info.create_system == 3 and bool((info.external_attr >> 16) & stat.S_IXUSR)
                entries[name.casefold()] = Entry(name, info.file_size, executable)
            members = {entry.name: entry for entry in entries.values()}
            if not members:
                raise CaseError("в выбранной области ZIP нет исходных файлов")
            instance = cls(path, members, archive, directories=sorted(directories))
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
        if "case-input.toml" in self.entries:
            return self.manifest_roles()
        prefix = ""
        if self.archive is not None:
            root = PurePosixPath(commonpath([str(PurePosixPath(name).parent) for name in self.entries]))
            if root.parts:
                prefix = f"{root}/"
        if all(prefix + name in self.entries for name in (
            "instruction.md", "task.toml", "environment/Dockerfile", "tests/test.sh",
        )):
            repo_prefix = prefix + "environment/repo/"
            script = prefix + "solution/solve.sh"
            return Roles(
                task=prefix + "instruction.md", context=None,
                repository=tuple(sorted(name for name in self.entries if name.startswith(repo_prefix))),
                rules=tuple(prefix + name for name in ("requirements.md", "rules.md") if prefix + name in self.entries),
                reference=None, repository_prefix=repo_prefix, metadata=prefix + "task.toml",
                solution_script=script if script in self.entries else None,
            )
        for name in self.entries:
            if name == "environment/Dockerfile" or name.endswith("/environment/Dockerfile"):
                candidate = name.removesuffix("environment/Dockerfile")
                if candidate + "task.toml" in self.entries and candidate + "tests/test.sh" in self.entries:
                    raise CaseError("вход включает готовую корзину, укажите исходный подкаталог через --source")
        root_prefix = prefix
        scopes = (prefix + "01_in/", prefix) if self.archive is not None else (prefix,)
        for prefix in scopes:
            if prefix + "case-input.toml" in self.entries:
                return self.manifest_roles(prefix, root_prefix=root_prefix)
            files = sorted(name for name in self.entries if name.startswith(prefix))
            direct = [name for name in files if "/" not in name.removeprefix(prefix)]
            task = unique_file(
                direct, ("*_in_task", "*_in_task.txt", "task.md", "task.txt", "instruction.md"), "постановка",
            )
            if task is not None:
                break
        else:
            raise CaseError("отсутствует постановка задачи")
        context = unique_file(
            direct, ("*_in_context", "*_in_context.txt", "context.txt", "context.diff"), "контекст",
        )
        reference = unique_file(
            direct, ("*_out_answer", "*_out_answer.txt", "answer.md", "answer.txt", "answer.json", "reference.*"),
            "эталон",
        )
        repo_prefix = prefix + "repo/"
        ref_prefix = prefix + "reference/"
        repo = tuple(name for name in files if name.startswith(repo_prefix))
        rules = tuple(name for name in direct if PurePosixPath(name).name in ("requirements.md", "rules.md"))
        reference_files = tuple(name for name in files if name.startswith(ref_prefix))
        if reference and reference_files:
            raise CaseError(f"неоднозначный эталон: {reference}, {ref_prefix}. Укажите роль в case-input.toml")
        metadata = next(
            (name for name in (prefix + "metadata.toml", root_prefix + "metadata.toml") if name in self.entries),
            None,
        )
        return Roles(task, context, repo, rules, reference, reference_files, repo_prefix, ref_prefix, metadata)


    def manifest_roles(self, prefix: str = "", *, root_prefix: str = "") -> Roles:
        manifest = prefix + "case-input.toml"
        try:
            raw = tomllib.loads(self.text(manifest))
        except tomllib.TOMLDecodeError as exc:
            raise CaseError("невалидный case-input.toml") from exc
        allowed = {"task", "context", "context_root", "repository", "rules", "reference", "reference_directory", "metadata"}
        if raw.keys() - allowed or "task" not in raw:
            raise CaseError("case-input.toml должен содержать task и известные роли")

        def file(value):
            if not isinstance(value, str) or prefix + str(relative_path(value)) not in self.entries:
                raise CaseError("в case-input.toml указан отсутствующий или недопустимый файл")
            return prefix + value

        def tree(role, default):
            if role not in raw:
                return prefix + default, ()
            path = raw[role]
            if not isinstance(path, str):
                raise CaseError("путь каталога в case-input.toml должен быть строкой")
            tree_prefix = prefix + str(relative_path(path)) + "/"
            entries = tuple(sorted(name for name in self.entries if name.startswith(tree_prefix)))
            if not entries:
                raise CaseError("каталог из case-input.toml пуст или отсутствует")
            return tree_prefix, entries

        task = file(raw["task"])
        context = file(raw["context"]) if "context" in raw else None
        context_root = raw.get("context_root")
        if context_root is not None and (not context or not isinstance(context_root, str)):
            raise CaseError("context_root должен быть относительным каталогом внутри переданного диффа")
        if context_root is not None:
            relative_path(context_root)
        reference = file(raw["reference"]) if "reference" in raw else None
        repo_prefix, repository = tree("repository", "repo/")
        ref_prefix, references = tree("reference_directory", "reference/")
        if reference and references:
            raise CaseError("укажите файл или каталог эталона")
        rules = raw.get("rules", [])
        if not isinstance(rules, list):
            raise CaseError("rules в case-input.toml должен быть списком файлов")
        rules = tuple(file(name) for name in rules)
        assigned = [task, *rules, *repository, *references]
        assigned.extend(name for name in (context, reference) if name is not None)
        metadata = file(raw["metadata"]) if "metadata" in raw else None
        if metadata is None:
            metadata = next(
                (name for name in (prefix + "metadata.toml", root_prefix + "metadata.toml")
                 if name in self.entries and name not in assigned),
                None,
            )
        if metadata is not None:
            assigned.append(metadata)
        if len(assigned) != len(set(assigned)) or manifest in assigned:
            raise CaseError("один артефакт назначен на несколько ролей")
        return Roles(
            task, context, repository, rules, reference, references, repo_prefix, ref_prefix, metadata,
            context_root=context_root,
        )


def unique_file(files: list[str], patterns: tuple[str, ...], role: str) -> str | None:
    matches = [
        name for name in files
        if any(fnmatch(PurePosixPath(name).name, pattern) for pattern in patterns)
    ]
    if len(matches) > 1:
        raise CaseError(f"несколько файлов роли «{role}»: {', '.join(matches)}. Укажите роль в case-input.toml")
    return matches[0] if matches else None


def numbered_context_lines(context: str) -> list[str]:
    # Only LF and CRLF are record separators in a numbered diff.
    return context.replace("\r\n", "\n").removesuffix("\n").split("\n")


def context_paths(context: str, *, root: str | None = None) -> tuple[PurePosixPath, PurePosixPath]:
    lines = numbered_context_lines(context)
    if len(lines) < 3 or lines[0] != "oldPath: <old_file_not_found>" or not lines[1].startswith("newPath: "):
        raise CaseError("контекст не содержит однозначный полный дифф нового файла")
    original = transfer_path(lines[1].removeprefix("newPath: "))
    target = original
    if root is not None:
        prefix = relative_path(root)
        if original == prefix or not original.is_relative_to(prefix):
            raise CaseError(f"путь {original} в исходном диффе находится вне объявленного context_root {prefix}")
        target = original.relative_to(prefix)
    return original, target


def new_file_from_context(context: str, *, root: str | None = None) -> tuple[PurePosixPath, bytes]:
    _, target = context_paths(context, root=root)
    lines = numbered_context_lines(context)
    content = []
    for number, line in enumerate(lines[2:], 1):
        match = re.fullmatch(r"(\d+) \+(?: (.*))?", line)
        if match is None or int(match[1]) != number:
            raise CaseError("нарушена нумерация или формат строк исходного диффа")
        content.append(match[2] or "")
    return target, ("\n".join(content) + "\n").encode("utf-8")
