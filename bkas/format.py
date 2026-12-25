"""Write and validate the BKAS 1.1 configuration and package boundaries."""

from hashlib import file_digest
import json
import math
from pathlib import Path
import re
import stat
import tomllib
from unicodedata import normalize

from .inputs import CaseError, transfer_path

DEFAULT_AUTHOR_NAME = "bkas agent"
DIFFICULTY_LEVELS = ("easy", "medium", "hard")
REQUIRED_METADATA = ("bank_domain", "language", "build_tool", "difficulty", "source", "team")
ENTRYPOINTS = ("tests/test.sh", "solution/solve.sh")
REQUIRED_FILES = ("task.toml", "instruction.md", "environment/Dockerfile", *ENTRYPOINTS)
PROFILE_FILE = "tests/bkas-package.json"
PACKAGE_PROFILE = "bkas-agent/1"
MAX_PACKAGE_MEMBERS = 10_000
MAX_PACKAGE_BYTES = 192_000_000
MAX_PACKAGE_MEMBER_BYTES = 32_000_000


def nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_metadata(task: dict, metadata: dict) -> None:
    name = task.get("name", "")
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", name):
        raise CaseError("task.name должен иметь форму org/name")
    if any(part in (".", "..") for part in name.split("/")):
        raise CaseError("некорректный идентификатор кейса")
    if not nonempty(task.get("description")):
        raise CaseError("отсутствует task.description")
    authors = task.get("authors")
    if not isinstance(authors, list) or not authors or any(
        not isinstance(author, dict)
        or not nonempty(author.get("name"))
        or not isinstance(author.get("email"), str)
        or (
            not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", author["email"])
            and (author["name"], author["email"]) != (DEFAULT_AUTHOR_NAME, "")
        )
        for author in authors
    ):
        raise CaseError(f"task.authors должен содержать имя и email. Для {DEFAULT_AUTHOR_NAME} допустим пустой email")
    for key in REQUIRED_METADATA:
        if not nonempty(metadata.get(key)):
            raise CaseError(f"отсутствует metadata.{key}")
    if metadata["difficulty"] not in DIFFICULTY_LEVELS:
        raise CaseError("metadata.difficulty должен быть easy, medium или hard")


def parse_config(path: Path) -> dict:
    with path.open("rb") as stream:
        try:
            config = tomllib.load(stream)
        except tomllib.TOMLDecodeError as exc:
            raise CaseError("невалидный TOML") from exc
    return config


def encode_string(text: str) -> str:
    return json.dumps(text, ensure_ascii=False).replace("\x7f", r"\u007f")


def array(items: list[str]) -> str:
    return "[" + ", ".join(encode_string(item) for item in items) + "]"


def write_config(path: Path, task: dict, metadata: dict) -> None:
    validate_metadata(task, metadata)
    lines = ['schema_version = "1.1"', "", "[task]"]
    for key in ("name", "description"):
        lines.append(f"{key} = {encode_string(task[key])}")
    for author in task["authors"]:
        lines.extend(("", "[[task.authors]]"))
        for field in ("name", "email"):
            lines.append(f"{field} = {encode_string(author[field])}")
    lines.extend(("", "[metadata]", 'task_type = "agentic"'))
    lines.extend(f"{key} = {encode_string(metadata[key])}" for key in REQUIRED_METADATA)
    for field in ("fail_to_pass", "pass_to_pass", "anti_cheat"):
        if field in metadata:
            lines.append(f"{field} = {array(metadata[field])}")
    lines.extend((
        "", "[agent]", "timeout_sec = 1800.0",
        "", "[verifier]", "timeout_sec = 300.0",
        "", "[environment]", 'os = "linux"', "allow_internet = false",
        "build_timeout_sec = 300.0", "cpus = 1", "memory_mb = 512", "",
    ))
    path.write_text("\n".join(lines), encoding="utf-8")


def section(config: dict, name: str) -> dict:
    value = config.get(name)
    if not isinstance(value, dict):
        raise CaseError(f"отсутствует таблица [{name}]")
    return value


def check_plan(root: Path, metadata: dict) -> dict[str, list[str]]:
    path = root / "tests/plan.json"
    if not path.is_file():
        raise CaseError("отсутствует tests/plan.json")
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
        ):
            raise CaseError(f"tests/plan.json расходится с task.toml в группе {group}")
        for name in names:
            script = root / "tests/checks" / f"{name}.py"
            if not script.is_file() or script.stat().st_size == 0:
                raise CaseError(f"отсутствует или пуст файл проверки tests/checks/{name}.py")
    runner = root / "tests/runner.py"
    if not runner.is_file() or runner.stat().st_size == 0:
        raise CaseError("отсутствует или пуст tests/runner.py")
    return value


def validate_package(root: Path) -> dict:
    for name in REQUIRED_FILES:
        path = root / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
            raise CaseError(f"отсутствует обязательный файл {name}")
    for name in ENTRYPOINTS:
        if root.joinpath(name).stat().st_mode & stat.S_IXUSR == 0:
            raise CaseError(f"{name} должен быть исполняемым")
    repo = root / "environment/repo"
    if not repo.is_dir() or not any(path.is_file() for path in repo.rglob("*")):
        raise CaseError("отсутствует стартовый код в environment/repo")
    for path in root.rglob("*"):
        transfer_path(path.relative_to(root).as_posix())
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise CaseError("недопустимый тип файла в корзине")
        relative = path.relative_to(root)
        if relative.parts[:2] != ("environment", "repo") and (
            path.name in {"reward.txt", "result.json", "trajectory.json", "logs", "test-stdout.txt"}
            or path.suffix == ".log"
        ):
            raise CaseError(f"артефакт прогона внутри task package: {relative}")
    config = parse_config(root / "task.toml")
    if config.get("schema_version") != "1.1":
        raise CaseError("требуется schema_version = \"1.1\"")
    task, metadata = section(config, "task"), section(config, "metadata")
    validate_metadata(task, metadata)
    for name in ("agent", "verifier"):
        timeout = section(config, name).get("timeout_sec")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise CaseError(f"некорректное значение {name}.timeout_sec")
    if section(config, "environment").get("allow_internet") is not False:
        raise CaseError("требуется environment.allow_internet = false")
    if metadata.get("task_type") != "agentic":
        raise CaseError("требуется metadata.task_type = 'agentic'")
    groups = []
    for field, minimum in (("fail_to_pass", 2), ("pass_to_pass", 1), ("anti_cheat", 0)):
        items = metadata.get(field, [] if minimum == 0 else None)
        if (
            not isinstance(items, list) or len(items) < minimum
            or not all(nonempty(item) for item in items)
            or len(set(items)) != len(items)
        ):
            raise CaseError(f"некорректный список metadata.{field}")
        if minimum > 0:
            groups.extend(items)
    if len(set(groups)) != len(groups):
        raise CaseError("одна проверка отнесена к разным группам")
    return config


def package_path_key(name: str) -> str:
    return normalize("NFC", name).casefold()


def package_snapshot(root: Path) -> dict:
    entries = {}
    aliases = set()
    total = 0
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        transfer_path(name)
        key = package_path_key(name)
        if key in aliases:
            raise CaseError(f"неоднозначный путь внутри task package: {name}")
        aliases.add(key)
        if len(aliases) > MAX_PACKAGE_MEMBERS:
            raise CaseError("слишком много путей внутри task package")
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise CaseError(f"недопустимый тип файла в task package: {name}")
        if path.is_dir():
            entries[name] = {"type": "directory"}
            continue
        attributes = path.stat()
        total += attributes.st_size
        if total > MAX_PACKAGE_BYTES or attributes.st_size > MAX_PACKAGE_MEMBER_BYTES:
            raise CaseError(f"превышен допустимый размер task package: {name}")
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        entries[name] = {"type": "file", "sha256": digest, "executable": bool(attributes.st_mode & stat.S_IXUSR)}
    return entries


def generated_profile(root: Path, config: dict, snapshot: dict) -> dict:
    plan = check_plan(root, config["metadata"])
    names = {name for group in plan.values() for name in group}
    test_scripts = {f"tests/checks/{name}.py" for name in names}
    test_helpers = {
        *test_scripts, "tests/test.sh", "tests/runner.py", "tests/plan.json", "tests/native-runtime.json",
        *(f"tests/java/BkasCheck_{name}.java" for name in names),
        *(f"tests/javascript/{name}.mjs" for name in names),
    }
    for path, entry in snapshot.items():
        if entry["type"] == "directory":
            continue
        if (
            path in REQUIRED_FILES or path in test_helpers or path == PROFILE_FILE
            or path.startswith(("environment/repo/", "solution/files/"))
            or re.fullmatch(r"solution/reference(?:[.][\w+-]+)?", path)
            or (path.startswith("tests/native/") and Path(path).stem in names and len(Path(path).parts) == 3)
        ):
            continue
        raise CaseError(f"путь не относится к артефактам сборщика: {path}")
    return {"profile": PACKAGE_PROFILE, "entries": {path: entry for path, entry in snapshot.items() if path != PROFILE_FILE}}


def validate_output_package(root: Path) -> dict:
    config = validate_package(root)
    snapshot = package_snapshot(root)
    metadata = config["metadata"]
    references = metadata["fail_to_pass"] + metadata["pass_to_pass"]
    owned = PROFILE_FILE in snapshot or "tests/runner.py" in snapshot or all(
        re.fullmatch(r"tests/checks/[a-z][a-z0-9_]{0,63}[.]py", name) for name in references
    )
    if owned:
        profile = generated_profile(root, config, snapshot)
        if PROFILE_FILE in snapshot:
            try:
                packed = json.loads((root / PROFILE_FILE).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise CaseError("не удалось прочитать манифест файлов корзины") from None
            if packed != profile:
                declared = packed.get("entries") if isinstance(packed, dict) else None
                if isinstance(declared, dict):
                    actual = profile["entries"]
                    differences = sorted(
                        name for name in declared.keys() | actual.keys() if declared.get(name) != actual.get(name)
                    )
                    if differences:
                        raise CaseError(f"манифест файлов корзины расходится с артефактом: {differences[0]}")
                raise CaseError("манифест файлов корзины расходится с её профилем")
    return config
