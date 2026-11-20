"""Write and validate the BKAS 1.1 configuration and package boundaries."""

import json
import math
from pathlib import Path
import re
import stat
import tomllib

from .inputs import CaseError, transfer_path

REQUIRED_METADATA = ("bank_domain", "language", "build_tool", "difficulty", "source", "team")
ENTRYPOINTS = ("tests/test.sh", "solution/solve.sh")
REQUIRED_FILES = ("task.toml", "instruction.md", "environment/Dockerfile", *ENTRYPOINTS)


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
        or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", author["email"])
        for author in authors
    ):
        raise CaseError("task.authors должен содержать имя и email каждого автора")
    for key in REQUIRED_METADATA:
        if not nonempty(metadata.get(key)):
            raise CaseError(f"отсутствует metadata.{key}")
    if metadata["difficulty"] not in ("easy", "medium", "hard"):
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
        if path.name in {"reward.txt", "result.json", "trajectory.json", "logs", "test-stdout.txt"} or path.suffix == ".log":
            raise CaseError("артефакт прогона внутри task package")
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
