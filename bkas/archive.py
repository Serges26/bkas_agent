"""Publish a verified basket and reopen it for local validation."""

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .format import (
    MAX_PACKAGE_BYTES, MAX_PACKAGE_MEMBER_BYTES, MAX_PACKAGE_MEMBERS, PROFILE_FILE,
    generated_profile, package_path_key, package_snapshot, validate_output_package,
)
from .inputs import CaseError, transfer_path


def write_package_zip(root: Path, output: Path) -> None:
    config = validate_output_package(root)
    profile = root / PROFILE_FILE
    if not profile.exists():
        manifest = generated_profile(root, config, package_snapshot(root))
        profile.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    declare = package_snapshot(root)
    with TemporaryDirectory(dir=output.parent, prefix=".task-") as temporary:
        path = Path(temporary) / output.name
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            for name in declare:
                archive.write(root / name, name)
        with open_package(path) as restored:
            validate_output_package(restored)
            if package_snapshot(restored) != declare:
                raise CaseError("снимок файлов task.zip расходится с проверенной корзиной")
        path.replace(output)


def package_members(archive: ZipFile) -> list:
    members = archive.infolist()
    if not members or len(members) > MAX_PACKAGE_MEMBERS:
        raise CaseError("невалидное количество записей в ZIP корзины")
    total = 0
    paths = {}
    registered = set()
    for member in members:
        raw = member.filename.removesuffix("/")
        name = transfer_path(raw)
        key = package_path_key(raw)
        if key in registered:
            raise CaseError(f"повторяющийся путь в ZIP корзины: {raw}")
        registered.add(key)
        mode = member.external_attr >> 16
        expected = stat.S_IFDIR if member.is_dir() else stat.S_IFREG
        if stat.S_IFMT(mode) not in (0, expected):
            raise CaseError(f"недопустимый тип пути в ZIP корзины: {raw}")
        total += member.file_size
        if member.file_size > MAX_PACKAGE_MEMBER_BYTES or total > MAX_PACKAGE_BYTES:
            raise CaseError(f"превышен допустимый объём ZIP корзины: {raw}")
        for path, is_dir in [(name, member.is_dir()), *((parent, True) for parent in name.parents if parent.parts)]:
            item = str(path)
            alias = package_path_key(item)
            previous = paths.setdefault(alias, (item, is_dir))
            if previous != (item, is_dir):
                raise CaseError(f"несовместимые пути в ZIP корзины: {previous[0]} и {item}")
            if len(paths) > MAX_PACKAGE_MEMBERS:
                raise CaseError("слишком много путей в ZIP корзины")
    return members


@contextmanager
def open_package(path: Path):
    if path.is_dir():
        yield path
        return
    if not path.is_file() or path.suffix.lower() != ".zip":
        raise CaseError("укажите каталог корзины или ZIP")
    with ZipFile(path) as archive, TemporaryDirectory(prefix="bkas-package-") as temp:
        members = package_members(archive)
        root = Path(temp)
        for member in members:
            target = root / member.filename
            if member.is_dir():
                target.mkdir(exist_ok=True, parents=True)
            else:
                target.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(member) as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
                executable = (member.external_attr >> 16) & stat.S_IXUSR
                target.chmod(0o755 if executable else 0o644)
        yield root
