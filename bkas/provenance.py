"""Reproducible identities and atomic private evidence for a build."""

import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import platform
import sys
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener
from tempfile import NamedTemporaryFile


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def write_json(path: Path, value) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        temporary.chmod((path.stat().st_mode & 0o777) if path.is_file() else 0o644)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def code_snapshot(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def input_snapshot(source) -> dict:
    if source.archive is not None:
        return {
            "kind": "zip", "name": source.root.name, "sha256": file_digest(source.root),
            "prefix": source.prefix,
        }
    entries = {}
    for name in sorted(source.entries):
        info = source.root.joinpath(name).stat()
        entries[name] = {
            "size": info.st_size, "mtime_ns": info.st_mtime_ns,
            "executable": bool(info.st_mode & 0o111),
        }
    return {"kind": "directory", "entries": entries, "directories": sorted(source.directories)}


def control_snapshot(root: Path | None) -> dict[str, str] | None:
    if root is None:
        return None
    return {
        path.relative_to(root).as_posix(): file_digest(path)
        for path in sorted(root.rglob("*"))
        if not path.is_symlink() and path.is_file()
    }


def environment_snapshot() -> dict:
    return {
        "python": sys.version.split()[0], "system": platform.system(),
        "machine": platform.machine(), "release": platform.release(),
        "uid_available": hasattr(os, "getuid"),
    }


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def ollama_digest(endpoint: str, tag: str) -> str | None:
    opener = build_opener(ProxyHandler({}), NoRedirect())
    name = tag if ":" in tag.rsplit("/", 1)[-1] else tag + ":latest"
    try:
        with opener.open(endpoint.rstrip("/") + "/api/tags", timeout=5) as response:
            models = json.loads(response.read(2_000_000)).get("models", [])
        for model in models:
            digest = model.get("digest")
            if name in (model.get("name"), model.get("model")) and isinstance(digest, str) and digest:
                return digest
    except (OSError, URLError, HTTPException, ValueError, AttributeError, TypeError, RecursionError):
        return None
    return None
