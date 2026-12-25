"""Toolchain signals from public project manifests and vendored dependencies."""

import json
from pathlib import Path, PurePosixPath
import tomllib


BUILD_MANIFESTS = frozenset({
    "pyproject.toml", "requirements.txt", "setup.py", "setup.cfg",
    "Pipfile", "Pipfile.lock", "poetry.lock", "uv.lock",
    "pom.xml", "mvnw", "build.gradle", "build.gradle.kts", "gradlew",
    "package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock",
    "deno.json", "deno.jsonc", "tsconfig.json",
    "go.mod", "go.sum", "Cargo.toml", "Cargo.lock", "Gemfile", "Gemfile.lock",
    "composer.json", "composer.lock", "Makefile", "CMakeLists.txt",
    "Package.swift", "Package.resolved", "global.json", "Directory.Build.props",
})


def project_manifests(repository: Path, source_paths: set[PurePosixPath]) -> dict[str, str]:
    result = {}
    budget = 7000
    for path in sorted(source_paths, key=lambda item: (len(item.parts), item.as_posix())):
        name = path.name
        if not (name in BUILD_MANIFESTS or name.startswith("requirements") and path.suffix == ".txt"
                or path.suffix in {".csproj", ".fsproj", ".sln"}):
            continue
        if budget <= 0:
            break
        # The model sees only the public portion within the per-stage input budget.
        with repository.joinpath(*path.parts).open("rb") as stream:
            snippet = stream.read(min(1400, budget)).decode("utf-8", errors="replace")
        result[path.as_posix()] = snippet
        budget -= len(snippet)
    return result


def runtime_strategy(language: str, paths: set[PurePosixPath], manifests: dict[str, str],
                     image: str | None, builtins: set[str], *, repository: Path | None = None) -> tuple[str, list[str]]:
    if image:
        return "native", ["metadata.runtime_image"]
    if language not in builtins:
        return "native", [f"language:{language}"]
    signals = []
    for path in sorted(paths):
        name = path.name
        if language == "java" and name in {"pom.xml", "build.gradle", "build.gradle.kts", "gradlew", "mvnw",
                                             "module-info.java"}:
            signals.append(path.as_posix())
            continue
        python_manifest = language == "python" and (
            name in {"pyproject.toml", "setup.py", "setup.cfg", "Pipfile", "Pipfile.lock", "poetry.lock", "uv.lock"}
            or name.startswith("requirements") and path.suffix == ".txt"
        )
        javascript_manifest = language == "javascript" and name in {"package.json", "deno.json", "deno.jsonc"}
        if not (python_manifest or javascript_manifest):
            continue
        snippet = manifests.get(path.as_posix(), "")
        if repository is not None:
            with repository.joinpath(*path.parts).open("rb") as stream:
                raw = stream.read(65_537)
            if len(raw) > 65_536:
                signals.append(path.as_posix())
                continue
            snippet = raw.decode("utf-8-sig", errors="replace")
        parser = python_dependencies if python_manifest else javascript_dependencies
        if parser(name, snippet):
            signals.append(path.as_posix())
    return ("native", signals) if signals else ("builtin", [])


def python_dependencies(name: str, snippet: str) -> bool:
    if name.startswith("requirements") and name.endswith(".txt"):
        return any(line.strip() and not line.lstrip().startswith("#") for line in snippet.splitlines())
    if name in {"setup.py", "setup.cfg", "Pipfile", "Pipfile.lock", "poetry.lock", "uv.lock"}:
        return True
    if name != "pyproject.toml":
        return False
    try:
        config = tomllib.loads(snippet)
    except tomllib.TOMLDecodeError:
        return True
    project, tool = config.get("project", {}), config.get("tool", {})
    return bool(
        not isinstance(project, dict) or not isinstance(tool, dict)
        or project.get("dependencies") or project.get("optional-dependencies") or tool.get("poetry")
    )


def javascript_dependencies(name: str, snippet: str) -> bool:
    if name in {"deno.json", "deno.jsonc"}:
        return True
    if name != "package.json":
        return False
    try:
        package = json.loads(snippet)
    except ValueError:
        return True
    return isinstance(package, dict) and any(package.get(key) for key in (
        "dependencies", "devDependencies", "optionalDependencies", "peerDependencies", "workspaces",
    ))
