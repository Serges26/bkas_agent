"""Language-neutral description of a per-case test invocation."""

import json
from pathlib import PurePosixPath
import re
from textwrap import dedent

from .inputs import CaseError, transfer_path
from .ollama import STRING, STRINGS, check_schema, record

NATIVE_CHECK_SCHEMA = record(test_language=STRING, test_path=STRING, command=STRINGS)
NATIVE_LAYOUT_SCHEMA = record(test_language=STRING, test_path=STRING, working_directory=STRING, command=STRINGS)
FAILURE_MARKER = "BKAS_CHECK_FAILED"
SUCCESS_MARKER = "BKAS_CHECK_PASSED"


class DockerError(CaseError):
    def __init__(self, message: str, code: str, detail: str = "", *, returncode: int | None = None):
        super().__init__(message)
        self.code = code
        self.detail = detail
        self.returncode = returncode


def validate_native_check(plan: dict, repository_paths: set[PurePosixPath]) -> dict:
    if not isinstance(plan, dict):
        raise CaseError("план запуска тестов должен быть объектом")
    check_schema({key: value for key, value in plan.items() if key != "working_directory"}, NATIVE_CHECK_SCHEMA)
    language = plan["test_language"].strip()
    path = transfer_path(plan["test_path"])
    command = plan["command"]
    if not language or not path.suffix or any(
        existing.is_relative_to(path) or path.is_relative_to(existing) for existing in repository_paths
    ):
        raise CaseError("нужен отдельный файл теста с расширением в рабочей копии")
    if not command or any(not argument.strip() or any(char in argument for char in "\n\r\x00") for argument in command):
        raise CaseError("команда теста должна содержать отдельные аргументы")
    normalized = {"test_language": language, "test_path": str(path), "command": command}
    workdir = plan.get("working_directory", ".")
    if not isinstance(workdir, str):
        raise CaseError("рабочий каталог теста должен быть строкой")
    if workdir != ".":
        directory = transfer_path(workdir)
        if any(directory.is_relative_to(file) for file in repository_paths | {path}):
            raise CaseError(f"рабочий каталог теста совпадает с файлом или проходит через него: {directory}")
        normalized["working_directory"] = str(directory)
    return normalized


PYTHON_IMAGE = (
    "python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64"
)
DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
NATIVE_IMAGE_SCHEMA = record(image=STRING)
NATIVE_TIMEOUT = 70
IMAGE_REFERENCE = re.compile(
    r"(?P<repository>(?:[a-z0-9]+(?:[._-][a-z0-9]+)*(?::[0-9]+)?/)*"
    r"[a-z0-9]+(?:[._-][a-z0-9]+)*)(?::[\w.-]+)?(?P<digest>@sha256:[0-9a-f]{64})?",
    re.ASCII,
)


def image_repository(image: str) -> str:
    match = IMAGE_REFERENCE.fullmatch(image) if isinstance(image, str) else None
    if not match:
        raise CaseError("модель вернула недопустимое имя Docker-образа")
    repository = match["repository"]
    if "/" not in repository:
        return "docker.io/library/" + repository
    if repository.startswith("library/"):
        return "docker.io/" + repository
    return repository


def resolve_native_image(image: str, docker, *, allow_pull: bool = True) -> dict:
    repository = image_repository(image)
    command = ["image", "inspect", image]
    try:
        raw = docker(command, 20)
    except DockerError as exc:
        if exc.code != "docker_image_missing":
            raise
        if not allow_pull or not repository.startswith("docker.io/library/"):
            raise CaseError(f"образ {image} должен быть доступен локально") from exc
        docker(["pull", image], 180)
        raw = docker(command, 20)

    try:
        info = json.loads(raw)[0]
        config = info["Config"]
    except (IndexError, KeyError, TypeError, ValueError):
        raise CaseError("не удалось прочитать метаданные Docker-образа") from None
    if info.get("Os") != "linux" or config.get("OnBuild"):
        raise CaseError("образ должен быть Linux-образом без команд ONBUILD")
    selected = next((
        value for value in info.get("RepoDigests") or []
        if IMAGE_REFERENCE.fullmatch(value) and image_repository(value) == repository
        and ("@" not in image or value.endswith(image[image.index("@"):]))
    ), None)
    if not selected:
        raise CaseError("не удалось установить digest выбранного образа")
    env = config.get("Env") or []
    path = next((value[5:] for value in reversed(env) if value.startswith("PATH=")), DEFAULT_PATH)
    if not valid_runtime_path(path):
        raise CaseError("образ содержит недопустимый PATH")
    return {"image": selected, "path": path}


def valid_runtime_path(path: str) -> bool:
    return isinstance(path, str) and all(
        item.startswith("/") and not any(char in item for char in "\r\n\x00")
        for item in path.split(":")
    )


def native_dockerfile(image: str) -> str:
    image_repository(image)
    if IMAGE_REFERENCE.fullmatch(image)["digest"] is None or image.split("@")[0] in {"bkas_python", "scratch"}:
        raise CaseError("для Dockerfile требуется образ с фиксированным digest")
    return dedent(f"""\
        FROM {PYTHON_IMAGE} AS bkas_python
        FROM {image}
        USER 0:0
        COPY --from=bkas_python /usr/local/bin/python3* /usr/local/bin/
        COPY --from=bkas_python /usr/local/lib/libpython3* /usr/local/lib/
        COPY --from=bkas_python /usr/local/lib/python3.12/ /usr/local/lib/python3.12/
        ENV LD_LIBRARY_PATH=/usr/local/lib
        WORKDIR /app
        COPY repo/ /app/
        ENTRYPOINT []
        CMD ["/bin/sh"]
    """)


def native_runner(original: str) -> str:
    return original.replace("CHECK_TIMEOUT = 15", f"CHECK_TIMEOUT = {NATIVE_TIMEOUT + 10}")


def native_check(name: str, plan: dict) -> str:
    test_path = PurePosixPath(plan["test_path"])
    setup = "\n".join((
        f"test_file = {str(PurePosixPath('/tests/native') / (name + test_path.suffix))!r}",
        f"test_path = {str(test_path)!r}",
        f"command = {plan['command']!r}",
        f"workdir = {plan.get('working_directory', '.')!r}",
        f"timeout = {NATIVE_TIMEOUT}",
        f"passed = {SUCCESS_MARKER!r}",
        f"failed = {FAILURE_MARKER!r}",
        "",
    ))
    return setup + dedent("""\
        import json
        import os
        from pathlib import Path
        import shutil
        import subprocess
        from tempfile import TemporaryDirectory

        runtime = json.loads(Path("/tests/native-runtime.json").read_text(encoding="utf-8"))
        # Native compilers use CPU affinity to size their worker pools.
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        with TemporaryDirectory() as directory:
            project = Path(directory) / "repo"
            shutil.copytree("/app", project)
            test = project / test_path
            test.parent.mkdir(parents=True, exist_ok=True)
            if test.exists():
                raise OSError("Native test file conflicts with project")
            shutil.copyfile(test_file, test)
            directory = project / workdir
            if not directory.is_dir():
                raise OSError(f"Native test working directory does not exist: {workdir}")
            try:
                result = subprocess.run(
                    command, cwd=directory, env={**os.environ, "PATH": runtime["path"]},
                    capture_output=True, text=True, errors="replace", timeout=timeout,
                )
            except FileNotFoundError:
                raise OSError(f"Native test executable not found: {command[0]}") from None
        messages = (result.stdout + "\\n" + result.stderr).splitlines()
        markers = {line.split(": ")[-1].strip() for line in messages}
        observed = markers.intersection({passed, failed})
        if not result.returncode and observed == {passed}:
            pass
        elif result.returncode > 0 and observed == {failed}:
            raise AssertionError("Native assertion failed")
        else:
            tail = "\\n".join(line for line in messages if line.strip())[-1200:]
            raise OSError(f"Native command exited {result.returncode} without one unambiguous assertion outcome: {tail}")
    """)
