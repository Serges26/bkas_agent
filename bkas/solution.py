"""Read reference data from an existing basket's shell script without running it."""

from io import BytesIO
from pathlib import PurePosixPath
import re
import shlex

from .inputs import CaseError, Input, transfer_path


SHELL_WORD = r"""(?:[\w./,+@-]+|'[^']*'|"[^"$`\\]*")+"""
LITERAL_FILE = re.compile(
    rf"""cat\s*>\s*(?P<path>{SHELL_WORD})\s*<<\s*(?P<quote>['"])(?P<end>[A-Za-z_0-9]+)(?P=quote)"""
)
LITERAL_COMMAND = re.compile(rf"{SHELL_WORD}(?:[ \t]+{SHELL_WORD})*")
SHELL_SETTINGS = {"set -e", "set -eu", "set -euo pipefail"}


def under_root(path: str, root: str) -> PurePosixPath:
    if not path.startswith(root + "/"):
        raise CaseError(f"в solution/solve.sh ожидается путь внутри {root}")
    return transfer_path(path.removeprefix(root + "/"))


def read_solution(source: Input, script: str) -> dict[PurePosixPath, tuple[str, bytes]]:
    prefix = script.removesuffix("solve.sh")
    lines = enumerate(BytesIO(source.read(script)), 1)
    files = {}
    for line_number, raw in lines:
        message = f"{script}:{line_number}"
        try:
            line = raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            raise CaseError(f"{message}: команды переноса эталона должны быть UTF-8") from None
        if not line or line.startswith("#") or line in SHELL_SETTINGS:
            continue
        literal = LITERAL_FILE.fullmatch(line)
        if literal is not None:
            path, = shlex.split(literal["path"])
            target = under_root(path, "/app")
            marker = literal["end"].encode("ascii")
            content = bytearray()
            for _, raw in lines:
                if raw.removesuffix(b"\n") == marker:
                    break
                content.extend(raw)
            else:
                raise CaseError(f"{message}: литеральный блок в solution/solve.sh не закрыт")
            name, data = script, bytes(content)
        elif LITERAL_COMMAND.fullmatch(line):
            words = shlex.split(line)
            if words[:2] == ["mkdir", "-p"] and len(words) == 3:
                if words[2] != "/app":
                    under_root(words[2], "/app")
                continue
            if words[:1] != ["cp"] or len(words) != 3:
                raise CaseError(
                    f"{message}: неподдерживаемая команда {words[0]!r}. "
                    "Передайте статическое дерево эталона через reference_directory в case-input.toml"
                )
            target = under_root(words[2], "/app")
            name = prefix + under_root(words[1], "/solution").as_posix()
            data = source.read(name)
        else:
            raise CaseError(
                f"{message}: нелитеральная команда в solution/solve.sh. "
                "Передайте статическое дерево эталона через reference_directory в case-input.toml"
            )
        if target in files:
            raise CaseError("solution/solve.sh повторно записывает один и тот же файл")
        files[target] = (name, data)
    if not files:
        raise CaseError("в solution/solve.sh не найдены данные эталона")
    return files
