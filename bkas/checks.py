"""Serialize generated checks with reusable language-level runners."""

import ast
from pathlib import PurePosixPath
import re
from textwrap import dedent, indent

from .inputs import CaseError
from .ollama import STRING, STRINGS, record


GROUP = {"type": "string", "enum": ["fail_to_pass", "pass_to_pass"]}
PLAN_SCHEMA = record(
    checks={
        "type": "array",
        "items": record(id=STRING, group=GROUP, requirement=STRING, criterion=STRING),
    },
    anti_cheat=STRINGS,
)
CHECK_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
JAVA_DRIVER = dedent("""\
    import secrets
    import subprocess
    from pathlib import Path
    from tempfile import TemporaryDirectory

    nonce = secrets.token_hex(16)
    app_classes = '/tmp/bkas-java-classes'
    jdk = '/opt/java/openjdk/bin'
    with TemporaryDirectory() as classes:
        compilation = subprocess.run(
            [f'{jdk}/javac', '-J-XX:ActiveProcessorCount=1', '-J-XX:+UseSerialGC', '-proc:none',
             '--release', '17', '-encoding', 'UTF-8', '-cp', app_classes, '-d', classes,
             str(Path('/tests/java') / (checker + '.java'))],
            capture_output=True, text=True, timeout=8,
        )
        if compilation.returncode:
            raise OSError('Generated Java check does not compile')
        result = subprocess.run(
            [f'{jdk}/java', '-ea', '-XX:ActiveProcessorCount=1', '-XX:+UseSerialGC',
             '-cp', classes + ':' + app_classes, checker, nonce],
            capture_output=True, text=True, timeout=5,
        )
    if result.returncode == 3:
        raise AssertionError('Java assertion failed')
    if result.returncode or not result.stdout.splitlines() or result.stdout.splitlines()[-1] != nonce:
        raise OSError('Java check did not complete')
""")


def code_body(text: str, language: str) -> str:
    body = text.strip()
    fence = "python|py" if language == "python" else "java"
    block = re.fullmatch(rf"(?s)```(?:{fence})?[ \t]*\r?\n(.*?)\r?\n```", body)
    if block:
        body = block[1].strip()
    if not body or "```" in body:
        raise CaseError("ожидался один исполняемый блок проверки")
    return body


def java_check(identifier: str, body: str) -> tuple[str, str]:
    name = "BkasCheck_" + identifier
    wrapping = dedent("""\
        import java.util.*;
        import java.lang.reflect.*;
        import java.nio.file.*;
        import java.math.*;

        public final class NAME {
            static void check() throws Exception {
        BODY
            }

            public static void main(String[] args) throws Exception {
                try {
                    check();
                } catch (AssertionError | RuntimeException failed) {
                    System.exit(3);
                }
                System.out.println(args[0]);
            }
        }
    """)
    return wrapping.replace("NAME", name).replace("BODY", indent(body, " " * 8)), f"checker = {name!r}\n" + JAVA_DRIVER


def artifact_guard(targets: list[PurePosixPath]) -> str:
    paths = [str(PurePosixPath("/app") / path) for path in targets]
    return (
        "from pathlib import Path as _BkasPath\n"
        f"assert all(_BkasPath(path).is_file() for path in {paths!r}), 'Required artifact missing'\n"
    )


REVIEW_FUNCTIONS = {"len", "all", "any", "isinstance", "set", "sorted", "min", "max"}
REVIEW_METHODS = {"get", "strip", "lower", "casefold", "split", "splitlines", "startswith", "endswith"}


def review_expression(expression: str) -> None:
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            allowed = (
                isinstance(node.func, ast.Name) and node.func.id in REVIEW_FUNCTIONS
                or isinstance(node.func, ast.Attribute) and node.func.attr in REVIEW_METHODS
            )
            if not allowed:
                raise CaseError("проверка отчёта должна быть выражением без операций с файлами")
        if isinstance(node, (ast.Lambda, ast.NamedExpr)) or isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise CaseError("проверка отчёта должна быть проверяемым логическим выражением")
    if not any(isinstance(node, ast.Name) and node.id == "report" for node in ast.walk(tree)):
        raise CaseError("проверка не обращается к содержимому отчёта")


def review_script(target: PurePosixPath, expression: str) -> str:
    path = str(PurePosixPath("/app") / target)
    lines = ["from pathlib import Path", f"output = Path({path!r})"]
    if target.suffix == ".json":
        lines += ["import json", "report = json.loads(output.read_text(encoding='utf-8'))"]
    else:
        lines += ["report = output.read_text(encoding='utf-8')"]
    lines += [f"assert ({expression})"]
    return "\n".join(lines) + "\n"
