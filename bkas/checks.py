"""Serialize generated checks with reusable language-level runners."""

import json
from pathlib import PurePosixPath
import re
from textwrap import dedent, indent

from .inputs import CaseError
from .ollama import STRING, STRINGS, check_schema, record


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


REVIEW_OPERATIONS = ["equals", "length", "type", "contains", "item_includes"]
REVIEW_SCHEMA = record(assertions={
    "type": "array",
    "items": record(
        path=STRINGS, op={"type": "string", "enum": REVIEW_OPERATIONS}, expected_json=STRING,
    ),
})
REVIEW_TYPES = {"object", "array", "string", "number", "integer", "boolean"}


def review_assertions(raw: dict) -> list[tuple[list[str], str, object]]:
    check_schema(raw, REVIEW_SCHEMA)
    if not 1 <= len(raw["assertions"]) <= 12:
        raise CaseError("ожидались проверяемые условия на отчёт")
    result = []
    for assertion in raw["assertions"]:
        path, op = assertion["path"], assertion["op"]
        encoded = assertion["expected_json"]
        try:
            expected = json.loads(encoded)
        except ValueError:
            if op not in {"type", "equals", "contains"}:
                raise CaseError("ожидаемое значение проверки отчёта должно быть JSON") from None
            expected = encoded
        if op == "type" and (not isinstance(expected, str) or expected not in REVIEW_TYPES):
            raise CaseError("неподдерживаемый тип проверки отчёта")
        if op == "length" and (type(expected) is not int or expected < 0):
            raise CaseError("ожидаемая длина должна быть неотрицательным целым числом")
        if op == "item_includes" and (not isinstance(expected, dict) or not expected):
            raise CaseError("для item_includes ожидается непустой объект")
        result.append((path, op, expected))
    return result


def review_script(target: PurePosixPath, encoded: str) -> str:
    checks = review_assertions(json.loads(encoded))
    path = str(PurePosixPath("/app") / target)
    lines = ["from pathlib import Path", f"output = Path({path!r})"]
    if target.suffix == ".json":
        lines += ["import json", "report = json.loads(output.read_text(encoding='utf-8'))"]
    else:
        lines += ["report = output.read_text(encoding='utf-8')"]
    lines.append(f"checks = {checks!r}")
    lines.append(dedent("""        kinds = {"object": (dict,), "array": (list,), "string": (str,),
                 "number": (int, float), "integer": (int,), "boolean": (bool,)}
        for path, operation, expected in checks:
            value = report
            for part in path:
                if isinstance(value, dict):
                    assert part in value
                    value = value[part]
                else:
                    assert isinstance(value, list) and part.isdecimal() and int(part) < len(value)
                    value = value[int(part)]
            if operation == "equals":
                assert type(value) is type(expected) and value == expected
            elif operation == "length":
                assert isinstance(value, (list, dict, str)) and len(value) == expected
            elif operation == "type":
                assert type(value) in kinds[expected]
            elif operation == "contains":
                assert isinstance(value, (list, dict, str)) and expected in value
            elif operation == "item_includes":
                assert isinstance(value, list) and any(
                    isinstance(item, dict) and all(key in item and item[key] == content
                                                  for key, content in expected.items())
                    for item in value
                )
    """))
    return "\n".join(lines) + "\n"
