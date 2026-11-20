"""Java 17 checks for a standalone transaction-statistics contract."""

from pathlib import Path, PurePosixPath
import re
from textwrap import dedent


BEHAVIOR = {
    "total": "Сумма в копейках, пустой вход, допустимые границы long.",
    "overflow": "Переполнение long на любом промежуточном шаге.",
    "extrema": "Максимум и минимум, включая границы long и исключения для пустого списка.",
    "count_above": "Строгое сравнение с порогом, в том числе на границах long.",
    "incomes": "Только положительные операции в исходном порядке и новый изменяемый список.",
    "format_rub": "Рубли и копейки с запятой, без группировок, с сохранением знака.",
    "format_extremes": "Точное форматирование значений вне точности double и крайних long.",
    "rejects_null": "IllegalArgumentException для null-списка и null-элементов.",
}

JAVA_RUN = dedent("""\
    import secrets
    import subprocess

    nonce = secrets.token_hex(16)
    process = subprocess.run(
        ['/opt/java/openjdk/bin/java', '-XX:ActiveProcessorCount=1', '-XX:+UseSerialGC',
         '-cp', '/tmp/bkas-java-classes', 'BkasChecks', scenario, nonce],
        capture_output=True, text=True, timeout=10,
    )
    if process.returncode == 3:
        raise AssertionError(scenario)
    if process.returncode != 0 or not process.stdout.splitlines() or process.stdout.splitlines()[-1] != nonce:
        raise OSError("Java verifier did not complete")
""")


def subject(starter: str, target: PurePosixPath, instruction: str) -> str | None:
    contract = starter + "\n" + instruction
    if not all(marker in contract for marker in ("ArithmeticException", "IllegalArgumentException", "MIN_VALUE", "MAX_VALUE")):
        return None
    identifier = r"[A-Za-z_$][\w$]*"
    package = re.search(rf"(?m)^\s*package\s+({identifier}(?:\.{identifier})*)\s*;", starter)
    public = re.search(rf"\bpublic\s+final\s+class\s+({identifier})\b", starter)
    if public is None or public[1] != target.stem:
        return None
    list_arg = r"(?:java\.util\.)?List\s*<\s*Long\s*>"
    methods = (
        (r"long", "total", list_arg),
        (r"long", "max", list_arg),
        (r"long", "min", list_arg),
        (r"int", "countAbove", list_arg + rf"\s+{identifier}\s*,\s*long"),
        (list_arg, "incomes", list_arg),
        (r"String", "formatRub", r"long"),
    )
    for result, method, arguments in methods:
        if not re.search(rf"\bpublic\s+static\s+{result}\s+{method}\s*\(\s*{arguments}\s+{identifier}\s*\)", starter):
            return None
    return f"{package[1]}.{public[1]}" if package else public[1]


def test_plan(suite: Path, java_type: str, assets: Path) -> dict:
    suite.mkdir()
    template = (assets / "BkasChecks.java").read_text(encoding="utf-8")
    (suite / "BkasChecks.java").write_text(template.replace("__SUBJECT__", java_type), encoding="utf-8")

    def check(scenario: str, requirement: str) -> dict:
        return {
            "id": scenario,
            "requirements": [requirement],
            "code": f"scenario = {scenario!r}\n" + JAVA_RUN,
        }

    return {
        "fail_to_pass": [check(name, requirement) for name, requirement in BEHAVIOR.items()],
        "pass_to_pass": [check("public_api", "Сохранены класс, типы, сигнатуры и модификаторы методов.")],
        "anti_cheat": [
            "Проверяется промежуточное переполнение и точность на границах long.",
            "Проверяются null-элементы, неизменяемые списки и сохранность входа.",
            "Сигнатуры и модификаторы проверяются рефлексией. Каждый сценарий запускается отдельной JVM.",
        ],
    }
