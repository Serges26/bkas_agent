"""Serialize generated checks with reusable language-level runners."""

import ast
import builtins
import json
import keyword
from math import isfinite
from pathlib import PurePosixPath
import re
from textwrap import dedent, indent

from .inputs import CaseError
from .report_schema import schema_source, validate_supported_schema
from .ollama import STRING, STRINGS, check_schema, record


PLANNED_CHECKS = {"type": "array", "items": record(id=STRING, requirement=STRING, criterion=STRING)}
REGRESSION_PLAN_SCHEMA = record(requirement=STRING, criterion=STRING)
CHECK_CODE_SCHEMA = record(code=STRING)
PYTHON_CALL_SCHEMA = record(
    outcome={"type": "string", "enum": ["value", "exception", "type", "unsupported"]},
    expected=STRING,
    result_type={"type": "string", "enum": ["any", "int", "float", "bool", "str", "bytes", "list", "tuple", "dict", "set"]},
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
            raise OSError('Generated Java check does not compile: ' + compilation.stderr.strip()[-1000:])
        result = subprocess.run(
            [f'{jdk}/java', '-ea', '-XX:ActiveProcessorCount=1', '-XX:+UseSerialGC',
             '-cp', classes + ':' + app_classes, checker, nonce],
            capture_output=True, text=True, timeout=5,
        )
    if result.returncode == 3:
        raise AssertionError('Java assertion failed: ' + result.stderr.strip()[-1000:])
    if result.returncode or not result.stdout.splitlines() or result.stdout.splitlines()[-1] != nonce:
        raise OSError('Java check did not complete: ' + result.stderr.strip()[-1000:])
""")


def code_body(text: str, language: str) -> str:
    body = text.strip()
    fence = {"python": "python|py", "java": "java", "javascript": "javascript|js|mjs"}.get(language, r"[\w.+#-]+")
    block = re.fullmatch(rf"(?s)```(?:{fence})?[ \t]*\r?\n(.*?)\r?\n```", body)
    if block:
        body = block[1].strip()
    if not body or "```" in body:
        raise CaseError("ожидался один исполняемый блок проверки")
    return body


def invoke_standalone_check(body: str) -> str:
    tree = ast.parse(body)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or not all(isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)) for node in tree.body):
        return body
    function = functions[0]
    arguments = function.args
    if function.decorator_list or arguments.args or arguments.posonlyargs or arguments.kwonlyargs:
        return body
    return f"{body}\n\n{function.name}()"


class PythonBindingError(CaseError):
    """The check lost its connection to the project's real implementation."""


def bind_python_check(body: str, prelude: str, symbol: str, target: str | None = None) -> str:
    tree = ast.parse(body)
    # A model sometimes echoes the runner's import. Only elide the exact
    # declaration at module scope before executable statements. Never strip
    # an arbitrary import, assignment, or a definition of the implementation.
    imports = ast.parse(prelude).body
    trusted = [ast.dump(stmt) for stmt in imports]
    protected = {symbol, imports[-1].names[0].name}
    if [ast.dump(stmt) for stmt in tree.body[:len(trusted)]] == trusted:
        del tree.body[:len(trusted)]
        body = ast.unparse(tree)
    else:
        for index, stmt in enumerate(tree.body):
            if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
                break
            if ast.dump(stmt) == trusted[-1]:
                del tree.body[index]
                body = ast.unparse(tree)
                break
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and (node.asname or node.name.split('.')[0]) in protected | {"*"}:
            raise PythonBindingError(f"убери импорт {symbol}: функция уже доступна, вызывай её напрямую")
        if (isinstance(node, ast.Name) and node.id in protected and isinstance(node.ctx, (ast.Store, ast.Del))
                or isinstance(node, ast.arg) and node.arg in protected
                or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler,
                                     ast.MatchAs, ast.MatchStar)) and node.name in protected
                or isinstance(node, ast.MatchMapping) and node.rest in protected):
            raise PythonBindingError(f"нельзя переопределять уже импортированный объект {symbol}")
    if not any(isinstance(n, ast.Name) and n.id == symbol and isinstance(n.ctx, ast.Load)
               for n in ast.walk(tree)):
        # Structural checks may read the real target without importing it.
        # The assertion still has to observe that file in validate_python_assertion.
        if target and any(isinstance(n, ast.Constant) and n.value == f"/app/{target}" for n in ast.walk(tree)):
            return body
        raise PythonBindingError(f"обратись к уже импортированному объекту {symbol}")
    return prelude + "\n" + body


def python_module(path: PurePosixPath) -> str | None:
    """Keep the original path when a parent cannot appear in a Python import."""
    if (path.is_absolute() or ".." in path.parts or path.suffix != ".py"
            or not path.stem.isidentifier() or keyword.iskeyword(path.stem)):
        return None
    parts = path.with_suffix("").parts
    if all(part.isidentifier() and not keyword.iskeyword(part) for part in parts):
        return ".".join(parts)
    return str(path)


def python_import(module: str, symbol: str, alias: str = "") -> str:
    prefix = ""
    if "/" in module:
        # Add only the non-package prefix. Preserve any real package below it
        # so that relative imports in the project still have their package.
        parts = PurePosixPath(module).with_suffix("").parts
        split = 1 + max(i for i, part in enumerate(parts) if not part.isidentifier() or keyword.iskeyword(part))
        root = str(PurePosixPath("/app", *parts[:split]))
        prefix = f"import sys\nsys.path.insert(0, {root!r})\n"
        module = ".".join(parts[split:])
    return prefix + f"from {module} import {symbol}" + (f" as {alias}" if alias else "")


def python_test_binding(sources: dict[str, str], targets: list[str]) -> tuple[str, ast.FunctionDef] | None:
    """Offer a pre-bound subject only when there is one unambiguous public API."""
    if len(targets) != 1 or targets[0] not in sources:
        return None
    module = python_module(PurePosixPath(targets[0]))
    if not module:
        return None
    try:
        tree = ast.parse(sources[targets[0]])
    except SyntaxError:
        return None
    public = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
              and not node.name.startswith("_")]
    if len(public) != 1 or not isinstance(public[0], ast.FunctionDef):
        return None
    return module, public[0]


def python_call_scenario(criterion: str, sources: dict[str, str]) -> tuple[str, str, str] | None:
    """Find a single literal call to a known top-level Python function."""
    functions = {}
    for name, text in sources.items():
        path = PurePosixPath(name)
        module = python_module(path)
        if not module:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                functions.setdefault(node.name, set()).add(module)
    calls = set()
    for match in re.finditer(r"(?<![\w.])([A-Za-z_]\w*)\([^()\n]*\)", criterion):
        name = match[1]
        modules = functions.get(name, set())
        if len(modules) != 1:
            continue
        try:
            call = ast.parse(match[0], mode="eval").body
            for value in [*call.args, *(item.value for item in call.keywords)]:
                ast.literal_eval(value)
        except (SyntaxError, ValueError, TypeError):
            continue
        if any(item.arg is None for item in call.keywords):
            continue
        call.func = ast.Name(id="_subject", ctx=ast.Load())
        calls.add((next(iter(modules)), name, ast.unparse(call)))
    if len(calls) == 1:
        return calls.pop()
    return None


def python_call_check(scenario: tuple[str, str, str], answer: dict) -> str:
    module, function, call = scenario
    outcome = answer["outcome"]
    expected = answer["expected"].strip()
    result_type = answer["result_type"]
    lines = [python_import(module, function, "_subject")]
    if outcome == "exception":
        exception = getattr(builtins, expected, None)
        if not isinstance(exception, type) or not issubclass(exception, Exception):
            raise CaseError("ожидался конкретный встроенный тип исключения")
        lines.extend([f"try:\n    {call}", f"except {expected}:\n    pass",
                      "else:\n    raise AssertionError('Expected exception was not raised')"])
        return "\n".join(lines)
    if outcome not in {"value", "type"} or (outcome == "type" and result_type == "any"):
        raise CaseError("проверка вызова требует ожидаемое значение, тип или исключение")
    if outcome == "value":
        if not expected:
            raise CaseError("не указано ожидаемое значение вызова")
        tree = ast.parse(expected, mode="eval")
        pure_calls = {"abs", "float", "int", "max", "min", "round", "sum"}
        allowed = (ast.Expression, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Load,
                   ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
                   ast.UnaryOp, ast.UAdd, ast.USub, ast.Call, ast.Name)
        for node in ast.walk(tree):
            if (
                not isinstance(node, allowed) or (isinstance(node, ast.Name) and node.id not in pure_calls)
                or (isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.keywords))
            ):
                raise CaseError("ожидалось литеральное значение или выражение из констант")
        expected = ast.unparse(tree)
    if result_type == "any":
        lines.append(f"assert {call} == ({expected})")
    else:
        lines.append(f"result = {call}")
        lines.append(f"assert type(result) is {result_type}")
        if outcome == "value":
            lines.append(f"assert result == ({expected})")
    return "\n".join(lines)


def python_check_statements(code: str) -> list[ast.stmt]:
    """Recognize only our exact import prelude when comparing generated checks."""
    statements = ast.parse(code).body
    if len(statements) >= 3 and isinstance(statements[2], ast.ImportFrom) and ast.unparse(statements[0]) == "import sys":
        setup = statements[1]
        if (isinstance(setup, ast.Expr) and isinstance(setup.value, ast.Call)
                and len(setup.value.args) == 2 and isinstance(setup.value.args[1], ast.Constant)):
            root = setup.value.args[1].value
            if isinstance(root, str) and root.startswith("/app/") and ast.unparse(setup) == f"sys.path.insert(0, {root!r})":
                statements = statements[2:]
                statements[0].module = root + "/" + (statements[0].module or "")
    return statements


def python_call_observation(code: str, *, direct: bool = False) -> dict | None:
    """Describe the assertions in a generated single-call script."""
    statements = python_check_statements(code)
    if not statements or not isinstance(statements[0], ast.ImportFrom):
        return None
    imported, *statements = statements
    if len(imported.names) != 1 or not direct and imported.names[0].asname != "_subject":
        return None
    symbol = imported.names[0].asname or imported.names[0].name
    calls = [
        node for stmt in statements for node in ast.walk(stmt)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == symbol
    ]
    if len(calls) != 1:
        return None
    call = calls[0]
    observation = {"call": ast.unparse(call).replace(symbol + "(", imported.names[0].name + "(", 1)}
    if imported.module and (direct or imported.module.startswith("/app/")):
        observation["module"] = imported.module
    if len(statements) == 1 and isinstance(statements[0], ast.Try):
        attempt = statements[0]
        if (
            len(attempt.body) == 1 and isinstance(attempt.body[0], ast.Expr) and attempt.body[0].value is call
            and not attempt.finalbody and len(attempt.handlers) == 1 and len(attempt.orelse) == 1
            and isinstance(attempt.handlers[0].type, ast.Name) and isinstance(attempt.orelse[0], ast.Raise)
        ):
            observation["requires_exception"] = attempt.handlers[0].type.id
            return observation
        return None
    if statements and isinstance(statements[0], ast.Assign) and statements[0].value is call:
        if [ast.unparse(target) for target in statements[0].targets] != ["result"]:
            return None
        statements = statements[1:]
        subject = "result"
    else:
        subject = ast.unparse(call)
    for statement in statements:
        if not isinstance(statement, ast.Assert) or not isinstance(statement.test, ast.Compare):
            return None
        comparison = statement.test
        if len(comparison.ops) != 1:
            return None
        op, left = comparison.ops[0], ast.unparse(comparison.left)
        if isinstance(op, ast.Eq) and left == subject:
            observation["asserts_return_value"] = True
            observation["expected_value_expression"] = ast.unparse(comparison.comparators[0])
        elif isinstance(op, ast.Is) and left == "type(result)" and subject == "result":
            observation["requires_result_type"] = ast.unparse(comparison.comparators[0])
        else:
            return None
    return observation if "asserts_return_value" in observation or "requires_result_type" in observation else None


def require_expected_exception(body: str) -> str:
    """Complete the usual try/except template when its success path is missing."""
    statements = ast.parse(body).body
    if not statements or not all(isinstance(node, (ast.Import, ast.ImportFrom)) for node in statements[:-1]):
        return body
    attempt = statements[-1]
    if (
        not isinstance(attempt, ast.Try) or attempt.orelse or attempt.finalbody or len(attempt.handlers) != 1
        or len(attempt.body) != 1 or not isinstance(attempt.body[0], ast.Expr)
        or not isinstance(attempt.body[0].value, ast.Call)
    ):
        return body
    handler = attempt.handlers[0]
    if not isinstance(handler.type, ast.Name) or len(handler.body) != 1:
        return body
    success = handler.body[0]
    if isinstance(success, ast.Assert) and isinstance(success.test, ast.Constant) and success.test.value is True:
        return body + "\nelse:\n    raise AssertionError('Expected exception was not raised')"
    return body


def python_stub(node: ast.FunctionDef) -> bool:
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if node.decorator_list or len(body) != 1 or not isinstance(body[0], ast.Raise):
        return False
    raised = body[0].exc
    error = raised.func if isinstance(raised, ast.Call) else raised
    return isinstance(error, ast.Name) and error.id == "NotImplementedError"


def python_stub_defaults(sources: dict[str, str], targets: list[str], requirements: dict[str, str]) -> dict | None:
    """For an unimplemented API only promise defaults explicitly shared with the public signature."""
    binding = python_test_binding(sources, targets)
    if not binding or len(sources) != 1 or not python_stub(binding[1]):
        return None
    module, node = binding
    symbol = node.name
    signature = f"{symbol}({ast.unparse(node.args)})"
    declaration = r"(?i)\b(?:def|implement|define|function|signature|функци[яию]|реализуй(?:те)?|сигнатур[ауые])\s*:?\s*`?"
    quote = next((q for q in requirements.values() if re.search(declaration + re.escape(signature), q)), None)
    if not quote or "NotImplementedError" in quote:
        return None
    args = node.args
    positional = args.posonlyargs + args.args
    defaults = [*zip(positional[len(positional) - len(args.defaults):], args.defaults),
                *zip(args.kwonlyargs, args.kw_defaults)]
    values = {a.arg: v.value for a, v in defaults
              if isinstance(v, ast.Constant) and type(v.value) in {int, bool, str, float, type(None)}
              and (not isinstance(v.value, float) or isfinite(v.value))}
    if not values:
        return None
    lines = ["from inspect import signature", python_import(module, symbol, "_subject"),
             "_params = signature(_subject).parameters"]
    for key, value in values.items():
        lines += [f"assert {key!r} in _params", f"_value = _params[{key!r}].default",
                  f"assert type(_value) is type({value!r}) and _value == {value!r}"]
    return {"id": "preserve_public_defaults", "requirements": [quote],
            "criterion": f"Сохранить значения по умолчанию {values!r} в {signature}.", "code": "\n".join(lines)}


def python_default_check(instruction: str, requirement: str | None, sources: dict[str, str]) -> tuple[str, str] | None:
    """Check an explicitly declared default against the actual callable."""
    if requirement is not None and not re.search(r"\bdefault\b|not specified|по умолчанию", requirement, re.I):
        return None
    matches = []
    for path, excerpt in sources.items():
        file = PurePosixPath(path)
        module = file.with_suffix("").parts
        if file.suffix != ".py" or not all(part.isidentifier() for part in module):
            continue
        try:
            tree = ast.parse(excerpt)
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if requirement is not None and not re.search(rf"\b{re.escape(node.name)}\b", requirement):
                continue
            args = node.args.posonlyargs + node.args.args
            defaults = list(zip(args[len(args) - len(node.args.defaults):], node.args.defaults))
            defaults.extend(zip(node.args.kwonlyargs, node.args.kw_defaults))
            for arg, value in defaults:
                if not isinstance(value, ast.Constant) or type(value.value) not in {str, int, bool, float, type(None)}:
                    continue
                signature_text = rf"\b{re.escape(node.name)}\([^\n)]*\b{re.escape(arg.arg)}\s*=\s*{re.escape(ast.unparse(value))}\s*[,)]"
                if requirement is None:
                    declaration = r"(?im)^\s*(?:def\s+|(?:implement|define|реализуй(?:те)?)\s+"
                    declaration += r"(?:(?:the\s+)?(?:function|функцию)\s+)?)`?"
                    signature_text = declaration + signature_text
                if re.search(signature_text, instruction):
                    matches.append((".".join(module), node.name, arg.arg, value.value))
    if len(matches) != 1:
        return None
    module, function, argument, expected = matches[0]
    criterion = f"Публичная сигнатура {function} сохраняет значение {argument}={expected!r}."
    body = (
        "from importlib import import_module\nfrom inspect import signature\n"
        f"subject = getattr(import_module({module!r}), {function!r})\n"
        f"actual = signature(subject).parameters[{argument!r}].default\n"
        f"expected = {expected!r}\n"
        "assert type(actual) is type(expected) and actual == expected"
    )
    return criterion, body


def literal_call_expectation(code: str) -> tuple[tuple, object] | None:
    """Recognize one direct call with a literal expected value and no setup."""
    statements = python_check_statements(code)
    if len(statements) != 2:
        return None
    imported, assertion = statements
    if (
        not isinstance(imported, ast.ImportFrom) or len(imported.names) != 1
        or not isinstance(assertion, ast.Assert) or not isinstance(assertion.test, ast.Compare)
    ):
        return None
    comparison = assertion.test
    if len(comparison.ops) != 1 or not isinstance(comparison.ops[0], ast.Eq):
        return None
    alias = imported.names[0]
    call, expected = comparison.left, comparison.comparators[0]
    if (
        not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
        or call.func.id != (alias.asname or alias.name) or not isinstance(expected, ast.Constant)
        or any(item.arg is None for item in call.keywords)
    ):
        return None
    try:
        arguments = tuple(repr(ast.literal_eval(arg)) for arg in call.args)
        keywords = tuple((item.arg, repr(ast.literal_eval(item.value))) for item in call.keywords)
    except (ValueError, TypeError):
        return None
    return (imported.level, imported.module, alias.name, arguments, keywords), expected.value


def compares_fresh_literal(expr: ast.AST) -> bool:
    if not isinstance(expr, ast.Compare):
        return False
    mutable = (ast.List, ast.Dict, ast.Set)
    for left, op, right in zip((expr.left, *expr.comparators), expr.ops, expr.comparators):
        if isinstance(op, (ast.Is, ast.IsNot)) and (isinstance(left, mutable) or isinstance(right, mutable)):
            return True
        if any(isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "id"
               and len(v.args) == 1 and isinstance(v.args[0], mutable) for v in (left, right)):
            return True
    return False


def retain_identity_input(body: str, symbol: str) -> str:
    """Keep the one literal object when a direct identity test accidentally rebuilds it."""
    tree = ast.parse(body)
    reserved = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    statements = []
    for stmt in tree.body:
        test = stmt.test if isinstance(stmt, ast.Assert) else None
        if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Is, ast.IsNot))
                and isinstance(test.left, ast.Call) and isinstance(test.left.func, ast.Name)
                and test.left.func.id == symbol and isinstance(test.comparators[0], (ast.List, ast.Set, ast.Dict))):
            value = test.comparators[0]
            call = test.left
            matches = [arg for arg in [*call.args, *(k.value for k in call.keywords)] if ast.dump(arg) == ast.dump(value)]
            if len(matches) == 1:
                try:
                    ast.literal_eval(value)
                except (TypeError, ValueError):
                    pass
                else:
                    name = "_original_input"
                    while name in reserved:
                        name += "_"
                    reserved.add(name)
                    statements.append(ast.parse(f"{name} = {ast.unparse(value)}").body[0])
                    ref = ast.Name(id=name, ctx=ast.Load())
                    call.args = [ref if arg is matches[0] else arg for arg in call.args]
                    for keyword_arg in call.keywords:
                        if keyword_arg.value is matches[0]:
                            keyword_arg.value = ref
                    test.comparators[0] = ref
        statements.append(stmt)
    if len(statements) == len(tree.body):
        return body
    tree.body = statements
    return ast.unparse(tree)


def inline_failure_guard(node: ast.Try) -> bool:
    """A failure raised inside try must escape the expected exception handler."""
    if len(node.body) < 2 or len(node.handlers) != 1:
        return False
    caught = node.handlers[0].type
    if not isinstance(caught, (ast.Name, ast.Attribute)):
        return False
    return ast.unparse(caught).split(".")[-1] not in {"AssertionError", "Exception", "BaseException"}


def python_assertions(tree: ast.Module) -> list[ast.Assert | ast.Raise]:
    """Use the same reachable evidence for script admission and line citations."""
    functions = {s.name: s for s in tree.body if isinstance(s, ast.FunctionDef)}
    deferred = set(functions)
    for stmt in tree.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if isinstance(stmt.value, (ast.Lambda, ast.GeneratorExp)):
                deferred.update(t.id for t in targets if isinstance(t, ast.Name))

    def vacuous(expr):
        if isinstance(expr, ast.Constant):
            return bool(expr.value)
        if isinstance(expr, (ast.Lambda, ast.GeneratorExp)) or isinstance(expr, ast.Name) and expr.id in deferred:
            return True
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            return any(not isinstance(elt, ast.Starred) for elt in expr.elts)
        if isinstance(expr, ast.Dict):
            return any(key is not None for key in expr.keys)
        if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
            return any(vacuous(value) for value in expr.values)
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "bool" and expr.args:
            return vacuous(expr.args[0])
        if compares_fresh_literal(expr):
            return True
        if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], (ast.Eq, ast.Is)):
            return (ast.dump(expr.left) == ast.dump(expr.comparators[0])
                    and not any(isinstance(n, ast.Call) for n in ast.walk(expr.left))) or all(
                isinstance(value, ast.Constant) for value in (expr.left, *expr.comparators)
            )
        return False

    def block(statements):
        for stmt in statements:
            yield stmt
            if isinstance(stmt, (ast.Raise, ast.Return, ast.Break, ast.Continue)):
                break

    pending = list(block(tree.body))
    sites = []
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.GeneratorExp)):
            continue
        if isinstance(node, (ast.If, ast.While)) and isinstance(node.test, ast.Constant):
            pending.extend(block(node.body if node.test.value else node.orelse))
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
            pending.extend(block(functions.pop(node.func.id).body))
        if isinstance(node, ast.Assert) and not vacuous(node.test):
            sites.append(node)
        elif isinstance(node, ast.Raise):
            error = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(error, ast.Name) and error.id == "AssertionError":
                sites.append(node)
        for _, field in ast.iter_fields(node):
            if isinstance(field, ast.AST):
                pending.append(field)
            elif isinstance(field, list):
                pending.extend(block(item for item in field if isinstance(item, ast.AST)))
    return sites


def fixture_recorders(setup: list[ast.stmt], call: ast.Call) -> set[str]:
    """Find event logs written by fixture helpers supplied as arguments."""
    definitions = {}
    for stmt in setup:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef)):
            definitions[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign):
            definitions.update({t.id: stmt.value for t in stmt.targets if isinstance(t, ast.Name)})
    helpers = []
    pending = [*call.args, *(k.value for k in call.keywords)]
    while pending:
        expr = pending.pop()
        if isinstance(expr, (ast.ClassDef, ast.FunctionDef, ast.Lambda)):
            helpers.append(expr)
        for node in ast.walk(expr):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in definitions:
                pending.append(definitions.pop(node.id))
    return {
        node.func.value.id for helper in helpers for node in ast.walk(helper)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append" and isinstance(node.func.value, ast.Name)
    }


def observes_python_subject(tree: ast.Module, modules: set[str], filenames: set[str], invalid: set[str]) -> bool:
    """Track imported names and computed values into an actual assertion."""
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(
                alias.asname or alias.name.split(".", 1)[0] for alias in node.names
                if alias.name.rsplit(".", 1)[-1] in modules and alias.name not in invalid
            )
        elif (isinstance(node, ast.ImportFrom) and node.module not in invalid
              and (node.module or "").rsplit(".", 1)[-1] in modules):
            imported.update(alias.asname or alias.name for alias in node.names)
    functions = {item.name: item for item in tree.body if isinstance(item, ast.FunctionDef)}
    sites = set(python_assertions(tree))

    def observes(expression: ast.AST | None, live: set[str]) -> bool:
        if expression is None:
            return False
        return any(
            isinstance(part, ast.Name) and isinstance(part.ctx, ast.Load) and part.id in live
            or isinstance(part, ast.Constant) and isinstance(part.value, str) and PurePosixPath(part.value).name in filenames
            for part in ast.walk(expression)
        )

    def statements(block, bindings, conditional=False, invoked=frozenset()):
        live = set(bindings)
        for index, node in enumerate(block):
            if isinstance(node, ast.Assert) and node in sites and (observes(node.test, live) or conditional):
                return True
            if isinstance(node, ast.Raise) and node in sites and conditional:
                exception = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                if isinstance(exception, ast.Name) and exception.id == "AssertionError":
                    return True
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)) and isinstance(node.value, ast.Call):
                # Mutating APIs can have no meaningful return value. A later
                # assertion can observe an argument passed to the actual subject.
                call = node.value
                if observes(call.func, live):
                    live.update(arg.id for arg in [*call.args, *(k.value for k in call.keywords)]
                                if isinstance(arg, ast.Name))
                    live.update(fixture_recorders(block[:index], call))
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                assigned = {part.id for target in targets for part in ast.walk(target)
                            if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}
                if observes(node.value, live):
                    live.update(assigned)
                else:
                    live.difference_update(assigned)
            elif isinstance(node, ast.If):
                if isinstance(node.test, ast.Constant):
                    if statements(node.body if node.test.value else node.orelse, live, conditional, invoked):
                        return True
                    continue
                dependent = conditional or observes(node.test, live)
                if statements(node.body, live, dependent, invoked) or statements(node.orelse, live, dependent, invoked):
                    return True
            elif isinstance(node, ast.Try):
                dependent = conditional or any(
                    observes(part.value, live) for part in node.body if isinstance(part, (ast.Expr, ast.Assign, ast.AnnAssign))
                )
                # The failure guard may follow the call inside try.
                guard = node.body[-1]
                if (guard in sites and inline_failure_guard(node) and isinstance(node.body[-2], (ast.Expr, ast.Assign))
                        and isinstance(node.body[-2].value, ast.Call) and observes(node.body[-2].value.func, live)
                        and (isinstance(guard, ast.Raise) or isinstance(guard.test, ast.Constant)
                             and not guard.test.value)):
                    return True
                if statements(node.body, live, conditional, invoked) or statements(node.orelse, live, dependent, invoked):
                    return True
                if any(statements(handler.body, live, dependent, invoked) for handler in node.handlers):
                    return True
            elif isinstance(node, ast.For):
                loop = live.copy()
                if observes(node.iter, live):
                    loop.update(part.id for part in ast.walk(node.target) if isinstance(part, ast.Name))
                if statements(node.body, loop, conditional, invoked):
                    return True
            elif isinstance(node, (ast.With, ast.While)) and statements(node.body, live, conditional, invoked):
                return True
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                helper = node.value.func.id
                if helper in functions and helper not in invoked:
                    if statements(functions[helper].body, live, conditional, invoked | {helper}):
                        return True
        return False

    return statements(tree.body, imported)


def validate_python_assertion(
    body: str, name: str, sources: dict[str, str] | None = None, targets: list[str] | None = None,
    *, reject_stub_error: bool = False,
) -> None:
    tree = ast.parse(body)
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.Assert):
            continue
        if any(compares_fresh_literal(expr) for expr in ast.walk(stmt.test)):
            raise CaseError("для проверки тождества сравни с переданным объектом, а не с новым литералом")
    tested_symbols = set()
    for path, excerpt in (sources or {}).items():
        if PurePosixPath(path).suffix == ".py":
            tested_symbols.update(re.findall(r"(?m)^(?:async +def|def|class)\s+(\w+)\s*[(\[:]", excerpt))
    if any(isinstance(node, definitions) and node.name in tested_symbols for node in ast.walk(tree)):
        raise PythonBindingError("проверка подменяет функцию или класс проверяемого решения")
    if reject_stub_error:
        for handler in ast.walk(tree):
            if (isinstance(handler, ast.ExceptHandler) and isinstance(handler.type, ast.Name)
                    and handler.type.id == "NotImplementedError" and not any(
                        isinstance(stmt, ast.Raise) or isinstance(stmt, ast.Assert)
                        and isinstance(stmt.test, ast.Constant) and not stmt.test.value
                        for stmt in handler.body
                    )):
                raise CaseError("не засчитывай исключение заглушки как успех проверки")
    artifacts = set(sources or {}) | set(targets or ())
    if artifacts:
        filenames = {PurePosixPath(path).name for path in artifacts}
        modules = {PurePosixPath(path).stem for path in artifacts if path.endswith(".py")}
        # A matching leaf alone cannot justify a fabricated package. A project
        # can expose a shorter import root (src layouts), never an invented one.
        paths = {PurePosixPath(path).with_suffix("").parts for path in artifacts if path.endswith(".py")}
        invalid = set()
        references = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                for dotted in names:
                    if dotted and "." in dotted and dotted.rsplit(".", 1)[-1] in modules:
                        parts = tuple(dotted.split("."))
                        if not any(path[-len(parts):] == parts for path in paths):
                            invalid.add(dotted)
                for alias in node.names:
                    references.add(alias.name.rsplit(".", 1)[-1])
                if isinstance(node, ast.ImportFrom) and node.module:
                    references.add(node.module.rsplit(".", 1)[-1])
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                references.add(PurePosixPath(node.value).name)
        if not references & (modules | filenames):
            raise PythonBindingError("проверка не обращается к файлам или модулям кейса")
        if not observes_python_subject(tree, modules, filenames, invalid):
            if invalid:
                raise PythonBindingError(f"путь импорта {', '.join(sorted(invalid))} не совпадает с путём модуля в проекте")
            raise PythonBindingError("утверждение не использует результат модуля или файла кейса")
    elif not python_assertions(tree):
        raise CaseError("в проверке нет исполняемого содержательного утверждения")
    compile(tree, name, "exec")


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
                } catch (AssertionError failed) {
                    System.err.println(failed.getMessage());
                    System.exit(3);
                }
                System.out.println(args[0]);
            }
        }
    """)
    return wrapping.replace("NAME", name).replace("BODY", indent(body, " " * 8)), f"checker = {name!r}\n" + JAVA_DRIVER


def javascript_project_imports(body: str, paths: set[str]) -> str:
    """Resolve test imports of known files relative to the project root."""
    pattern = re.compile(r"""(?m)^([ \t]*import(?:[ \t]+[^;\n]+?[ \t]+from)?[ \t]+)(['"])(\./[^'"\r\n]+)\2""")

    def absolute(match: re.Match) -> str:
        name = match[3][2:]
        if name in paths:
            return f"{match[1]}{match[2]}/app/{name}{match[2]}"
        return match[0]

    return pattern.sub(absolute, body)


def javascript_check(identifier: str) -> str:
    module_url = f"file:///tests/javascript/{identifier}.mjs"
    driver = """
try {
  await import(CHECK_MODULE);
  console.log(CHECK_RESULT + " passed");
} catch (error) {
  const assertion = error?.code === "ERR_ASSERTION";
  console.error(error?.stack ?? String(error));
  console.log(CHECK_RESULT + (assertion ? " failed" : " error"));
}
"""
    return f"module_url = {module_url!r}\ndriver = {driver!r}\n" + dedent("""\
        import json
        import secrets
        import subprocess

        nonce = secrets.token_hex(16)
        source = driver.replace("CHECK_MODULE", json.dumps(module_url)).replace("CHECK_RESULT", json.dumps(nonce))
        try:
            result = subprocess.run(
                ["/usr/local/bin/node", "--input-type=module", "--eval", source],
                capture_output=True, text=True, errors="replace", timeout=10,
            )
        except subprocess.TimeoutExpired:
            raise OSError("JavaScript check timed out") from None
        lines = result.stdout.splitlines()
        outcome = lines[-1] if lines and not result.returncode else ""
        if outcome == nonce + " failed":
            raise AssertionError("JavaScript assertion failed: " + result.stderr.strip()[-1000:])
        if outcome != nonce + " passed":
            raise OSError("JavaScript check did not complete: " + result.stderr.strip()[-1000:])
    """)


def artifact_guard(targets: list[PurePosixPath]) -> str:
    paths = [str(PurePosixPath("/app") / path) for path in targets]
    return (
        "from pathlib import Path as _BkasPath\n"
        f"for _bkas_artifact in {paths!r}:\n"
        "    assert _BkasPath(_bkas_artifact).is_file(), 'Required artifact missing: ' + _bkas_artifact\n"
    )


REVIEW_LENGTH_OPERATIONS = {"length", "min_length", "max_length"}
MAX_REVIEW_FINDINGS = 16
MAX_REVIEW_PHRASE_GROUPS = 8
MAX_REVIEW_PHRASES = 6
REVIEW_OPERATIONS = [
    "equals", "length", "min_length", "max_length", "type", "contains", "item_includes",
    "all_items_keys", "all_items_values_in", "distinct_by", "line_contains_all",
]
ITEM_MATCH_OPERATIONS = {"item_includes", "item_includes_once"}
VALUE_SET_OPERATIONS = {"all_items_values_in", "all_items_values_in_casefold"}
ARRAY_RECORD_OPERATIONS = ITEM_MATCH_OPERATIONS | VALUE_SET_OPERATIONS | {"all_items_keys", "distinct_by"}
SERIALIZED_REVIEW_OPERATIONS = [
    "json_schema",
    *REVIEW_OPERATIONS, "item_includes_once", "all_items_values_in_casefold",
    "record_matches", "record_matches_once", "record_text", "source_records", "source_fragments",
]
REVIEW_VALUE_KIND = {"type": "string", "enum": ["string", "integer", "number", "boolean", "null"]}
REVIEW_FIELDS = {"type": "array", "items": record(
    key=STRING, value=STRING, kind=REVIEW_VALUE_KIND,
)}
REVIEW_CONDITION_SCHEMA = record(
    pointer=STRING, op={"type": "string", "enum": REVIEW_OPERATIONS}, value=STRING, fields=REVIEW_FIELDS,
)
REVIEW_VALUES_BINDING = record(
    pointer=STRING, field=STRING,
    comparison={"type": "string", "enum": ["exact", "case_insensitive"]},
)
REVIEW_VALUES_SCHEMA = record(
    **REVIEW_VALUES_BINDING["properties"],
    allowed={"type": "array", "items": record(kind=REVIEW_VALUE_KIND, value=STRING)},
)
LEGACY_REVIEW_SCHEMA = record(assertions={
    "type": "array",
    "items": record(
        path=STRINGS, op={"type": "string", "enum": SERIALIZED_REVIEW_OPERATIONS}, expected_json=STRING,
    ),
})
REVIEW_SCHEMA = record(assertions={
    "type": "array",
    "items": record(
        path=STRINGS, op={"type": "string", "enum": SERIALIZED_REVIEW_OPERATIONS}, expected_json=STRING,
        fields=REVIEW_FIELDS,
    ),
})
REVIEW_TYPES = {"object", "array", "string", "number", "integer", "boolean"}
ALTERNATIVES = re.compile(
    r"\b(?:one of|allowed values|permitted values|belongs? to (?:the )?set|"
    r"одн\w* из допустим\w*|допустим\w* значени\w*|принадлеж\w* множеству)\b"
    r"[^{}()\[\]\n]{0,100}(?:\{([^{}]+)\}|\(([^()]+)\)|\[([^\[\]]+)\])",
    re.I,
)
ALL_REVIEW_RECORDS = re.compile(
    r"\b(?:all|each|every|все значения|кажд\w* запис\w*|в каждой запис\w*)\b", re.I,
)


def explicit_review_alternatives(criterion: str) -> list | None:
    if not ALL_REVIEW_RECORDS.search(criterion):
        return None
    matches = list(ALTERNATIVES.finditer(criterion))
    if len(matches) != 1:
        return None
    declaration = next(group for group in matches[0].groups() if group is not None)
    try:
        values = json.loads(f"[{declaration}]")
    except ValueError:
        values = [part.strip().strip("`") for part in declaration.split(",")]
        if not all(
            re.fullmatch(r"[^\W\d][\w.-]*", part) and part not in {"true", "false", "null"}
            for part in values
        ):
            return None
    if len(values) < 2 or not all(review_scalar(value) for value in values):
        return None
    return values


def review_scalar(value: object) -> bool:
    return value is None or type(value) in (str, int, bool) or (type(value) is float and isfinite(value))


def review_values_condition(raw: dict, declared: list | None, documents: dict[str, str]) -> dict:
    values = declared if declared is not None else [
        review_typed_value(option["kind"], option["value"]) for option in raw["allowed"]
    ]
    for value in values:
        literal = value if isinstance(value, str) else json.dumps(value)
        if not any(re.search(rf"(?<!\w){re.escape(literal)}(?!\w)", text) for text in documents.values()):
            raise CaseError("допустимое значение отсутствует в публичных материалах задачи")
    operation = "all_items_values_in"
    if raw["comparison"] == "case_insensitive":
        operation = "all_items_values_in_casefold"
    return review_condition({
        "pointer": raw["pointer"], "op": operation,
        "value": json.dumps({raw["field"]: values}, ensure_ascii=False), "fields": [],
    })


def review_values_requested(raw: dict) -> bool:
    if raw["op"] in VALUE_SET_OPERATIONS:
        try:
            review_assertions(review_condition(raw))
        except CaseError:
            return True
    fields = raw["fields"]
    return (
        raw["op"] == "all_items_keys" and len(fields) >= 2
        and len({field["key"] for field in fields}) == 1
        and all(field["value"].strip() for field in fields)
    )


def declared_report_arrays(instruction: str) -> list[str]:
    declarations = (
        r"\b(?:a|an|the)\s+[`\x22\x27]?([a-z_]\w*)[`\x22\x27]?\s+(?:array|list)\b",
        r"\bмассив\s+[`\x22\x27]?([a-z_]\w*)[`\x22\x27]?",
    )
    return sorted({f"/{key}" for pattern in declarations for key in re.findall(pattern, instruction, re.I)})


def single_report_record(instruction: str) -> tuple[str, set[str]] | None:
    arrays = declared_report_arrays(instruction)
    if len(arrays) != 1 or not re.search(
        r"\b(?:include|provide|return|add|report|write)\s+(?:exactly\s+)?one\s+"
        r"(?:item|entry|record)\s+(?:for each|per)\b"
        r"|\bпо\s+одн(?:ой записи|ому элементу)\s+(?:для|на)\s+кажд", instruction, re.I,
    ):
        return None
    declaration = re.search(
        r"\b(?:each|every)\s+(?:item|entry|record|object)\s+"
        r"(?:has|contains|must\s+(?:have|contain))\s+(?:the\s+)?(?:keys|fields)\s*:?\s*([^.;]+)"
        r"|\bкажд\w+\s+(?:запись|элемент|объект)\s+(?:содержит|имеет)\s+(?:ключи|поля)\s*:?\s*([^.;]+)",
        instruction, re.I,
    )
    if declaration is None:
        return None
    names = re.split(r"\s*(?:,|\band\b|\bи\b)\s*", declaration[1] or declaration[2], flags=re.I)
    names = [name.strip().strip('`"\'') for name in names if name.strip()]
    if not names or not all(re.fullmatch(r"[A-Za-z_]\w*", name) for name in names):
        return None
    return arrays[0][1:], set(names)


def review_condition(
    raw: dict, *, report_name: str = "", declared_arrays: list[str] | None = None, array: str | None = None,
) -> dict:
    pointer = raw["pointer"]
    if raw["op"] == "all_items_keys" and any(field["value"] for field in raw["fields"]):
        raise CaseError("all_items_keys проверяет наличие ключей. Используйте item_includes для проверки значений")
    array_check = raw["op"] in ARRAY_RECORD_OPERATIONS | REVIEW_LENGTH_OPERATIONS or (
        raw["op"] == "type" and raw["value"] == "array"
    )
    if array and raw["op"] in ARRAY_RECORD_OPERATIONS and not pointer.startswith(array + "/"):
        pointer = array
    elif (report_name and pointer.lstrip("/") == report_name and array_check
            and declared_arrays and len(declared_arrays) == 1):
        pointer = declared_arrays[0]
    elif re.fullmatch(r"[A-Za-z_]\w*", pointer):
        pointer = "/" + pointer
    if pointer and (not pointer.startswith("/") or re.search(r"~(?![01])", pointer)):
        raise CaseError("у проверки отчёта недопустимый JSON Pointer")
    parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer.split("/")[1:]]
    return {"assertions": [{
        "path": parts, "op": raw["op"], "expected_json": raw["value"], "fields": raw["fields"],
    }]}


def review_spec(path: list[str], op: str, expected) -> dict:
    return {"assertions": [{"path": path, "op": op, "expected": expected}]}


def review_assertions(raw: dict) -> list[tuple[list[str], str, object]]:
    assertions = raw.get("assertions") if isinstance(raw, dict) else None
    if (
        not isinstance(assertions, list) or not raw.keys() <= {"assertions", "source_evidence"}
        or not 1 <= len(assertions) <= 12
    ):
        raise CaseError("ожидались проверяемые условия на отчёт")
    result = []
    for assertion in assertions:
        if not isinstance(assertion, dict):
            raise CaseError("условие проверки отчёта должно быть объектом")
        if "expected" in assertion:
            check_schema({"path": assertion.get("path"), "op": assertion.get("op")}, record(
                path=STRINGS, op={"type": "string", "enum": SERIALIZED_REVIEW_OPERATIONS},
            ))
            if assertion.keys() != {"path", "op", "expected"}:
                raise CaseError("у типизированного условия отчёта лишние поля")
        else:
            legacy = REVIEW_SCHEMA if "fields" in assertion else LEGACY_REVIEW_SCHEMA
            check_schema(assertion, legacy["properties"]["assertions"]["items"])
        path, op = assertion["path"], assertion["op"]
        if "expected" in assertion:
            expected = assertion["expected"]
        elif fields := assertion.get("fields"):
            expected = review_field_values(op, fields)
        else:
            encoded = assertion["expected_json"]
            try:
                expected = json.loads(encoded)
            except ValueError:
                if op not in {"type", "equals", "contains"}:
                    raise CaseError("ожидаемое значение проверки отчёта должно быть JSON") from None
                expected = encoded
        if op == "type" and (not isinstance(expected, str) or expected not in REVIEW_TYPES):
            raise CaseError("неподдерживаемый тип проверки отчёта")
        if op == "json_schema":
            if path:
                raise CaseError("JSON Schema проверяет отчёт целиком")
            validate_supported_schema(expected)
        if op in REVIEW_LENGTH_OPERATIONS and (type(expected) is not int or expected < 0):
            raise CaseError("ожидаемая длина должна быть неотрицательным целым числом")
        if op in ITEM_MATCH_OPERATIONS and (not isinstance(expected, dict) or not expected):
            raise CaseError("для item_includes ожидается непустой объект")
        if op == "record_text":
            validate_text_lengths(expected)
        if op in {"record_matches", "record_matches_once"}:
            validate_record_matches(expected)
        if op == "source_records":
            validate_source_records(expected)
        if op == "source_fragments":
            if path or not isinstance(expected, dict) or expected.keys() != {"names", "phrases"}:
                raise CaseError("проверка фрагмента относится к тексту отчёта")
            names = expected["names"]
            if not isinstance(names, list) or not names or any(not isinstance(name, str) or not review_words(name)
                                                                  for name in names):
                raise CaseError("проверка фрагмента требует имён из исходника")
            validate_phrase_groups(expected["phrases"])
        if op == "line_contains_all" and (
            path or not isinstance(expected, list) or len(expected) < 2
            or any(not isinstance(term, str) or not term.strip() or "\n" in term for term in expected)
            or len(set(expected)) != len(expected)
        ):
            raise CaseError("line_contains_all требует двух или более разных фрагментов одной строки")
        if op in {"all_items_keys", "distinct_by"} and (
            not isinstance(expected, list) or not expected or any(not isinstance(key, str) or not key for key in expected)
        ):
            raise CaseError(f"{op} требует список полей")
        if op in VALUE_SET_OPERATIONS and (
            not isinstance(expected, dict) or not expected or any(
                not key.strip() or not isinstance(items, list) or not items
                or any(not review_scalar(item) for item in items)
                for key, items in expected.items()
            )
        ):
            raise CaseError("all_items_values_in требует объект со списками допустимых значений")
        if op == "all_items_values_in_casefold" and any(
            not isinstance(item, str) for items in expected.values() for item in items
        ):
            raise CaseError("сравнение без учёта регистра применимо только к строкам")
        result.append((path, op, expected))
    return result


def validate_text_lengths(expected: object) -> None:
    if not isinstance(expected, dict) or not expected or any(
        not field.strip() or type(minimum) is not int or minimum < 1 for field, minimum in expected.items()
    ):
        raise CaseError("проверка текста требует имен полей и положительных минимальных длин")


def validate_record_matches(expected: object) -> None:
    if not isinstance(expected, dict) or expected.keys() != {"values", "ignore_case", "text"}:
        raise CaseError("для записи нужны значения, режим сравнения и ограничения текста")
    values, ignore_case, text = expected["values"], expected["ignore_case"], expected["text"]
    if (
        not isinstance(values, dict) or not values
        or any(not key.strip() or not review_scalar(value) for key, value in values.items())
        or not isinstance(ignore_case, list)
        or any(not isinstance(key, str) or not isinstance(values.get(key), str) for key in ignore_case)
        or not isinstance(text, dict)
    ):
        raise CaseError("невалидное сравнение записи отчёта")
    if text:
        validate_text_lengths(text)


def review_typed_value(kind: str, value: str) -> object:
    if kind == "string":
        return value
    kinds = {"integer": (int,), "number": (int, float), "boolean": (bool,), "null": (type(None),)}
    try:
        decoded = json.loads(value)
    except ValueError:
        raise CaseError("значение поля не соответствует типу проверки отчёта") from None
    if type(decoded) not in kinds[kind] or not review_scalar(decoded):
        raise CaseError("значение поля не соответствует типу проверки отчёта")
    return decoded


def review_field_values(operation: str, fields: list[dict]) -> object:
    values = {}
    if operation not in ITEM_MATCH_OPERATIONS | {"all_items_keys"}:
        raise CaseError("список fields предназначен для проверки записей отчёта")
    for field in fields:
        key, value, kind = field["key"], field["value"], field["kind"]
        if not key.strip() or key in values:
            raise CaseError("пустое или повторяющееся поле проверки отчёта")
        values[key] = review_typed_value(kind, value) if operation in ITEM_MATCH_OPERATIONS else value
    return list(values) if operation == "all_items_keys" else values


def review_words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", text.casefold()))


def validate_source_records(expected: object) -> None:
    if not isinstance(expected, dict) or expected.keys() != {"minimum", "findings"}:
        raise CaseError("нужны проверяемые замечания и порог")
    minimum, findings = expected["minimum"], expected["findings"]
    if not isinstance(findings, list) or type(minimum) is not int or not 1 <= minimum <= len(findings) <= MAX_REVIEW_FINDINGS:
        raise CaseError("порог замечаний должен быть положительным и не больше размера набора")
    seen = set()
    for finding in findings:
        if not isinstance(finding, dict) or finding.keys() != {
            "values", "choices", "text_fields", "phrases", "ignore_case", "text",
        }:
            raise CaseError("невалидное условие для замечания")
        values, choices, text_fields, phrases = (finding[key] for key in ("values", "choices", "text_fields", "phrases"))
        if (
            not isinstance(values, dict) or not values or any(not isinstance(value, str) for value in values.values())
            or not isinstance(choices, dict) or any(
                not isinstance(items, list) or not items or any(not isinstance(item, str) for item in items)
                for items in choices.values()
            )
            or not isinstance(finding["ignore_case"], list) or not set(finding["ignore_case"]) <= (values.keys() | choices.keys())
            or not isinstance(text_fields, list) or any(not isinstance(key, str) or not key for key in text_fields)
            or not isinstance(finding["text"], dict) or not finding["text"].keys() <= set(text_fields)
            or not isinstance(phrases, list) or len(phrases) > MAX_REVIEW_PHRASE_GROUPS or bool(text_fields) != bool(phrases)
        ):
            raise CaseError("невалидные поля и текстовые признаки замечания")
        if finding["text"]:
            validate_text_lengths(finding["text"])
        validate_phrase_groups(phrases)
        signature = json.dumps([
            sorted(values.items()), sorted((key, sorted(choices[key])) for key in choices),
            sorted(text_fields), sorted(sorted(review_words(term) for term in group) for group in phrases),
        ], ensure_ascii=False)
        if signature in seen:
            raise CaseError("повторяющееся замечание нельзя учитывать дважды")
        seen.add(signature)


def validate_phrase_groups(phrases: list) -> None:
    if not isinstance(phrases, list) or len(phrases) > MAX_REVIEW_PHRASE_GROUPS:
        raise CaseError("некорректный список групп текстовых признаков")
    for group in phrases:
        if (
            not isinstance(group, list) or not 2 <= len(group) <= MAX_REVIEW_PHRASES
            or any(not isinstance(term, str) or not review_words(term) for term in group)
            or len({review_words(term) for term in group}) != len(group)
        ):
            raise CaseError("текстовый признак требует группу из разных слов или фраз")


def review_phrases_match(texts, groups):
    normalized = [" " + " ".join(review_words(value)) + " " for value in texts]

    def found(phrase):
        term = " " + " ".join(review_words(phrase)) + " "
        return any(term in text for text in normalized)

    return any(all(found(phrase) for phrase in group) for group in groups)


def source_fragments_match(report, expected):
    paragraphs = re.split(r"\n\s*\n|\n(?=[ \t]*(?:[-*+]|\d+[.)])\s)", report)
    return any(
        review_phrases_match([paragraph], [expected["names"]]) and (
            not expected["phrases"] or review_phrases_match([paragraph], expected["phrases"])
        ) for paragraph in paragraphs
    )


def source_records_match(entries, expected):
    def matches(entry, finding):
        if not isinstance(entry, dict):
            return False
        folded = finding["ignore_case"]
        if not all(matching_value(entry, key, value, folded) for key, value in finding["values"].items()):
            return False
        if not all(any(matching_value(entry, key, value, folded) for value in allowed)
                   for key, allowed in finding["choices"].items()):
            return False
        if not finding["phrases"]:
            return True
        if not matching_text(entry, finding["text"]):
            return False
        fields = [entry.get(key) for key in finding["text_fields"]]
        if not all(isinstance(value, str) for value in fields):
            return False
        return review_phrases_match(fields, finding["phrases"])

    edges = [[index for index, entry in enumerate(entries) if matches(entry, finding)]
             for finding in expected["findings"]]
    assigned = {}

    def add(finding, visited):
        for index in edges[finding]:
            if index in visited:
                continue
            visited.add(index)
            if index not in assigned or add(assigned[index], visited):
                assigned[index] = finding
                return True
        return False

    count = 0
    for finding in range(len(edges)):
        count += add(finding, set())
        if count >= expected["minimum"]:
            return True
    return False


def review_script(target: PurePosixPath, encoded: str) -> str:
    checks = review_assertions(json.loads(encoded))
    path = str(PurePosixPath("/app") / target)
    lines = ["import json", "from pathlib import Path", f"output = Path({path!r})"]
    if target.suffix.casefold() == ".json":
        lines.append("report = json.loads(output.read_text(encoding='utf-8'))")
    else:
        lines += ["report = output.read_text(encoding='utf-8')"]
    lines.append(f"checks = {checks!r}")
    if any(operation == "json_schema" for _, operation, _ in checks):
        lines.append(schema_source())
    if any(operation in {"source_records", "source_fragments"} for _, operation, _ in checks):
        from inspect import getsource

        lines.extend(("import re", getsource(review_words), getsource(review_phrases_match),
                      getsource(source_records_match), getsource(source_fragments_match)))
    lines.append(dedent("""        kinds = {"object": (dict,), "array": (list,), "string": (str,),
                 "number": (int, float), "integer": (int,), "boolean": (bool,)}
        def matching_text(item, fields):
            return all(isinstance(item.get(key), str) and len(item[key].strip()) >= minimum
                       for key, minimum in fields.items())

        def matching_value(item, key, expected, ignore_case):
            if key not in item or type(item[key]) is not type(expected):
                return False
            if key in ignore_case:
                return item[key].casefold() == expected.casefold()
            return item[key] == expected

        for path, operation, expected in checks:
            value = report
            for part in path:
                if isinstance(value, dict):
                    assert part in value
                    value = value[part]
                else:
                    assert isinstance(value, list) and part.isdecimal() and int(part) < len(value)
                    value = value[int(part)]
            if operation == "json_schema":
                error = report_schema_error(value, expected)
                assert error is None, error
            elif operation == "equals":
                assert type(value) is type(expected) and value == expected
            elif operation in {"length", "min_length", "max_length"}:
                assert isinstance(value, (list, dict, str))
                size = len(value)
                if operation == "length":
                    assert size == expected
                elif operation == "min_length":
                    assert size >= expected
                else:
                    assert size <= expected
            elif operation == "type":
                assert type(value) in kinds[expected]
            elif operation == "contains":
                if isinstance(value, str):
                    assert isinstance(expected, str) and expected in value
                else:
                    assert isinstance(value, (list, dict)) and any(
                        type(item) is type(expected) and item == expected for item in value
                    )
            elif operation in {"item_includes", "item_includes_once"}:
                assert isinstance(value, list)
                count = sum(
                    isinstance(item, dict) and all(key in item and type(item[key]) is type(content) and item[key] == content
                                                  for key, content in expected.items())
                    for item in value
                )
                assert count == 1 if operation == "item_includes_once" else count > 0
            elif operation in {"record_matches", "record_matches_once"}:
                assert isinstance(value, list)
                count = sum(
                    isinstance(item, dict) and matching_text(item, expected["text"]) and all(
                        matching_value(item, key, wanted, expected["ignore_case"])
                        for key, wanted in expected["values"].items()
                    ) for item in value
                )
                assert count == 1 if operation == "record_matches_once" else count > 0
            elif operation == "source_records":
                assert isinstance(value, list) and source_records_match(value, expected)
            elif operation == "source_fragments":
                assert isinstance(value, str) and source_fragments_match(value, expected)
            elif operation == "record_text":
                assert isinstance(value, list) and all(
                    isinstance(item, dict) and matching_text(item, expected) for item in value
                )
            elif operation == "all_items_keys":
                assert isinstance(value, list) and all(
                    isinstance(item, dict) and all(key in item for key in expected) for item in value
                )
            elif operation == "all_items_values_in":
                assert isinstance(value, list) and all(
                    isinstance(item, dict) and all(
                        key in item and any(type(item[key]) is type(option) and item[key] == option for option in options)
                        for key, options in expected.items()
                    ) for item in value
                )
            elif operation == "all_items_values_in_casefold":
                assert isinstance(value, list)
                allowed = {key: {option.casefold() for option in options} for key, options in expected.items()}
                assert all(
                    isinstance(item, dict) and all(
                        isinstance(item.get(key), str) and item[key].casefold() in options
                        for key, options in allowed.items()
                    ) for item in value
                )
            elif operation == "distinct_by":
                assert isinstance(value, list)
                seen = set()
                for item in value:
                    assert isinstance(item, dict) and all(key in item for key in expected)
                    identity = json.dumps([item[key] for key in expected], sort_keys=True)
                    assert identity not in seen
                    seen.add(identity)
            elif operation == "line_contains_all":
                assert isinstance(value, str) and any(all(term in line for term in expected) for line in value.splitlines())
    """))
    return "\n".join(lines) + "\n"
