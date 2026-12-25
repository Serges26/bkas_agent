"""Conservative checks for Python test plans and assertions. Never import project code."""

import ast
from inspect import Parameter, Signature
import operator
import re

from .checks import inline_failure_guard, python_assertions, python_call_observation, python_test_binding
from .inputs import CaseError


class ExampleConflict(CaseError):
    """The proposed input or expectation must change, not just the script."""


def signature(args: ast.arguments) -> Signature:
    """Bind AST nodes as placeholder values, without evaluating defaults or annotations."""
    params = []
    positional = [*args.posonlyargs, *args.args]
    for i, arg in enumerate(positional):
        kind = Parameter.POSITIONAL_ONLY if i < len(args.posonlyargs) else Parameter.POSITIONAL_OR_KEYWORD
        default = None if i >= len(positional) - len(args.defaults) else Parameter.empty
        params.append(Parameter(arg.arg, kind, default=default))
    if args.vararg:
        params.append(Parameter(args.vararg.arg, Parameter.VAR_POSITIONAL))
    for arg, value in zip(args.kwonlyargs, args.kw_defaults):
        params.append(Parameter(arg.arg, Parameter.KEYWORD_ONLY,
                                default=Parameter.empty if value is None else None))
    if args.kwarg:
        params.append(Parameter(args.kwarg.arg, Parameter.VAR_KEYWORD))
    return Signature(params)


def callback_arity(param: ast.arg, instruction: str) -> int | None:
    annotation = param.annotation
    if isinstance(annotation, ast.Subscript) and ast.unparse(annotation.value).split(".")[-1] == "Callable":
        items = annotation.slice
        if isinstance(items, ast.Tuple) and items.elts and isinstance(items.elts[0], ast.List):
            return len(items.elts[0].elts)
    match = re.search(
        rf"\b{re.escape(param.arg)}\b[\x60'\" *:—–=-]+(?:is\s+)?(?:a\s+)?"
        r"(?:функци\w*|callable|callback|function)\s+(?:(?:of|taking|with|от|из)\s+)?"
        r"(одн\w*|двух|двумя|one|two|\d+)\s+(?:аргумент\w*|arguments?|parameters?)\b", instruction, re.I,
    )
    if not match:
        return None
    n = match[1].casefold()
    if n.isdecimal():
        return int(n) if len(n) <= 2 else None
    return 1 if n.startswith(("одн", "one")) else 2


def callback_signature(expr: ast.expr, definitions: dict) -> Signature | None:
    if isinstance(expr, ast.Name):
        expr = definitions.get(expr.id)
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        cls = definitions.get(expr.func.id)
        if isinstance(cls, ast.ClassDef):
            method = next((f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "__call__"), None)
            if method and not method.decorator_list:
                sig = signature(method.args)
                args = list(sig.parameters.values())
                if args and args[0].kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
                    return sig.replace(parameters=args[1:])
    if isinstance(expr, ast.Lambda) or isinstance(expr, ast.FunctionDef) and not expr.decorator_list:
        return signature(expr.args)
    return None


def validate_arguments(call: ast.Call, function: ast.FunctionDef, context: dict, observations, definitions: dict):
    if (function.decorator_list or any(isinstance(arg, ast.Starred) for arg in call.args)
            or any(k.arg is None for k in call.keywords)):
        return
    try:
        bound = signature(function.args).bind(*call.args, **{k.arg: k.value for k in call.keywords})
    except (TypeError, ValueError) as exc:
        if "exception" in observations and not any(
            allowed_types(param.arg, context["check"]["requirements"])
            for param in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)
        ):
            return  # A malformed invocation may itself be the specified negative test.
        raise CaseError(f"вызов не соответствует публичной сигнатуре: {exc}") from exc
    for param in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
        value = bound.arguments.get(param.arg)
        if value is None:
            continue
        if isinstance(value, ast.Name) and isinstance(definitions.get(value.id), ast.expr):
            value = definitions[value.id]
        if "exception" in observations:
            reject_valid_type(param.arg, value, context["check"]["requirements"])
            continue
        arity = callback_arity(param, context["instruction"])
        if arity is not None and (sig := callback_signature(value, definitions)) is not None:
            try:
                sig.bind(*([None] * arity))
            except TypeError as exc:
                raise CaseError(f"переданная функция {param.arg} должна принимать {arity} арг., получено {sig}") from exc


def type_rule(name: str, clauses: list[str]) -> tuple[list[str], str]:
    """Only use explicit, exhaustive type alternatives with an otherwise clause."""
    if len(clauses) != 1:
        return [], ""
    match = re.fullmatch(
        rf"(?:[-*+]|\d+[.)])?\s*{re.escape(name)}\b[\s:—–=-]+(?:(?:must be|должен быть)\s+)?"
        r"([a-zA-Z_]\w*(?:\s+(?:or|или)\s+[a-zA-Z_]\w*)*)\s*[,;]\s*(?:otherwise|иначе)"
        r"\s+(?:raise[s]?\s+)?(\w+(?:Error|Exception))[.!]?",
        clauses[0].replace(chr(96), "").strip(), re.I,
    )
    return (re.split(r"\s+(?:or|или)\s+", match[1], flags=re.I), match[2]) if match else ([], "")


def allowed_types(name: str, clauses: list[str]) -> list[str]:
    return type_rule(name, clauses)[0]


def reject_valid_type(name: str, value: ast.expr, clauses: list[str]) -> None:
    try:
        actual = type(ast.literal_eval(value)).__name__
    except (ValueError, TypeError):
        return
    if actual in allowed_types(name, clauses):
        raise ExampleConflict(f"аргумент {name} имеет разрешённый тип {actual}, выбери вход вне разрешённых типов")


def validate_call(scenario, context: dict, observations, peers: list[dict]) -> None:
    binding = python_test_binding(context["source_excerpts"], context["targets"])
    call = ast.parse(scenario[2], mode="eval").body
    if binding and binding[1].name == scenario[1]:
        validate_arguments(call, binding[1], context, observations, {})
        if set(observations) not in ({"result"}, {"exception"}):
            return
        call.func.id = scenario[1]
        expression = ast.unparse(call)
        for peer in peers:
            if not set(peer["requirements"]).intersection(context["check"]["requirements"]):
                continue
            observed = python_call_observation(peer["code"], direct=True)
            if not observed or observed["call"] != expression:
                continue
            if ("exception" in observations and "requires_exception" in observed
                    or "result" in observations and "asserts_return_value" in observed):
                raise CaseError(f"вызов уже проверен в {peer['id']}, выбери другой вход или наблюдение")


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def constant(expression: str):
    """Fold small literal arithmetic only. Unsupported expressions stay with the reviewer."""
    def fold(node):
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = fold(node.left), fold(node.right)
            if any(type(x) not in (int, float) or abs(x) > 10**30 for x in (a, b)):
                raise ValueError
            return OPS[type(node.op)](a, b)
        return ast.literal_eval(node)

    if len(expression) <= 512:
        try:
            return fold(ast.parse(expression, mode="eval").body)
        except (ValueError, TypeError, SyntaxError, ArithmeticError, RecursionError):
            pass
    return NotImplemented


def identity_sites(context: dict, tree: ast.Module) -> set[str]:
    """Exclude setup, value equality and singleton/type checks from identity evidence."""
    binding = python_test_binding(context["source_excerpts"], context["targets"])
    calls = []
    if binding:
        name = binding[1].name
        names = {name} | {a.asname for stmt in tree.body if isinstance(stmt, ast.ImportFrom)
                          for a in stmt.names if a.name == name and a.asname}
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id in names]
    live = {n.id for call in calls for n in ast.walk(call) if isinstance(n, ast.Name)}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(n, ast.Name) and n.id in live
                                               for n in ast.walk(stmt.value)):
            live.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
    lines = set()
    for site in python_assertions(tree):
        if not isinstance(site, ast.Assert) or calls and all(site.lineno < call.lineno for call in calls):
            continue
        for expr in ast.walk(site.test):
            if not isinstance(expr, ast.Compare):
                continue
            if calls and not any(isinstance(n, ast.Name) and n.id in live for n in ast.walk(expr)):
                continue
            operands = (expr.left, *expr.comparators)
            if (any(isinstance(op, (ast.Is, ast.IsNot)) for op in expr.ops)
                    and not any(isinstance(x, (ast.Constant, ast.List, ast.Dict, ast.Set))
                                or isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "type"
                                for x in operands)
                    or any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "id"
                           for n in ast.walk(expr))):
                lines.add(str(site.lineno))
    return lines


def event_test(expr: ast.expr, *, count: bool) -> bool:
    """Reject common tautologies about the recorder, which is always a list."""
    if isinstance(expr, ast.BoolOp):
        predicate = all if isinstance(expr.op, ast.Or) else any
        return predicate(event_test(value, count=count) for value in expr.values)
    if not any(isinstance(n, ast.Name) and n.id == "events" for n in ast.walk(expr)):
        return False
    if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
        return not count
    left, right = expr.left, expr.comparators[0]
    op = expr.ops[0]
    if ast.dump(left) == ast.dump(right):
        return False
    if isinstance(op, (ast.Is, ast.IsNot)) and any(
        isinstance(v, ast.Constant) and v.value is None for v in (left, right)
    ):
        return False
    for side, bound, at_least in ((left, right, ast.GtE), (right, left, ast.LtE)):
        if (isinstance(side, ast.Call) and isinstance(side.func, ast.Name) and side.func.id == "len"
                and len(side.args) == 1 and isinstance(side.args[0], ast.Name) and side.args[0].id == "events"):
            if any(isinstance(n, ast.Name) and n.id == "events" for n in ast.walk(bound)):
                return False
            value = constant(ast.unparse(bound))
            if isinstance(op, at_least) and type(value) in (int, float) and value <= 0:
                return False
            return isinstance(op, (ast.Eq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.NotEq))
    return not count


def linked_assertions(context: dict, tree: ast.Module, modes: set[str]) -> set[str]:
    """Track actual subject calls through assignments into a distinguishing comparison."""
    binding = python_test_binding(context["source_excerpts"], context["targets"])
    if binding:
        name = binding[1].name
        names = {name} | {a.asname for stmt in tree.body if isinstance(stmt, ast.ImportFrom)
                          for a in stmt.names if a.name == name and a.asname}
    else:
        names = {a.asname or a.name for stmt in tree.body if isinstance(stmt, ast.ImportFrom) for a in stmt.names}
    sources = {}
    tagged = set()
    sites = set(python_assertions(tree))
    lines = set()

    def dependencies(expr):
        used = set()
        for node in ast.walk(expr):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names:
                used.add(node)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                used.update(sources.get(node.id, ()))
        return used

    def reads_tag(expr):
        return any(isinstance(n, ast.Attribute) and n.attr in {"tag", "label", "index", "token"}
                   or isinstance(n, ast.Name) and n.id in tagged for n in ast.walk(expr))

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    sources[target.id] = dependencies(stmt.value)
                    if reads_tag(stmt.value):
                        tagged.add(target.id)
                    else:
                        tagged.discard(target.id)
        if stmt not in sites or not isinstance(stmt, ast.Assert):
            continue
        for expr in ast.walk(stmt.test):
            if not isinstance(expr, ast.Compare) or not dependencies(expr):
                continue
            if "relation" in modes:
                sides = [dependencies(v) for v in (expr.left, *expr.comparators)]
                if not any(a and b and a.isdisjoint(b) for a, b in zip(sides, sides[1:])):
                    continue
            if "relative_order" in modes and not (reads_tag(expr) or any(
                isinstance(op, ast.Is) for op in expr.ops
            )):
                continue
            lines.add(str(stmt.lineno))
    if not lines:
        raise CaseError("свяжи утверждение с результатами двух вызовов или различимыми метками объектов")
    return lines


def validate_observations(context: dict, code: str, direct: dict | None) -> None:
    design = context["design"]
    modes = set(design["observations"])
    tree = ast.parse(code)
    if direct:
        if modes - {"exception", "result"}:
            raise ExampleConflict("один результат вызова не измеряет требуемое свойство: " + ", ".join(sorted(modes)))
        if modes and ("exception" in modes) != ("requires_exception" in direct):
            raise ExampleConflict("ожидание исключения расходится с видом проверки")
        if "requires_exception" in direct:
            modes.add("exception")
        if "expected_value_expression" in direct:
            proposed = constant(design["expected"])
            actual = constant(direct["expected_value_expression"])
            if NotImplemented is not proposed and NotImplemented is not actual and proposed != actual:
                raise ExampleConflict("вычисленный результат проверки противоречит независимому ожиданию")
    sites = python_assertions(tree)
    negative = validate_exception(context, tree, sites) if "exception" in modes else set()
    if "identity" in modes and not identity_sites(context, tree):
        raise CaseError("для тождества объектов требуется проверка идентичности, равенства значений недостаточно")
    binding = python_test_binding(context["source_excerpts"], context["targets"])
    if binding is None:
        return
    function = binding[1]
    names = {function.name}
    definitions = {}
    calls = []
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            names.update(alias.asname for alias in statement.names if alias.name == function.name and alias.asname)
        if isinstance(statement, (ast.ClassDef, ast.FunctionDef)):
            definitions[statement.name] = statement
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    definitions[target.id] = statement.value
        for node in ast.walk(statement):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names:
                calls.append(node)
                # Set-up and positive control calls are allowed to use valid
                # inputs. Only the calls guarded by the exception test are negative.
                active = modes if node in negative else modes - {"exception"}
                validate_arguments(node, function, context, active, definitions)
    if modes & {"state", "cost", "interaction"} and len(calls) == 1:
        reject_result_only(tree, calls[0], cost="cost" in modes, interaction="interaction" in modes)


def validate_exception(context: dict, tree: ast.Module, sites: list) -> set[ast.Call]:
    """An expected exception must fail on normal return and match the public type."""
    clauses = "\n".join(context["check"]["requirements"])
    planned = context["check"]["criterion"]
    binding = python_test_binding(context["source_excerpts"], context["targets"])
    names = set()
    if binding:
        names.add(binding[1].name)
        names.update(alias.asname for stmt in tree.body if isinstance(stmt, ast.ImportFrom)
                     for alias in stmt.names if alias.name == binding[1].name and alias.asname)
    calls = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try) or len(node.handlers) != 1:
            continue
        handler = node.handlers[0]
        if not isinstance(handler.type, (ast.Name, ast.Attribute)):
            continue
        name = ast.unparse(handler.type).split(".")[-1]
        if context["group"] == "fail_to_pass" and not re.search(rf"\b{re.escape(name)}\b", clauses):
            continue
        named = set(re.findall(r"\b[A-Z]\w*(?:Error|Exception)\b", planned))
        if named and name not in named:
            continue
        # Either fail in the else suite or immediately after the tested call.
        # A handler that simply swallows errors is not a negative assertion.
        if not node.orelse and not inline_failure_guard(node):
            continue
        guard = node.orelse or node.body[-1:]
        if not any(stmt in sites and (isinstance(stmt, ast.Raise) or isinstance(stmt.test, ast.Constant)
                                      and not stmt.test.value) for stmt in guard):
            continue
        for stmt in node.body:
            if not isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign)) or not isinstance(stmt.value, ast.Call):
                continue
            target = stmt.value.func
            if (not binding or isinstance(target, ast.Name) and target.id in names
                    or isinstance(target, ast.Attribute) and target.attr == binding[1].name):
                calls.add(stmt.value)
    if calls:
        return calls
    raise CaseError("для исключения нужен реальный вызов, указанный тип и отказ при нормальном возврате")


def reject_result_only(tree: ast.Module, call: ast.Call, *, cost: bool = False, interaction: bool = False) -> None:
    """Recognize the common return-only script even with setup and local aliases."""
    assigned = next((s for s in tree.body if isinstance(s, ast.Assign) and s.value is call), None)
    if assigned is None:
        return
    results = {t.id for t in assigned.targets if isinstance(t, ast.Name)}
    tail = tree.body[tree.body.index(assigned) + 1:]
    if not tail or not all(isinstance(s, ast.Assert) for s in tail):
        return
    used = {n.id for s in tail for n in ast.walk(s.test) if isinstance(n, ast.Name)}
    if used and used <= results:
        if cost:
            raise CaseError("проверен только результат, отдельно измерь затраты на указанную операцию")
        if interaction:
            raise CaseError("проверен только результат, отдельно измерь взаимодействие")
        raise CaseError("проверен только результат, отдельно измерь состояние после вызова")
