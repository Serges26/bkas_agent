"""Render single-call Python observations from data, without executing the case."""

import ast
import builtins
from inspect import Parameter
import re

from .checks import bind_python_check, fixture_recorders, python_call_check, python_call_scenario, python_import
from .coverage import extra_exceptions
from .generation import bound_context
from .inputs import CaseError
from .ollama import STRING, check_schema, record
from .python_evidence import constant, event_test, signature, type_rule, validate_arguments
from .quality import criterion_expectation

# Use data for simple operations and a bounded fixture for custom observations.
# The script writer remains available for more complex or multi-call scenarios.
OPERATION = record(
    action={**STRING, "enum": ["observe", "raises", "script"]},
    arguments=STRING, parameter=STRING, result=STRING, exception=STRING,
    state=STRING, identity={**STRING, "enum": ["", "same", "distinct"]},
)
MEASUREMENT = record(setup=STRING, arguments=STRING, assertions=STRING)


def compile_measurement(ask, binding: tuple, facts: dict) -> str:
    """Keep the subject and invocation under builder control for custom fixtures."""
    module, function = binding
    design = facts["design"]
    record_events = bool(set(design["observations"]) & {"interaction", "cost"})
    request = {
        "parameters": ast.unparse(function.args),
        "public_docstring": ast.get_docstring(function) or "",
        "requirements": facts["check"]["requirements"],
        "measurement": design["measurement"],
        "observations": design["observations"],
        "record_events": record_events,
    }
    if "feedback" in facts:
        request["feedback"] = facts["feedback"]
    if not request["public_docstring"] and facts.get("goal"):
        request["goal"] = facts["goal"]
    answer = ask("plan_python_measurement", request, MEASUREMENT, output=950)
    check_schema(answer, MEASUREMENT)
    setup = ast.parse(answer["setup"].strip())
    call = parse_call(answer["arguments"].strip(), fixture=True, function=function)
    assertions = ast.parse(answer["assertions"].strip())
    if any(isinstance(n, ast.Assert) for n in ast.walk(setup)):
        raise CaseError("подготовка данных не должна проверять решение")
    if not assertions.body or any(not isinstance(n, ast.Assert) for n in assertions.body):
        raise CaseError("в assertions допустимы только утверждения")
    for fragment in (setup, *call.args, *(k.value for k in call.keywords), assertions):
        if any(isinstance(n, ast.Name) and n.id in {function.name, "_subject"} for n in ast.walk(fragment)):
            raise CaseError("вызов функции добавляет сборщик")
    lines = []
    if record_events:
        if any(isinstance(node, ast.Name) and node.id == "events" and not isinstance(node.ctx, ast.Load)
               or isinstance(node, ast.arg) and node.arg == "events" for node in ast.walk(setup)):
            raise CaseError("список events уже предоставлен сборщиком")
        recorder = "events" in fixture_recorders(setup.body, call)
        test = assertions.body[0].test
        if not recorder or not event_test(test, count=False):
            raise CaseError("вспомогательный объект должен регистрировать события, а утверждение проверять их")
        if "cost" in design["observations"] and not event_test(test, count=True):
            raise CaseError("для подсчёта событий первым утверждением сравни len(events) с ожидаемой границей")
        lines.append("events = []")
    lines.append(ast.unparse(setup))
    if record_events:
        lines.append("events.clear()")
    lines.extend([f"result = {ast.unparse(call)}", ast.unparse(assertions)])
    return bind_python_check("\n".join(lines), python_import(module, function.name, "_subject"), "_subject")


def literal(node: ast.expr) -> str:
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError, RecursionError):
        raise CaseError("для шаблона нужны литеральные данные без вызовов и переменных") from None
    return ast.unparse(node)


def parse_call(arguments: str, *, fixture: bool = False, function: ast.FunctionDef | None = None) -> ast.Call:
    call = ast.parse(f"_subject({arguments})", mode="eval").body
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "_subject"
            or any(k.arg is None for k in call.keywords)
            or len({k.arg for k in call.keywords}) != len(call.keywords)):
        raise CaseError("нужны только аргументы одного вызова без распаковки")
    if function:
        try:
            signature(function.args).bind(*call.args, **{k.arg: k.value for k in call.keywords})
        except TypeError as exc:
            raise CaseError(f"аргументы измерения не соответствуют сигнатуре: {exc}") from exc
    for value in [*call.args, *(k.value for k in call.keywords)]:
        if fixture and isinstance(value, ast.Name):
            continue
        literal(value)
    return call


def exception_script(scenario: tuple, name: str, facts: dict) -> str:
    clauses = "\n".join(facts["check"]["requirements"])
    if facts["group"] == "fail_to_pass" and not re.search(rf"\b{re.escape(name)}\b", clauses):
        raise CaseError("тип исключения не указан в привязанной норме")
    return python_call_check(scenario, {"outcome": "exception", "expected": name, "result_type": "any"})


def negative_type_example(binding: tuple, facts: dict) -> str | None:
    """Derive a single negative input only from an exhaustive public type rule."""
    module, function = binding
    clause = facts["check"]["requirements"]
    criterion = facts["check"]["criterion"]
    sig = signature(function.args)
    for name, param in sig.parameters.items():
        allowed, error = type_rule(name, clause)
        if not allowed or any(not isinstance(getattr(builtins, t, None), type) for t in allowed):
            continue
        if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
            continue
        # Restrict automatic construction to simple, built-in literal domains.
        types = tuple(getattr(builtins, t) for t in allowed)
        candidates = [v for v in (0, "", b"", [], (), {}, 0.0, False) if not isinstance(v, types)]
        if not candidates or extra_exceptions(criterion, "\n".join(clause)):
            continue
        preferred = [v for v in candidates if re.search(rf"\b{type(v).__name__}\b", criterion)]
        value = (preferred or candidates)[0]
        args = repr(value) if param.kind == Parameter.POSITIONAL_ONLY else f"{name}={value!r}"
        call = parse_call(args)
        try:
            bound = sig.bind(*call.args, **{k.arg: k.value for k in call.keywords})
        except TypeError:
            continue
        if name not in bound.arguments:
            continue
        validate_arguments(call, function, facts, {"exception"}, {})
        return exception_script((module, function.name, ast.unparse(call)), error, facts)
    return None


def compile_observation(ask, binding: tuple, facts: dict) -> str | None:
    """Prefer a literal call already in the plan. Never generate an import via the model."""
    modes = set(facts["design"]["observations"])
    criterion = facts["check"]["criterion"]
    if modes == {"exception"}:
        errors = extra_exceptions(criterion, "")
        scenario = python_call_scenario(criterion, facts["source_excerpts"])
        if scenario and len(errors) == 1 and scenario[:2] == (binding[0], binding[1].name):
            return exception_script(scenario, next(iter(errors)), facts)
        if not scenario and facts["group"] == "fail_to_pass":
            negative = negative_type_example(binding, facts)
            if negative:
                return negative
    request = bound_context(facts, binding[1])
    request.pop("contract", None)
    answer = ask("plan_python_operation", request, OPERATION, output=360)
    return render_operation(answer, binding, facts)


def render_operation(answer: dict, binding: tuple, facts: dict) -> str | None:
    check_schema(answer, OPERATION)
    if answer["action"] == "script":
        return None
    module, function = binding
    modes = set(facts["design"]["observations"])
    call = parse_call(answer["arguments"])
    scenario = (module, function.name, ast.unparse(call))
    planned = python_call_scenario(facts["check"]["criterion"], facts["source_excerpts"])
    if planned and scenario != planned:
        raise CaseError("аргументы изменили исходный пример")
    validate_arguments(call, function, facts, modes, {})
    if answer["action"] == "raises":
        if modes != {"exception"} or any(answer[k] for k in ("result", "state", "identity", "parameter")):
            raise CaseError("ожидание исключения не совместимо с проверкой возвращённого значения")
        return exception_script(scenario, answer["exception"].strip(), facts)
    measured = {key for key in ("result", "state", "identity") if answer[key].strip()}
    if not modes or not modes <= measured or answer["exception"]:
        raise CaseError("шаблон должен измерять все запланированные свойства")
    # Keep a supplemental value only if the public contract independently
    # specifies that literal for this exact call. Never run or emit extra code.
    if "result" in measured - modes:
        value = constant(answer["result"])
        for clause in facts["check"]["requirements"]:
            expression = criterion_expectation(clause)
            if (expression and value is not NotImplemented and constant(expression) == value
                    and python_call_scenario(clause, facts["source_excerpts"]) == scenario):
                modes.add("result")
                answer = {**answer, "result": repr(value)}
                break
    # Resolve parameter names using the starter's AST, including keyword-only
    # arguments. Reconstruct the expected snapshot independently of the object.
    try:
        bound = signature(function.args).bind(*call.args, **{k.arg: k.value for k in call.keywords})
    except (ValueError, TypeError) as exc:
        raise CaseError(f"аргументы не соответствуют сигнатуре: {exc}") from exc
    arg = bound.arguments.get(answer["parameter"].strip())
    if not isinstance(arg, ast.expr):
        raise CaseError("укажи имя явно переданного параметра для наблюдения")
    snapshot = literal(arg)
    ref = ast.Name(id="_argument", ctx=ast.Load())
    call.args = [ref if value is arg else value for value in call.args]
    for k in call.keywords:
        if k.value is arg:
            k.value = ref
    lines = [python_import(module, function.name, "_subject"),
             f"_argument = {snapshot}", f"_result = {ast.unparse(call)}"]
    if "result" in modes:
        expected = literal(ast.parse(answer["result"].strip(), mode="eval").body)
        lines.append(f"assert _result == {expected}")
    if "state" in modes:
        state = answer["state"].strip()
        expected = snapshot if state == "unchanged" else literal(ast.parse(state, mode="eval").body)
        lines.append(f"assert _argument == {expected}")
    if "identity" in modes:
        op = "is" if answer["identity"] == "same" else "is not"
        lines.append(f"assert _result {op} _argument")
    return "\n".join(lines)
