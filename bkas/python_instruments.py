"""Small, data-only test doubles. Never evaluate model or case code on the host."""

import ast
from inspect import Parameter
import re

from .checks import bind_python_check, python_import
from .inputs import CaseError
from .ollama import STRING, check_schema, record
from .python_evidence import callback_arity, constant, signature
from .python_operations import parse_call


COMPARISONS = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne"}
ARITHMETIC = {"+": "add", "-": "sub", "*": "mul", "/": "truediv", "//": "floordiv", "%": "mod"}
LIMITS = {"exact": "==", "maximum": "<=", "minimum": ">="}
TOOLS = ("tagged", "comparison", "arithmetic", "callback", "relation")
INSTRUMENT = record(
    tool={**STRING, "enum": [*TOOLS, "script"]}, arguments=STRING, parameter=STRING,
    callback=STRING, response=STRING, second_arguments=STRING,
)
COUNT = record(rule=STRING, bound={**STRING, "enum": list(LIMITS)}, expression=STRING)
RELATION = record(operator={**STRING, "enum": list(COMPARISONS)}, reason=STRING)
CALLS = record(arguments=STRING, reason=STRING)


def operator_names(text: str) -> set[str]:
    """Only recognize standalone symbolic operations, not markup or adjacent arithmetic."""
    body = re.sub(r"^\s*[-*+]\s+", "", text)
    if re.search(r"\b(?:except|never|excluding|кроме|исключая|запрещ\w*)\b", body, re.I):
        return set()
    return set(re.findall(r"(?<![\w<>=!/*+%-])(?:<=|>=|==|!=|//|[<>+*/%-])(?![\w<>=!/*+%-])", body))


def instrument_tools(modes: set[str], clauses: list[str]) -> list[str]:
    if "relation" in modes:
        return ["relation"]
    if "relative_order" in modes:
        return ["tagged"]
    text = " ".join(clauses)
    if "interaction" in modes:
        operators = operator_names(text)
        if operators and operators <= COMPARISONS.keys():
            return ["comparison"]
        if operators and operators <= ARITHMETIC.keys():
            return ["arithmetic"]
    if ("cost" in modes and re.search(r"\b(?:comparisons?|сравнени\w*)\b", text, re.I)
            and not re.search(r"\b(?:calls?|callbacks?|вызов\w*|обработчик\w*)\b", text, re.I)):
        return ["comparison"]
    return ["callback", "comparison", "arithmetic"]


def bound_assertion(ask, context: dict) -> str:
    """Derive the bound from the public clause and actual input, never a proposed count."""
    answer = ask("expect_python_count", context, COUNT, output=220)
    check_schema(answer, COUNT)
    quote = answer["rule"].strip()
    if not quote or not any(quote in clause for clause in context["requirements"]):
        raise CaseError("для границы нужна дословная цитата из требования")
    mode = answer["bound"]
    markers = {
        "maximum": r"at most|no more than|up to|не более|не больше|≤|<=",
        "minimum": r"at least|no fewer than|не менее|не меньше|≥|>=",
        "exact": r"exactly|ровно|в точности",
    }
    limits = {key for key, pattern in markers.items() if re.search(pattern, quote, re.I)}
    has_qualifier = any(re.search(pat, rule, re.I) for pat in markers.values()
                        for rule in context["requirements"] if quote in rule)
    if has_qualifier and limits != {mode}:
        raise CaseError("цитата должна подтверждать одну границу и её тип")
    value = constant(answer["expression"])
    if type(value) not in (int, float) or not 0 <= value <= 10**12 or value != int(value):
        raise CaseError("укажи число событий как целочисленное вычисление из малых констант")
    explicit = re.findall(
        rf"(?:{markers[mode]})\s*\x60?([0-9]+)\x60?\s+"
        r"(?:calls?|operations?|comparisons?|requests?|вызов\w*|операци\w*|сравнени\w*|запрос\w*)\b",
        quote, re.I,
    )
    if len(explicit) == 1 and str(int(value)) != explicit[0]:
        raise CaseError("число событий расходится с явной границей в цитате")
    if mode == "minimum" and value == 0:
        raise CaseError("нулевая нижняя граница не обнаруживает нарушений")
    return f"assert len(events) {LIMITS[mode]} {int(value)}"


def _bind(call, sig):
    try:
        return sig.bind(*call.args, **{k.arg: k.value for k in call.keywords}).arguments
    except TypeError as exc:
        raise CaseError(f"аргументы инструмента расходятся с сигнатурой: {exc}") from exc


def _replace(call, arg, name):
    ref = ast.Name(id=name, ctx=ast.Load())
    for i, current in enumerate(call.args):
        if current is arg:
            call.args[i] = ref
            return
    for kw in call.keywords:
        if kw.value is arg:
            kw.value = ref
            return
    raise CaseError("передай измеряемый параметр явно")


def _wrapper(ops):
    # Delegate the actual operation to the wrapped primitive. A forbidden
    # operation is recorded even if the implementation catches the exception.
    lines = ["class _Item:", "    def __init__(self, value, tag):",
             "        self.value = value", "        self.tag = tag"]
    for token, name in ops.items():
        lines.extend([f"    def __{name}__(self, other):", f"        events.append({token!r})",
                      f"        return self.value {token} (other.value if isinstance(other, _Item) else other)"])
    return lines


def _callback(plan: dict, function, call, sig, instruction) -> tuple[list[str], int | None]:
    name = plan["callback"].strip()
    if not name:
        return [], None
    param = next((p for p in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)
                  if p.arg == name), None)
    if not param or sig.parameters[name].kind == Parameter.POSITIONAL_ONLY:
        raise CaseError("укажи существующий именованный параметр обработчика")
    if name in sig.bind_partial(*call.args, **{k.arg: k.value for k in call.keywords}).arguments:
        raise CaseError("обработчик передаётся сборщиком, исключи его из arguments")
    arity = callback_arity(param, instruction)
    if arity is None:
        arity = 1
    if not 0 <= arity <= 8:
        raise CaseError("сигнатура обработчика требует произвольного скрипта")
    params = ", ".join(f"arg{i}" for i in range(arity))
    result = plan["response"].strip()
    if result in {"value", "payload"} and arity:
        expr = "arg0" if result == "value" else "arg0.value"
    else:
        literal = constant(result or "None")
        if literal is NotImplemented:
            raise CaseError("нужен литеральный ответ обработчика")
        expr = repr(literal)
    call.keywords.append(ast.keyword(arg=name, value=ast.Name(id="_observe", ctx=ast.Load())))
    return [f"def _observe({params}):", f"    events.append(({params}{',' if arity else ''}))",
            f"    return {expr}"], arity


def compile_instrument(ask, binding: tuple, facts: dict) -> str | None:
    module, function = binding
    modes = set(facts["design"]["observations"])
    clauses = facts["check"]["requirements"]
    signature_text = ast.unparse(function.args)
    request = {
        "parameters": signature_text, "requirements": clauses, "observations": sorted(modes),
        "docstring": ast.get_docstring(function) or "", "scenario": facts["design"]["measurement"],
    }
    if facts.get("feedback"):
        request["feedback"] = facts["feedback"]
    sig = signature(function.args)
    names = [name for name, p in sig.parameters.items()
             if p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)]
    tools = instrument_tools(modes, clauses)
    schema = record(**{**INSTRUMENT["properties"],
                       "tool": {**STRING, "enum": [*tools, "script"]},
                       "parameter": {**STRING, "enum": ["", *names]},
                       "callback": {**STRING, "enum": ["", *names]}})
    plan = ask("plan_python_instrument", request, schema, output=300)
    check_schema(plan, schema)
    tool = plan["tool"]
    if tool == "script":
        return None
    call = parse_call(plan["arguments"])
    context = {"parameters": signature_text, "requirements": clauses, "arguments": plan["arguments"],
               "tool": tool, "public_docstring": request["docstring"]}
    if tool == "relation":
        if modes != {"relation"} or plan["callback"]:
            raise CaseError("для связи результатов нужны два самостоятельных вызова")
        other = parse_call(plan["second_arguments"])
        _bind(call, sig)
        _bind(other, sig)
        context["second_arguments"] = plan["second_arguments"]
        answer = ask("expect_python_relation", context, RELATION, output=200)
        check_schema(answer, RELATION)
        if not answer["reason"].strip():
            raise CaseError("обоснуй связь результатов по публичному контракту")
        lines = [f"first = {ast.unparse(call)}", f"second = {ast.unparse(other)}",
                 f"assert first {answer['operator']} second"]
    else:
        if tool == "tagged" and modes != {"relative_order"}:
            raise CaseError("смешанное наблюдение требует отдельного скрипта")
        if tool == "callback" and not plan["callback"] or tool in {"comparison", "arithmetic"} and plan["callback"]:
            raise CaseError("измеряй только одно событие, выбранное в tool")
        if plan["callback"]:
            context.update(callback=plan["callback"], response=plan["response"])
        lines = ["events = []"]
        try:
            callback, arity = _callback(plan, function, call, sig, facts["instruction"])
            lines += callback
        except TypeError as exc:
            raise CaseError(f"проверь сигнатуру обработчика: {exc}") from exc
        args = _bind(call, sig)
        if tool != "callback":
            context["parameter"] = plan["parameter"]
            target = args.get(plan["parameter"])
            if not isinstance(target, (ast.List, ast.Tuple)) or not 2 <= len(target.elts) <= 24:
                raise CaseError("укажи параметр и небольшой непустой набор литеральных объектов")
            values = ast.literal_eval(target)
            if any(type(x) not in (str, int, float) for x in values):
                raise CaseError("для инструментированных объектов нужны строки или числа")
            ops = ARITHMETIC if tool == "arithmetic" else COMPARISONS
            lines += _wrapper(ops)
            items = f"[_Item(value, i) for i, value in enumerate({values!r})]"
            lines.append(f"_items = tuple({items})" if isinstance(target, ast.Tuple) else f"_items = {items}")
            _replace(call, target, "_items")
        lines.extend(["events.clear()", f"result = {ast.unparse(call)}"])
        if "cost" in modes:
            lines.append(bound_assertion(ask, context))
        if tool == "tagged":
            # Use two distinguishable tags for each tied payload. No assumption
            # about the order between different payloads or the algorithm used.
            groups = {v: [i for i, other in enumerate(values) if other == v] for v in values}
            ties = [(key, indices) for key, indices in groups.items() if len(indices) > 1]
            if not ties:
                raise CaseError("нужны разные объекты с одинаковым наблюдаемым признаком")
            lines.append("_tags = [(item.value, item.tag) for item in result]")
            for value, indices in ties:
                lines.append(f"assert [tag for value, tag in _tags if value == {value!r}] == {indices!r}")
        elif "interaction" in modes and tool == "callback":
            context["arity"] = arity
            answer = ask("expect_python_events", context, CALLS, output=260)
            check_schema(answer, CALLS)
            events = constant(answer["arguments"])
            if (not isinstance(events, list) or not events
                    or not all(isinstance(v, tuple) and len(v) == arity for v in events)
                    or not answer["reason"].strip()):
                raise CaseError("нужны наблюдаемые вызовы обработчика и их основание")
            lines.append(f"assert events == {events!r}")
        elif "interaction" in modes:
            allowed = sorted(operator_names(" ".join(clauses)) & ops.keys())
            if not allowed:
                raise CaseError("нет явного перечня разрешённых операторов")
            lines.append(f"assert events and set(events) <= set({allowed!r})")
        elif "cost" not in modes:
            raise CaseError("инструмент не измеряет требуемое свойство")
    body = "\n".join(lines)
    return bind_python_check(body, python_import(module, function.name, "_subject"), "_subject")
