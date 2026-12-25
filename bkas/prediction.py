"""Independent expectations for composed Python calls, without executing them."""

import ast
import copy

from .generation import public_python_context
from .inputs import CaseError
from .ollama import STRING, ModelError, check_schema, record
from .python_evidence import ExampleConflict, constant


PREDICTION = record(expected=STRING, intermediate=STRING, counterexample=STRING)


def projections(call: ast.Call) -> list[dict]:
    """Illustrate unary transformations by bounded literal substitution only."""
    args = [*call.args, *(k.value for k in call.keywords)]
    samples = []
    for arg in args:
        if isinstance(arg, (ast.List, ast.Tuple)) and len(arg.elts) <= 24:
            samples.extend(arg.elts)
    tables = []
    for callback in args:
        if not isinstance(callback, ast.Lambda):
            continue
        parameters = [*callback.args.posonlyargs, *callback.args.args]
        if len(parameters) != 1 or callback.args.kwonlyargs or callback.args.vararg or callback.args.kwarg:
            continue
        parameter = parameters[0].arg
        body = callback.body
        if any(isinstance(n, (ast.Call, ast.Attribute, ast.Subscript, ast.Lambda, ast.NamedExpr))
               or isinstance(n, ast.Name) and n.id != parameter for n in ast.walk(body)):
            continue

        class Substitute(ast.NodeTransformer):
            def visit_Name(self, node):
                return item

        rows = []
        for item in samples[:24]:
            value = constant(ast.unparse(item))
            if type(value) not in (int, float, str, bool) or len(repr(value)) > 80:
                continue
            expr = Substitute().visit(copy.deepcopy(body))
            result = constant(ast.unparse(expr))
            if result is not NotImplemented and len(repr(result)) <= 100:
                rows.append([repr(value), repr(result)])
        if rows:
            tables.append({"callback": ast.unparse(callback), "samples": rows})
    return tables


def independent_prediction(ask, context: dict, observed: dict | None) -> dict | None:
    """Do not show the proposed criterion, expected output or script to this request."""
    if not observed or "expected_value_expression" not in observed:
        return None
    call = ast.parse(observed["call"], mode="eval").body
    if not isinstance(call, ast.Call):
        return None
    # The simple literal path already asks expect_python_call without the proposal.
    # Check interactions between parameters and transformations independently.
    if len(call.args) + len(call.keywords) < 2 and not any(isinstance(n, ast.Lambda) for n in ast.walk(call)):
        return None
    actual = constant(observed["expected_value_expression"])
    if actual is NotImplemented:
        return None
    data = {"instruction": context["instruction"], "requirements": context["check"]["requirements"],
            **public_python_context(context), "call": observed["call"], "callback_samples": projections(call)}
    answer = ask("derive_python_outcome", data, PREDICTION, output=380)
    check_schema(answer, PREDICTION)
    derived = constant(answer["expected"])
    fault = constant(answer["counterexample"])
    if derived is NotImplemented:
        raise CaseError("не удалось независимо вывести однозначный результат, выбери различимый пример")
    if not answer["intermediate"].strip() or fault is NotImplemented or fault == derived:
        raise ModelError("нужны промежуточный расчёт и другое наблюдаемое ошибочное значение", "model_schema")
    if derived != actual:
        raise ExampleConflict(f"независимый расчёт вызова даёт {answer['expected'][:100]}, "
                              f"в проверке {observed['expected_value_expression'][:100]}. "
                              "Проверь сочетание параметров, промежуточные значения и ожидаемый результат")
    return answer
