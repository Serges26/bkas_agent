"""Bounded recovery for individual generated scripts, independent of the case."""

import ast

from .checks import CHECK_CODE_SCHEMA, PythonBindingError, code_body, python_stub, python_test_binding
from .inputs import CaseError
from .ollama import ModelError, check_schema


def public_python_context(facts: dict) -> dict:
    """Expose the API of an unimplemented starter, never its failure as a proposed answer."""
    data = {"source_excerpts": facts.get("source_excerpts", {})}
    binding = python_test_binding(data["source_excerpts"], facts.get("targets", []))
    if binding and python_stub(binding[1]) and facts.get("group") == "fail_to_pass":
        function = binding[1]
        data.update(
            source_excerpts={k: v for k, v in data["source_excerpts"].items() if k != facts["targets"][0]},
            public_signature=f"{function.name}({ast.unparse(function.args)})",
            public_docstring=ast.get_docstring(function) or "",
            starter_status="unimplemented",
        )
    return data


def scenario_scope(facts: dict) -> dict:
    """Separate global semantics from the local proof obligation."""
    if facts.get("group") != "fail_to_pass":
        return {"instruction": facts["instruction"]}
    return {
        "instruction": "\n".join(facts["check"]["requirements"]),
        "task_context": facts["instruction"],
        "scope": "Only this criterion for the finished implementation. The starter is expected to fail.",
    }


def bound_context(facts: dict, function: ast.FunctionDef, symbol: str | None = None) -> dict:
    """Keep the real import private so the writer cannot mistake it for a task."""
    data = {k: v for k, v in facts.items() if k not in {"rejected_code", "provided_import"}}
    if "design" in facts and facts.get("group") == "fail_to_pass":
        data.update(scenario_scope(facts))
        data.pop("contract", None)
        if data["design"]["observations"] and "result" not in data["design"]["observations"]:
            # The full task remains visible to the independent reviewer.
            data.pop("task_context", None)
    data["subject_name"] = symbol or function.name
    data["public_signature"] = f"{data['subject_name']}({ast.unparse(function.args)})"
    if symbol and symbol != function.name:
        data["original_subject_name"] = function.name
        data["binding"] = f"Call {symbol} directly for {function.name}. No imports or definitions of either name."
    if python_stub(function):
        # A stub describes the API but its failure is not an example solution.
        data["source_excerpts"] = {
            k: v for k, v in facts["source_excerpts"].items() if k != facts["targets"][0]
        }
        data["public_docstring"] = ast.get_docstring(function) or ""
    return data


def split_script(ask, facts: dict, language: str, prompt: str, parts: dict[str, str]) -> str:
    """Regenerate from a complete fixture and a complete body. Never use a truncated prefix."""
    context = {k: v for k, v in facts.items() if k != "rejected_code"}
    context.update(test_language=language, writer=prompt)
    if context.get("native"):
        context["layout"] = "native_file"
    elif language == "java":
        context["layout"] = "java_method_body"
    else:
        context["layout"] = "script"
    setup = parts.pop("fixture", None)
    if setup is None:
        preparation = context
        if language == "python" and context.get("subject_name") and "design" in context:
            # A request to prepare data should not contain a second instruction
            # to implement the project or the complete starter implementation.
            preparation = {k: context[k] for k in (
                "test_language", "layout", "public_signature", "subject_name", "design", "feedback"
            ) if k in context}
            preparation["requirements"] = context["check"]["requirements"]
        fixture = ask("test_fixture", preparation, CHECK_CODE_SCHEMA, output=700)
        check_schema(fixture, CHECK_CODE_SCHEMA)
        setup = code_body(fixture["code"], language) if fixture["code"].strip() else ""
        if language == "python" and setup:
            tree = ast.parse(setup)
            if any(isinstance(n, ast.Assert) for n in ast.walk(tree)):
                raise CaseError("подготовка данных не должна содержать утверждения теста")
            if name := context.get("subject_name"):
                protected = {name, context.get("original_subject_name", name)}
                if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name in protected
                       or isinstance(n, ast.alias) and (n.asname or n.name.split(".")[0]) in protected
                       for n in ast.walk(tree)):
                    raise PythonBindingError("подготовка подменяет объект проверки. Нужны только входные данные")
                if any(isinstance(n, ast.Name) and n.id in protected for n in ast.walk(tree)):
                    raise CaseError("вызывай проверяемый объект только в основной части теста")
    else:
        context["compact"] = True
    try:
        answer = ask("test_assertions", {**context, "fixture": setup}, CHECK_CODE_SCHEMA, output=850)
    except ModelError as exc:
        if exc.code == "model_length":
            # Only reuse a completed setup within this one script. An invalid
            # assembled test must allow the next attempt to replace both parts.
            parts["fixture"] = setup
        raise
    check_schema(answer, CHECK_CODE_SCHEMA)
    body = code_body(answer["code"], language)
    if setup and body.strip() == setup.strip():
        raise CaseError("вместо проверки повторилась подготовка данных")
    return f"{setup}\n{body}" if setup else body
