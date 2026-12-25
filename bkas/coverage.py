"""Evidence used by the coverage audit. No generated code is executed here."""

import ast
from pathlib import PurePosixPath
import re

from .checks import python_assertions, python_call_observation, python_call_scenario
from .generation import public_python_context, scenario_scope
from .inputs import CaseError
from .obligations import proof_obligations
from .ollama import STRING, ModelError, check_schema, record
from .prediction import independent_prediction
from .provenance import json_digest
from .python_evidence import event_test, identity_sites, linked_assertions


def extra_exceptions(criterion: str, requirement: str) -> set[str]:
    """A public exception for one clause is not a default for every other clause."""
    # A class used as an argument or a data object is not an expected exception.
    name = r"\b[A-Z]\w*(?:Error|Exception)\b"
    names = set()
    if re.fullmatch(name, criterion.strip()):
        names.add(criterion.strip())
    for action in re.finditer(
        r"(?i)\b(?:rais(?:e[sd]?|ing)|throws?|exception|выброс\w*|выки\w*|подня\w*|"
        r"возбужд\w*|исключени\w*|ошибк\w*)\b|->|→",
        criterion,
    ):
        prefix = criterion[:action.start()].rstrip()
        if re.search(r"(?i)\b(?:не|not|never|without|без|не должен|не должна)$", prefix):
            continue
        match = re.match(r"[\s(*:]+(?:new\s+|an?\s+)?[\x60'\"]?(" + name + ")", criterion[action.end():])
        if match:
            names.add(match[1])
    return {name for name in names if not re.search(rf"\b{re.escape(name)}\b", requirement)}


def assess_claim(ask, gap: dict, requirement: str, checks: list[dict], *, python: bool) -> dict:
    """An extra demand can only be disputed with evidence for the actual public rule."""
    candidates = {c["id"]: c["code"] for c in checks if requirement in c["requirements"]}
    if not candidates:
        raise CaseError("у замечания нет проверки исходного требования, исправь критерий по публичной цитате")
    schema = record(check={**STRING, "enum": ["", *candidates]}, quote=STRING, assertion=STRING, reason=STRING)
    answer = ask("check_gap_basis", {"requirement": requirement, "finding": gap, "candidates": candidates},
                 schema, output=480)
    check_schema(answer, schema)
    script = candidates.get(answer["check"])
    quote, assertion = answer["quote"].strip(), answer["assertion"].strip()
    if (not script or not quote or quote not in requirement or not answer["reason"].strip()
            or not assertion or assertion not in script):
        raise CaseError("нужен проверяемый критерий из этой нормы без дополнительных ограничений")
    if python:
        try:
            nodes = ast.parse(assertion).body
        except SyntaxError:
            nodes = []
        if len(nodes) != 1 or ast.unparse(nodes[0]) not in assertion_sites(script).values():
            raise CaseError("ссылка не подтверждает исполняемое утверждение проверки")
    elif (not any(line.strip() == assertion for line in script.splitlines())
          or not re.match(r"(?:(?:\w+\.)*(?:assert\w*|expect|require|check)\b|"
                          r"(?:if\s*\(.+\)\s*)?throw\s+new\s+AssertionError\b)", assertion, re.I)):
        raise CaseError("нужна точная строка проверки из существующего теста")
    return {**answer, "sha256": json_digest(script), "kind": "disputed_obligation"}


def reconcile_gaps(previous: dict, proposed: list[dict]) -> tuple[list[dict], dict]:
    """Keep the original ID across renames. Never conflate different evidence requests."""
    def identity(gap):
        return tuple(gap[field].strip() for field in ("source", "group", "criterion", "reason"))

    names = {identity(gap): key for key, gap in previous.items()}
    canonical = {}
    aliases = {}
    for gap in proposed:
        key = names.setdefault(identity(gap), gap["id"])
        if key in canonical and identity(canonical[key]) != identity(gap):
            raise CaseError("один ID пробела относится к разным критериям")
        if key != gap["id"]:
            aliases[gap["id"]] = key
        canonical[key] = {**gap, "id": key}
    return list(canonical.values()), aliases


def assertion_sites(code: str) -> dict[str, str]:
    """Only cite statements eligible for the writer's structural check."""
    tree = ast.parse(code)
    return {str(node.lineno): ast.unparse(node) for node in python_assertions(tree)
            if node not in tree.body or isinstance(node, ast.Assert) and not isinstance(node.test, ast.Constant)}


def verify_indexed_identity(ask, facts: dict, tree: ast.Module, lines: set[str]) -> None:
    """Derive expected references without revealing the writer's proposed ordering."""
    setup, slots, expected = [], {}, {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assert):
            setup.append(ast.unparse(stmt))
            continue
        test = stmt.test
        if (str(stmt.lineno) in lines and isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Is) and isinstance(test.left, ast.Subscript)
                and isinstance(test.left.value, ast.Name) and isinstance(test.left.slice, ast.Constant)
                and isinstance(test.comparators[0], ast.Name)):
            key = f"ref_{len(slots)}"
            slots[key] = ast.unparse(test.left)
            expected[key] = test.comparators[0].id
    if not 2 <= len(slots) <= 16 or len(set(slots.values())) != len(slots):
        return
    schema = record(**dict.fromkeys(slots, STRING))
    data = {**scenario_scope(facts), **public_python_context(facts), "setup": "\n".join(setup), "slots": slots}
    answer = ask("expect_python_references", data, schema, output=380)
    check_schema(answer, schema)
    for key, name in expected.items():
        if answer[key].strip() != name:
            raise CaseError(f"перепроверь тождество {slots[key]} по входу и норме: "
                            f"в тесте {name}, независимая оценка {answer[key][:80]}")


def review_probe(ask, facts: dict, code: str, *, finding: dict | None = None) -> dict:
    """Require a focused counterexample review before submitting evidence to the full audit."""
    sites = assertion_sites(code)
    modes = set(proof_obligations(facts, finding))
    direct = python_call_observation(code, direct=True)
    if direct and modes & {"relative_order", "relation", "cost", "interaction", "identity", "state", "source"}:
        raise CaseError("один результат вызова не доказывает требуемые свойства: " + ", ".join(sorted(modes)))
    if "identity" in modes:
        tree = ast.parse(code)
        lines = identity_sites(facts, tree)
        verify_indexed_identity(ask, facts, tree, lines)
        if modes == {"identity"}:
            sites = {line: stmt for line, stmt in sites.items() if line in lines}
    if modes & {"cost", "interaction"}:
        recorded = [s for s in python_assertions(ast.parse(code)) if isinstance(s, ast.Assert)
                    and any(isinstance(n, ast.Name) and n.id == "events" for n in ast.walk(s.test))]
        if recorded:
            measured = {str(s.lineno) for s in recorded if event_test(s.test, count="cost" in modes)}
            sites = {line: stmt for line, stmt in sites.items() if line in measured}
    if modes & {"relative_order", "relation"}:
        lines = linked_assertions(facts, ast.parse(code), modes)
        sites = {line: stmt for line, stmt in sites.items() if line in lines}
    if not sites:
        raise CaseError("нужно явное утверждение с наблюдаемым результатом")
    schema = record(
        kind={**STRING, "enum": ["result", "state", "interaction", "source", "behavior"]},
        verdict={**STRING, "enum": ["missing", "supported"]},
        line={**STRING, "enum": ["", *sites]},
        reason=STRING,
    )
    request = {
        **scenario_scope(facts), **public_python_context(facts), "targets": facts["targets"],
        "requirements": facts["check"]["requirements"], "group": facts["group"],
        "finding": finding or {"criterion": facts["check"]["criterion"]},
        "script": code, "assertions": sites,
    }
    if "design" in facts:
        request["design"] = facts["design"]
    else:
        request.pop("source_excerpts", None)
    prompt = "review_python_probe"
    if direct and (not modes or "result" in modes):
        prediction = independent_prediction(ask, facts, direct)
        if prediction:
            request["independent_derivation"] = prediction
    if (request.get("starter_status") == "unimplemented" and modes in ({"result"}, {"exception"})
            and not (finding or {}).get("reason") and direct):
        request["observation"] = direct
        prompt = "review_python_outcome"
    answer = ask(prompt, request, schema, output=420)
    check_schema(answer, schema)
    line = answer["line"]
    if answer["verdict"] != "supported":
        if (request.get("starter_status") == "unimplemented" and "NotImplementedError" in answer["reason"]
                and "NotImplementedError" not in code + facts["instruction"]):
            # No verdict about the actual test. Retry the proof, never approve
            # or rewrite a script based on a failure absent from its contents.
            raise ModelError("оцени утверждение на готовой реализации. Падение заглушки ожидается для F2P",
                             "model_schema")
        raise CaseError("проверка не доказывает требование: " + answer["reason"][:480])
    if not line or not answer["reason"].strip():
        raise ModelError("для подтверждения укажи строку утверждения и обоснование", "model_schema")
    kind = answer["kind"]
    if kind == "result" and modes & {"relative_order", "relation", "cost", "interaction"}:
        raise ModelError("для этого наблюдения укажи измерение и конкретное нарушение вне простого результата",
                         "model_schema")
    # A custom expression may use a distinguishing callback. The literal-call
    # compiler only observes the return value, its type or an exception.
    if kind != "result" and python_call_observation(code, direct=kind != "behavior"):
        raise CaseError("сравнения результата одного вызова недостаточно для указанного свойства")
    if kind == "source" or "source" in facts.get("design", {}).get("observations", []):
        paths = {PurePosixPath(target).name for target in facts["targets"]}
        tree = ast.parse(code)
        has_path = any(isinstance(n, ast.Constant) and isinstance(n.value, str)
                       and PurePosixPath(n.value).name in paths for n in ast.walk(tree))
        reads = any(isinstance(n, ast.Call) and (
            isinstance(n.func, ast.Name) and n.func.id == "open"
            or isinstance(n.func, ast.Attribute) and n.func.attr in {"open", "read_text", "read_bytes"}
        ) for n in ast.walk(tree))
        if not (has_path and reads):
            raise CaseError("проверка ограничения исходника должна читать целевой файл")
    return {"check": facts["check"]["id"], "sha256": json_digest(code),
            "assertion": sites[line], **answer}


def matching_call(gap: dict, requirement: str, checks: list[dict], sources: dict) -> dict | None:
    """Only offer an existing compiled check for the same public call and requirement."""
    scenario = python_call_scenario(gap["criterion"], sources)
    if not scenario:
        return None
    _, function, call = scenario
    expected = call.replace("_subject(", function + "(", 1)
    for check in checks:
        if requirement not in check["requirements"]:
            continue
        observation = python_call_observation(check["code"])
        if observation and observation["call"] == expected:
            return check
    return None
