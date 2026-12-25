"""Bind the shared plan locally. Ask for a new design only for a disputed example."""

from .checks import python_call_observation, python_call_scenario
from .coverage import extra_exceptions, review_probe
from .generation import public_python_context, scenario_scope
from .inputs import CaseError
from .obligations import observations_for
from .ollama import STRING, ModelError, check_schema, record
from .provenance import json_digest
from .python_evidence import ExampleConflict, constant, validate_call, validate_observations
from .quality import criterion_expectation

OBSERVATIONS = ["result", "exception", "state", "identity", "interaction", "cost", "source", "behavior",
                "relative_order", "relation"]
MEASUREMENTS = {"type": "array", "items": {**STRING, "enum": OBSERVATIONS},
                "minItems": 1, "maxItems": len(OBSERVATIONS)}
REVISION = record(
    decision={**STRING, "enum": ["keep", "revise", "reject"]},
    criterion=STRING, observations=MEASUREMENTS,
    measurement=STRING, expected=STRING, reason=STRING,
)
DESIGN = record(**{**REVISION["properties"], "observations": {**MEASUREMENTS, "minItems": 0}})


def validate_design_state(state: dict) -> None:
    """Only resume a retry if all inputs for that particular operation survived."""
    if not isinstance(state, dict) or not isinstance(state.get("original"), str):
        raise CaseError("повреждён исходный критерий в test-checkpoint.json")
    if "design" in state:
        check_schema(state["design"], DESIGN)
    if "observations" in state:
        check_schema(state["observations"], MEASUREMENTS)
    if "failures" in state:
        check_schema(state["failures"], {"type": "array", "items": record(phase=STRING, reason=STRING)})
    if "pending_code" in state and ("design" not in state or not isinstance(state["pending_code"], str)
                                    or not state["pending_code"].strip()):
        raise CaseError("повреждён код ожидающей проверки в test-checkpoint.json")
    if "retry" not in state:
        return
    retry = state["retry"]
    if (retry not in ("design", "script", "proof")
            or not isinstance(state.get("feedback"), str)
            or not isinstance(state.get("rejected_criterion"), str)
            or retry == "proof" and "pending_code" not in state
            or retry == "script" and ("design" not in state or not isinstance(state.get("rejected_code"), str)
                                      or not state["rejected_code"].strip())):
        raise CaseError("повреждён режим восстановления проверки в test-checkpoint.json")


def record_failure(state: dict, phase: str, exc: CaseError, criterion: str) -> None:
    """Choose the smallest retry that can address a local failure."""
    reason = str(exc)[:520]
    state.setdefault("failures", []).append({"phase": phase, "reason": reason})
    state.update(feedback=reason, rejected_criterion=criterion)
    if phase == "proof" and isinstance(exc, ModelError):
        # A malformed response is not a verdict on this script.
        state["retry"] = "proof"
    elif phase == "proof" and not isinstance(exc, ExampleConflict):
        state["retry"] = "script"
        state["rejected_code"] = state.pop("pending_code")
    else:
        state["retry"] = "design"
        # The example can be wrong while the independently derived script
        # is right. Recheck it against the corrected plan.
        for key in ("design", "pending_code", "rejected_code"):
            state.pop(key, None)


def revise_design(ask, context: dict, peers: list[dict], feedback: str, observations: list[str]) -> dict:
    check = context["check"]
    clauses = check["requirements"]
    # Prefer the same obligation when the accepted plan is large. Exact code
    # collisions are checked across the entire plan, without this size limit.
    scope = set(clauses)
    ranked = sorted(peers, key=lambda p: not scope.intersection(p["requirements"]))
    request = {
        "group": context["group"], "requirements": clauses, "proposal": check["criterion"],
        "targets": context["targets"], "instruction": context["instruction"],
        "test_language": context["test_language"], "source_language": context["source_language"],
        "source_excerpts": context["source_excerpts"], "feedback": feedback,
        "accepted": [p["criterion"][:240] for p in ranked[:10]],
    }
    if "probe" in context:
        request["finding"] = context["probe"]["finding"]
    if context["test_language"] == "python":
        request.update(public_python_context(context), **scenario_scope(context))
    if observations:
        request["original_observations"] = observations
    answer = ask("review_test_design", request, REVISION, output=480)
    check_schema(answer, REVISION)
    if answer["decision"] == "reject":
        raise CaseError("необоснованный сценарий: " + answer["reason"][:400])
    if not all(answer[key].strip() for key in ("measurement", "expected", "reason")):
        raise CaseError("укажи наблюдение, ожидаемый исход и обоснование")
    if answer["decision"] == "keep":
        answer = {**answer, "criterion": check["criterion"]}
    return answer


def design_check(ask, context: dict, peers: list[dict], *, python: bool, feedback: str = "",
                 observations: list[str] | None = None, writer_failure: bool = False) -> dict:
    """The requirement and group are fixed by the caller, never copied from a model answer."""
    check = context["check"]
    clauses = check["requirements"]
    if not clauses or any(not clause.strip() for clause in clauses):
        raise CaseError("проверка без привязки к публичному требованию")
    criterion = check["criterion"].strip()
    observations = observations_for(clauses, criterion, observations or [])
    if feedback:
        answer = revise_design(ask, context, peers, feedback, observations or [])
        if writer_failure and observations and not set(observations) <= set(answer["observations"]):
            # A broken script does not invalidate the original obligation.
            # Never substitute a simpler problem when changing the writer's strategy.
            return design_check(ask, context, peers, python=python, observations=observations)
        criterion = answer["criterion"].strip()
    else:
        # Audit findings and repairs may not have a typed plan. Let their script
        # reviewer decide how the obligation is measured, without inventing tags.
        modes = observations or (["exception"] if extra_exceptions(criterion, "") else [])
        if not observations and criterion_expectation(criterion):
            modes = ["result"]
        answer = {"criterion": criterion, "decision": "keep", "observations": list(dict.fromkeys(modes)),
                  "measurement": criterion, "expected": criterion_expectation(criterion) or "", "reason": ""}
        check_schema(answer, DESIGN)
    if not criterion or len(criterion) > 600:
        raise CaseError("нужен короткий конкретный критерий")
    normalized = " ".join(criterion.split())
    if "probe" not in context and any(normalized == " ".join(p["criterion"].split()) for p in peers):
        raise CaseError("критерий уже принят, выбери другой различимый случай")
    if context["group"] == "fail_to_pass" and extra_exceptions(criterion, "\n".join(clauses)):
        raise CaseError("исключение для этого условия отсутствует в публичной норме")
    grounded = observations_for(clauses, criterion, answer["observations"])
    if feedback:
        # A revision can change the example, but cannot discard a required
        # measurement just because its implementation was difficult.
        required = set(observations) - {"result", "behavior"}
        grounded.extend(mode for mode in observations if mode in required and mode not in grounded)
    answer = {**answer, "observations": grounded}
    if python and (scenario := python_call_scenario(criterion, context["source_excerpts"])):
        validate_call(scenario, context, answer["observations"], peers)
        if "result" in answer["observations"] and (expression := criterion_expectation(criterion)):
            stated, derived = constant(expression), constant(answer["expected"])
            if stated is not NotImplemented and derived is not NotImplemented and stated != derived:
                raise CaseError("ожидание в критерии противоречит расчёту, исправь пример до написания кода")
    return {**answer, "criterion": criterion}


def verify_script(ask, context: dict, *, python: bool, finding: dict | None = None) -> dict:
    """Review the rendered script, including scripts compiled from a literal expectation."""
    check = context["check"]
    code = check["code"]
    if python:
        validate_observations(context, code, python_call_observation(code, direct=True))
        return review_probe(ask, context, code, finding=finding)
    lines = {str(i): line.strip() for i, line in enumerate(code.splitlines(), 1) if line.strip()}
    # Keep imports and setup visible for interface review, but they cannot be
    # cited as an assertion. Other languages still require semantic review.
    sites = [key for key, line in lines.items() if line.strip(" {}();")
             and not line.startswith(("//", "/*", "#", "--", "import ", "package "))]
    if not sites:
        raise CaseError("тест не содержит исполняемого наблюдения")
    schema = record(verdict={**STRING, "enum": ["missing", "supported"]},
                    line={**STRING, "enum": ["", *sites]}, reason=STRING)
    request = {
        "instruction": context["instruction"], "requirements": check["requirements"], "group": context["group"],
        "targets": context["targets"], "test_language": context["test_language"],
        "source_excerpts": context["source_excerpts"], "design": context["design"],
        "finding": finding or {"criterion": check["criterion"]}, "lines": lines,
    }
    answer = ask("review_test_script", request, schema, output=360)
    check_schema(answer, schema)
    if answer["verdict"] != "supported":
        raise CaseError("тест не доказывает требование: " + answer["reason"][:400])
    if not answer["line"] or not answer["reason"].strip():
        raise ModelError("для подтверждения укажи строку утверждения и обоснование", "model_schema")
    line = lines[answer["line"]]
    if "BKAS_CHECK_PASSED" in line and "BKAS_CHECK_FAILED" not in line:
        raise CaseError("маркер успеха сам по себе не доказывает требование")
    return {"check": check["id"], "sha256": json_digest(code), "assertion": line, **answer}
