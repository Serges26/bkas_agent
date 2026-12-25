"""Conservative lower bounds on what evidence a single public clause needs."""

import re


# Concepts, not API names. Only explicit obligations in the cited clause can
# upgrade an ordinary result. The suite audit still handles implicit properties.
_SIGNALS = {
    "relative_order": r"\brelative order\b|\border of (?:equal|equivalent|tied)\b|"
                      r"\b(?:equal|equivalent|tied)\b.{0,70}\b(?:original|input|same) order\b|"
                      r"относительн\w* поряд\w*|(?:равн\w*|одинаков\w*).{0,70}(?:исходн|прежн|первоначальн)\w* поряд\w*",
    "interaction": r"\b(?:only|solely|exclusively)\b.{0,35}\b(?:operator|protocol|method)s?\b|"
                   r"\b(?:operator|protocol|method)\b.{0,25}\bonly\b|"
                   r"(?:только|исключительно)\s+(?:через\s+|с помощью\s+)?(?:оператор|метод|протокол)\w*",
    "cost": r"\b(?:number|count|maximum|limit) of (?:\w+ ){0,2}(?:calls|operations|comparisons|requests)\b|"
            r"(?:at most|at least|exactly|no more than|ровно|не более|не менее|количество|число)"
            r".{0,55}\b(?:calls?|operations?|comparisons?|requests?|вызов\w*|операци\w*|сравнени\w*|запрос\w*)\b",
    "state": r"\b(?:without (?:modifying|mutating|changing)|(?:unchanged|unmodified|unmutated)|"
             r"(?:must not|do not|does not) (?:modify|mutate|change))\b|"
             r"\bне (?:изменя\w*|меня\w*|мутир\w*)\b|\bбез изменени\w*\b",
    "identity": r"\b(?:same|distinct|separate|new|fresh) (?:object|instance|reference|copy|list|array|dict)\b|"
                r"\b(?:нов\w*|отдельн\w*) (?:объект\w*|экземпляр\w*|копи\w*|спис\w*|массив\w*)\b|"
                r"\b(?:тот же объект|та же ссылка)\b",
}


def observations_for(clauses: list[str], criterion: str, proposed: list[str]) -> list[str]:
    """Route by the claim being made, never by a whole task or a language profile."""
    modes = list(dict.fromkeys(proposed))
    if len(clauses) != 1 or set(modes) & {"source", "exception"}:
        return modes
    clause = " ".join(clauses[0].replace(chr(96), "").split())
    signals = [k for k, pattern in _SIGNALS.items() if re.search(pattern, clause, re.I)]
    # A returned statistic or an unchanged return value need not be a
    # constraint on the implementation or on observable side effects.
    if "cost" in signals and re.search(
        r"\b(?:returns?|reports?|outputs?|возвра\w*|верн\w*|вывод\w*)\s+(?:the\s+)?(?:number|count|количество|число)\b",
        clause, re.I,
    ):
        signals.remove("cost")
    if "state" in signals and re.fullmatch(
        r"[-* ]*(?:returns?|возвра\w*|верн\w*)\s+(?:[\w-]+\s+){1,4}(?:unchanged|без изменений)[.!]?", clause, re.I,
    ):
        signals.remove("state")
    if not signals:
        return modes
    # In a compound clause avoid attributing unrelated claims to every example.
    claimed = [k for k in signals if re.search(_SIGNALS[k], criterion, re.I)]
    if signals == ["state"] and re.search(r"\b(?:and|и|а)\b|;", clause, re.I):
        signals = claimed
    elif len(signals) > 1 and set(signals) != {"state", "identity"}:
        signals = claimed
    if not signals:
        return modes
    if set(modes) <= {"behavior", "result"}:
        modes = []
    return list(dict.fromkeys([*modes, *signals]))


def proof_obligations(context: dict, finding: dict | None = None) -> list[str]:
    check = context["check"]
    modes = context.get("design", {}).get("observations", [])
    criterion = (finding or {}).get("criterion", check["criterion"])
    return observations_for(check["requirements"], criterion, modes)
