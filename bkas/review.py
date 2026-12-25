"""Compile public JSON report constraints into executable review assertions."""

from dataclasses import dataclass, field
import json
from pathlib import PurePosixPath
import re

from .checks import (
    MAX_REVIEW_FINDINGS, MAX_REVIEW_PHRASE_GROUPS, MAX_REVIEW_PHRASES,
    REVIEW_FIELDS, REVIEW_LENGTH_OPERATIONS, REVIEW_VALUE_KIND, explicit_review_alternatives,
    review_assertions, review_field_values,
    review_words,
    review_spec, review_typed_value,
)
from .inputs import CaseError
from .ollama import STRING, STRINGS, record
from .report_schema import local_reference, validate_supported_schema
from .source_contract import fragments


JSON_BLOCK = re.compile(r"(?ims)^[ \t]*```json[ \t]*\n(.*?)^[ \t]*```[ \t]*$")
CHARACTERS = re.compile(r"(?:at least|minimum|не менее|минимум)\s+(\d+)\s+(?:characters?\b|символ\w*)", re.I)
RECORD_UNITS = r"(?:entries|items|records|запис\w*|элемент\w*)\b"
PROSE_COUNTS = {
    "min_length": re.compile(rf"\b(?:at least|minimum|не менее|минимум)\s+([0-9]+)\s+{RECORD_UNITS}", re.I),
    "max_length": re.compile(rf"\b(?:at most|maximum|не более|максимум)\s+([0-9]+)\s+{RECORD_UNITS}", re.I),
    "length": re.compile(rf"\b(?:exactly|ровно)\s+([0-9]+)\s+{RECORD_UNITS}", re.I),
}
SYMBOL_COUNTS = re.compile(r"(?<![<>=!])([<>]=?|==?|≥|≤)\s*([0-9]+)(?![\w]|[.,][0-9])")
COUNT_SUBJECT = re.compile(
    r"\b(?:len|size|length|count|number of|количеств\w*|число|длин\w*)\b", re.I,
)
SYMBOL_BOUND = {
    ">=": ("min_length", 0), "≥": ("min_length", 0), ">": ("min_length", 1),
    "<=": ("max_length", 0), "≤": ("max_length", 0), "<": ("max_length", -1),
    "=": ("length", 0), "==": ("length", 0),
}
COUNT_CLAUSES = re.compile(r"(?<=[.!?;])\s+|,\s+(?:and|и)\s+", re.I)
COUNT_NON_NORMATIVE_HEADING = re.compile(r"\b(?:examples?|samples?|input|request|пример\w*|входн\w*)\b", re.I)
UNIQUE = re.compile(r"\b(?:unique|distinct|no duplicates|without duplicates|уникальн\w*|без повтор\w*)\b", re.I)
PRESENCE = re.compile(r"\b(?:contains? (?:a |an |at least one )?(?:record|entry|item)|"
                      r"at least one (?:record|entry|item)|хотя бы одн\w+ запис\w*|"
                      r"содержит\s+запис\w*|содержит\s+элемент\w*)\b", re.I)
IGNORE_CASE = re.compile(r"case[- ]insensitive|ignoring case|without regard to case|без уч[её]та регистра", re.I)
STRICT_CASE = re.compile(r"case[- ]sensitive|with regard to case|с уч[её]том регистра|not case[- ]insensitive", re.I)
FIELD_TERMS = {"element": r"(?<!\w)имен\w*\s+элемент\w*(?!\w)"}
ENUM_HEADING = re.compile(r"allowed values|permitted values|допустим\w* значени\w*", re.I)
MANDATORY = re.compile(r"\b(?:must|required|shall|needs? to|долж\w*|обязатель\w*|все|всех)\b", re.I)
PERMISSIVE = re.compile(r"\b(?:may be|may contain|can be|can contain|optional|может|можно|необязатель\w*)\b", re.I)
SCHEMA_CRITERION = re.compile(r"\b(?:json schema|schema of the (?:review|report)|схем\w* (?:json|отч[её]т\w*))\b", re.I)
FINDING_OBLIGATION = re.compile(
    r"\b(?:identify|find|explain|describe|attribute|locate|выяв\w*|объясн\w*|опиш\w*|привяж\w*)\b"
    r"[^.!?;]{0,100}\b(?:findings?|defects?|issues?|bugs?|problems?|замечан\w*|дефект\w*|проблем\w*|ошиб\w*|уязвимост\w*)\b"
    r"|\b(?:findings?|defects?|замечан\w*|дефект\w*|проблем\w*)\b"
    r"[^.!?;]{0,100}\b(?:grounded|attributed|source (?:code|lines?)|реальн\w* (?:наход\w*|существ\w*)|"
    r"след\w* из кода|фрагмент\w* код\w*|привяз\w*|исходн\w* код\w*)\b",
    re.I,
)
REVIEW_TYPED_VALUE = record(kind=REVIEW_VALUE_KIND, value=STRING)
MAX_SOURCE_CITATIONS = 6
SOURCE_CITATIONS = {"type": "array", "minItems": 1, "maxItems": MAX_SOURCE_CITATIONS, "items": record(
    file=STRING, line={"type": "integer"}, quote=STRING,
)}
PHRASE_GROUPS = {
    "type": "array", "maxItems": MAX_REVIEW_PHRASE_GROUPS,
    "items": {**STRINGS, "minItems": 2, "maxItems": MAX_REVIEW_PHRASES},
}
UNSUPPORTED_LITERAL = "обязательный текст должен быть явно указан в требованиях"
SOURCE_FRAGMENT_CONDITION = record(
    op={**STRING, "enum": ["source_fragments"]}, names=STRINGS, phrases=PHRASE_GROUPS,
    mechanism=STRING, evidence=SOURCE_CITATIONS,
)
TEXT_REPORT_CONDITION = {"anyOf": [
    record(op={**STRING, "enum": ["contains"]}, value=STRING),
    SOURCE_FRAGMENT_CONDITION,
]}
SOURCE_FINDINGS = {"type": "array", "minItems": 1, "maxItems": MAX_REVIEW_FINDINGS, "items": record(
    matches=REVIEW_FIELDS, choices={"type": "array", "items": record(field=STRING, values=STRINGS)},
    text_fields=STRINGS, phrases=PHRASE_GROUPS, mechanism=STRING, evidence=SOURCE_CITATIONS,
)}
JSON_OPERATION_PARAMETERS = {
    "length": {"count": {"type": "integer"}},
    "min_length": {"count": {"type": "integer"}},
    "max_length": {"count": {"type": "integer"}},
    "all_items_keys": {"fields": STRINGS},
    "distinct_by": {"fields": STRINGS},
    "record_text": {"fields": STRINGS},
    "record_matches": {"matches": REVIEW_FIELDS, "fields": STRINGS},
    "type": {"value": REVIEW_TYPED_VALUE},
    "equals": {"value": REVIEW_TYPED_VALUE},
    "contains": {"value": REVIEW_TYPED_VALUE},
    "json_schema": {},
    "allowed_values": {"fields": STRINGS},
    "source_records": {"minimum": {"type": "integer"}, "findings": SOURCE_FINDINGS},
    "source_value": {"value": STRING, "evidence": SOURCE_CITATIONS},
}
JSON_OPERATIONS = (*JSON_OPERATION_PARAMETERS, "unsupported")


def mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


@dataclass
class ReportContract:
    documents: dict[str, str]
    arrays: dict[tuple[str, ...], set[str]] = field(default_factory=dict)
    text_lengths: dict[tuple[str, ...], dict[str, int]] = field(default_factory=dict)
    paths: set[tuple[str, ...]] = field(default_factory=set)
    casefold: dict[tuple[str, ...], set[str]] = field(default_factory=dict)
    options: dict[tuple[str, ...], dict[str, list]] = field(default_factory=dict)
    comparison_evidence: list[dict] = field(default_factory=list)
    unresolved_comparisons: list[dict] = field(default_factory=list)
    schemas: list[tuple[str, dict]] = field(default_factory=list)

    def __post_init__(self):
        for name, document in self.documents.items():
            blocks = []
            scope = []
            for _, _, text in fragments(document):
                header = re.match(r" {0,3}(#{1,6})\s+([^\n]+)", text)
                if header:
                    level = len(header[1])
                    scope = [(old_level, title) for old_level, title in scope if old_level < level]
                    scope.append((level, header[2]))
                elif not any(
                    re.search(r"\b(?:input|request|входн\w*|запрос\w*)\b", title, re.I) for _, title in scope
                ):
                    blocks.extend((snippet, any(re.search(r"\b(?:example|sample|пример\w*)\b", title, re.I)
                                                for _, title in scope)) for snippet in JSON_BLOCK.findall(text))
            if not blocks and document.lstrip().startswith(("{", "[")):
                blocks = [(document, False)]
            for block, example in blocks:
                try:
                    schema = json.loads(block)
                except (ValueError, RecursionError):
                    continue
                if not example and isinstance(schema, dict) and (
                    "$schema" in schema or (schema.get("type") in ("array", "object") and
                                             ("items" in schema or "properties" in schema))
                ):
                    validate_supported_schema(schema)
                    if all(existing != schema for _, existing in self.schemas):
                        self.schemas.append((name, schema))
                    self.read_schema(schema)
                else:
                    self.read_example(schema)
        for document in self.documents.values():
            self.read_enumerations(document)

    def read_example(self, value, path=()) -> None:
        self.paths.add(path)
        if isinstance(value, dict):
            for key, item in value.items():
                self.read_example(item, (*path, key))
        elif isinstance(value, list):
            fields = self.arrays.setdefault(path, set())
            for record_example in value:
                if isinstance(record_example, dict):
                    fields.update(record_example)
                    for key, item in record_example.items():
                        if isinstance(item, str) and item.startswith("<") and item.endswith(">"):
                            minimum = CHARACTERS.search(item)
                            if minimum:
                                self.add_text_length(path, key, int(minimum[1]))
                            elif "|" in item:
                                options = [part.strip() for part in item[1:-1].split("|")]
                                if all(re.fullmatch(r"[^\W\d][\w.-]*", option) for option in options):
                                    self.options.setdefault(path, {})[key] = options

    def read_schema(self, schema, path=(), root=None) -> None:
        if not isinstance(schema, dict):
            return
        root = schema if root is None else root
        if "$ref" in schema:
            self.read_schema(local_reference(root, schema["$ref"]), path, root)
            return
        self.paths.add(path)
        for key in ("allOf", "anyOf", "oneOf"):
            for branch in schema.get(key, ()):
                self.read_schema(branch, path, root)
        if schema.get("type") == "array" or "items" in schema:
            fields = self.arrays.setdefault(path, set())
            items = schema.get("items")
            if isinstance(items, dict) and "$ref" in items:
                items = local_reference(root, items["$ref"])
            properties = items.get("properties") if isinstance(items, dict) else None
            if isinstance(properties, dict):
                fields.update(properties)
                for key, details in properties.items():
                    minimum = details.get("minLength") if isinstance(details, dict) else None
                    if type(minimum) is int:
                        self.add_text_length(path, key, minimum)
                    if isinstance(details, dict) and isinstance(details.get("enum"), list):
                        self.options.setdefault(path, {})[key] = details["enum"]
            self.read_schema(items, (*path, "*"), root)
            return
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for key, child in properties.items():
                self.read_schema(child, (*path, key), root)

    def add_text_length(self, path: tuple[str, ...], key: str, minimum: int) -> None:
        if minimum > 0:
            fields = self.text_lengths.setdefault(path, {})
            fields[key] = max(fields.get(key, 0), minimum)

    def read_enumerations(self, document: str) -> None:
        parts = re.split(r"(?m)^[ \t]*#{1,6}[ \t]+(.+)$", document)
        for header, section in zip(parts[1::2], parts[2::2]):
            if not ENUM_HEADING.search(header):
                continue
            for line in re.split(r"(?m)^[ \t]*[-*][ \t]+", section):
                entry = re.fullmatch(r"\s*`([^`]+)`([^:\n]*):([\s\S]+)", line)
                if entry is None:
                    continue
                key, qualifier, literals = entry.groups()
                values = re.findall(r"`([^`]+)`", literals)
                if not values or re.sub(r"`[^`]+`|[\s,|]", "", literals):
                    continue
                candidates = [path for path, fields in self.arrays.items() if key in fields]
                named = [path for path in candidates if path and mentions(qualifier, path[-1])]
                if len(candidates) == 1 or re.search(r"\b(?:all|both|обоих|всех)\b", qualifier, re.I):
                    named = named or candidates
                for path in named:
                    self.options.setdefault(path, {})[key] = values

    def comparison_documents(self) -> dict[str, str]:
        return {
            name: text for name, text in self.documents.items() if IGNORE_CASE.search(" ".join(text.split()))
        }

    @staticmethod
    def field_mentioned(text: str, key: str) -> bool:
        name = key.casefold()
        english = text.casefold()
        return (
            any(mentions(english, spelling) for spelling in (name, name + "s", name + "es"))
            or (key in FIELD_TERMS and re.search(FIELD_TERMS[key], text, re.I) is not None)
        )

    def comparison_rules(self) -> list[dict]:
        rules = []
        for source, document in self.documents.items():
            for start, end, quote in fragments(document):
                if quote.startswith(("```", "~~~")):
                    continue
                for sentence in re.split(r"(?<=[.!?])\s+", " ".join(quote.split())):
                    if not IGNORE_CASE.search(sentence) or STRICT_CASE.search(sentence):
                        continue
                    paths = [path for path in self.arrays if path and mentions(sentence, path[-1])]
                    match_paths = paths or list(self.arrays)
                    fields = sorted({
                        key for path in match_paths for key in self.arrays[path] if self.field_mentioned(sentence, key)
                    })
                    candidates = [
                        (path, key) for path in match_paths for key in fields if key in self.arrays[path]
                    ]
                    # Several named fields or a clause with an exception need separate, explicit bindings.
                    ambiguous = len(fields) != 1 or re.search(r"\b(?:except|other than|кроме|исключая)\b", sentence, re.I)
                    rules.append({
                        "source": source, "lines": [start, end], "quote": sentence,
                        "fields": fields, "candidates": candidates, "ambiguous": bool(ambiguous),
                    })
        return rules

    def infer_comparison(self) -> None:
        self.unresolved_comparisons = []
        self.comparison_evidence = []
        self.casefold = {}
        for rule in self.comparison_rules():
            if rule["ambiguous"] or not rule["candidates"]:
                self.unresolved_comparisons.append(rule)
                continue
            for path, key in rule["candidates"]:
                self.casefold.setdefault(path, set()).add(key)
                self.comparison_evidence.append({
                    "path": path, "field": key, "source": rule["source"], "lines": rule["lines"], "quote": rule["quote"],
                })

    def apply_comparison(self, bindings: list[dict]) -> None:
        rules = self.comparison_rules()
        casefold = {path: set(keys) for path, keys in self.casefold.items()}
        proposals = {}
        for binding in bindings:
            path, key = tuple(binding["path"]), binding["field"]
            quote = " ".join(binding["quote"].split())
            proofs = [
                rule for rule in rules if (path, key) in rule["candidates"]
                and quote and quote in rule["quote"] and IGNORE_CASE.search(quote)
                and self.field_mentioned(quote, key)
            ]
            if not proofs:
                raise CaseError(f"режим сравнения {list(path)}/{key} без учёта регистра не подтверждён: {quote!r}")
            if any(rule["ambiguous"] for rule in proofs):
                raise CaseError(f"нужна однозначная область сравнения для {list(path)}/{key}: {quote!r}")
            casefold.setdefault(path, set()).add(key)
            for rule in proofs:
                proposals[(path, key)] = {
                    "path": path, "field": key, "source": rule["source"], "lines": rule["lines"], "quote": quote,
                }
        missing = [
            rule for rule in rules if rule["ambiguous"] or not rule["candidates"]
            or any(key not in casefold.get(path, ()) for path, key in rule["candidates"])
        ]
        if missing:
            proof = missing[0]
            raise CaseError(f"не разрешено правило сравнения из {proof['source']} {proof['lines']}: {proof['quote']!r}")
        self.unresolved_comparisons = []
        self.comparison_evidence.extend(proposals.values())
        self.casefold = casefold

    def array_for(self, criterion: str) -> tuple[str, ...] | None:
        arrays = {path: keys for path, keys in self.arrays.items() if "*" not in path}
        named = [path for path in arrays if path and mentions(criterion, path[-1])]
        if len(named) == 1:
            return named[0]
        if named:
            return None
        matches = [path for path, keys in arrays.items() if any(mentions(criterion, key) for key in keys)]
        if len(matches) == 1:
            return matches[0]
        if not matches and set(self.arrays) == {()}:
            return ()
        return None

    def fields_for(self, path: tuple[str, ...], criterion: str) -> list[str]:
        return sorted(key for key in self.arrays.get(path, ()) if mentions(criterion, key))

    def record_literals(self, path: tuple[str, ...], criterion: str) -> dict:
        literals = {}
        for key in self.fields_for(path, criterion):
            assignment = re.search(
                rf"(?<!\w)[`\"]?{re.escape(key)}[`\"]?\s*[=:]\s*([`'\"])(.*?)\1",
                criterion,
            )
            if assignment and self.has_relation(path, key, assignment[2]):
                literals[key] = assignment[2]
        if PRESENCE.search(criterion):
            for key, options in self.options.get(path, {}).items():
                named = [value for value in options if isinstance(value, str) and mentions(criterion, value)]
                if key not in literals and len(named) == 1 and self.has_relation(path, key, named[0]):
                    literals[key] = named[0]
        return literals

    def has_relation(self, path: tuple[str, ...], key: str, value) -> bool:
        literal = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if not literal:
            literal = '""'
        for document in self.documents.values():
            for _, _, quote in fragments(document):
                row = " ".join(quote.split())
                if not MANDATORY.search(row) or PERMISSIVE.search(row) or not mentions(row, literal):
                    continue
                if path and not mentions(row, path[-1]):
                    continue
                keys = [field for field in self.arrays.get(path, ()) if self.field_mentioned(row, field)]
                if key in keys or (
                    not keys and path and key in self.options.get(path, {})
                    and any(type(option) is type(value) and option == value for option in self.options[path][key])
                ):
                    return True
        return False

    def has_literal(self, value) -> bool:
        if value == "":
            return any('""' in text or "''" in text for text in self.documents.values())
        literal = value if isinstance(value, str) else json.dumps(value)
        return any(mentions(text, literal) for text in self.documents.values())

    def record_match(self, path: tuple[str, ...], values: dict, text: dict) -> dict:
        return {"values": values, "text": text, "ignore_case": sorted(self.casefold.get(path, set()) & values.keys())}

    def record_counts(self, text: str, path: tuple[str, ...]) -> set[tuple[str, int]]:
        counts = set()
        for clause in COUNT_CLAUSES.split(" ".join(text.split())):
            if self.array_for(clause) != path:
                continue
            for operation, pattern in PROSE_COUNTS.items():
                counts.update((operation, int(match[1])) for match in pattern.finditer(clause))
            if self.fields_for(path, clause):
                continue
            for match in SYMBOL_COUNTS.finditer(clause):
                subject = clause[:match.start()].rstrip(" `")
                explicit_array = bool(path) and re.search(rf"(?<!\w){re.escape(path[-1])}$", subject) is not None
                if COUNT_SUBJECT.search(subject) or explicit_array:
                    operation, offset = SYMBOL_BOUND[match[1]]
                    count = int(match[2]) + offset
                    if count >= 0:
                        counts.add((operation, count))
        return counts

    def declared_record_counts(self, path: tuple[str, ...]) -> set[tuple[str, int]]:
        counts = set()
        for document in self.documents.values():
            scope = []
            for _, _, quote in fragments(document):
                text = quote.lstrip()
                if heading := re.match(r"(#{1,6})\s+(.+)", text):
                    level = len(heading[1])
                    scope = [(parent, example) for parent, example in scope if parent < level]
                    scope.append((level, bool(COUNT_NON_NORMATIVE_HEADING.search(heading[2]))))
                elif not text.startswith(("```", "~~~")) and not any(example for _, example in scope):
                    counts.update(self.record_counts(text, path))
        return counts

    def compile_public(self, criterion: str) -> dict | None:
        if self.schemas and SCHEMA_CRITERION.search(criterion):
            return {"assertions": [
                {"path": [], "op": "json_schema", "expected": schema} for _, schema in self.schemas
            ]}
        path = self.array_for(criterion)
        if path is None:
            return None
        fields = self.fields_for(path, criterion)
        allowed = explicit_review_alternatives(criterion)
        if allowed is not None and len(fields) == 1 and all(self.has_literal(value) for value in allowed):
            key = fields[0]
            public_options = self.options.get(path, {}).get(key)
            if public_options is not None and {json.dumps(value) for value in allowed} != {json.dumps(value) for value in public_options}:
                raise CaseError("список в критерии расходится с публичным набором допустимых значений")
            op = "all_items_values_in_casefold" if key in self.casefold.get(path, ()) else "all_items_values_in"
            return review_spec(list(path), op, {key: allowed})
        if UNIQUE.search(criterion) and not PRESENCE.search(criterion) and len(fields) == 1:
            return review_spec(list(path), "distinct_by", fields)
        counts = self.record_counts(criterion, path)
        if counts and not fields and counts <= self.declared_record_counts(path):
            return {"assertions": [
                {"path": list(path), "op": op, "expected": count} for op, count in sorted(counts)
            ]}
        lengths = {key: self.text_lengths[path][key] for key in fields if key in self.text_lengths.get(path, {})}
        literals = self.record_literals(path, criterion)
        if literals and PRESENCE.search(criterion):
            return review_spec(list(path), "record_matches", self.record_match(path, literals, lengths))
        if lengths and CHARACTERS.search(criterion) and not PRESENCE.search(criterion):
            return review_spec(list(path), "record_text", lengths)
        return None

    def model_operations(self, criterion: str) -> list[str]:
        if PRESENCE.search(criterion):
            return ["record_matches", "source_records", "unsupported"]
        if UNIQUE.search(criterion):
            return ["distinct_by", "unsupported"]
        return list(JSON_OPERATIONS)

    def model_schema(self, criterion: str | None, *, revision: bool = False) -> dict:
        operations = JSON_OPERATIONS if revision or criterion is None else self.model_operations(criterion)
        revision_fields = {"criterion": STRING} if revision else {}
        candidates = [
            record(op={**STRING, "enum": [operation]}, path=STRINGS, **JSON_OPERATION_PARAMETERS[operation],
                   **revision_fields)
            if operation != "unsupported" else record(op={**STRING, "enum": ["unsupported"]})
            for operation in operations
            if (operation != "json_schema" or self.schemas)
            and (operation != "allowed_values" or self.options)
            and (operation != "source_records" or any(self.arrays.values()))
        ]
        return {"anyOf": candidates}

    def known_path(self, path: tuple[str, ...]) -> bool:
        if path in self.paths:
            return True
        if any(
            len(path) == len(candidate) and all(
                item == expected or (expected == "*" and re.fullmatch(r"0|[1-9][0-9]*", item))
                for item, expected in zip(path, candidate)
            ) for candidate in self.paths
        ):
            return True
        for index, segment in enumerate(path):
            if path[:index] not in self.arrays or not re.fullmatch(r"0|[1-9][0-9]*", segment):
                continue
            suffix = path[index + 1:]
            return not suffix or (len(suffix) == 1 and suffix[0] in self.arrays[path[:index]])
        return False

    def compile_text(self, raw: dict, excerpts: dict[str, str]) -> dict:
        if raw["op"] == "contains":
            value = raw["value"]
            if not value.strip() or not self.has_literal(value):
                raise CaseError(UNSUPPORTED_LITERAL)
            return review_spec([], "contains", value)
        citations = verified_source_citations(raw["evidence"], excerpts)
        names = raw["names"]
        if not names or not all(source_identity(name, citations) for name in names):
            raise CaseError("названия в проверке текста должны следовать из цитат исходника")
        encoded = review_spec([], "source_fragments", {"names": names, "phrases": raw["phrases"]})
        encoded["source_evidence"] = [source_explanation(raw, citations, names)]
        review_assertions(encoded)
        return encoded

    def compile_source_records(self, path: tuple[str, ...], raw: dict, excerpts: dict[str, str]) -> dict:
        if path not in self.arrays:
            raise CaseError("для замечаний нужен объявленный массив отчёта")
        minimum = raw["minimum"]
        if minimum > 1 and not {("min_length", minimum), ("length", minimum)} & self.declared_record_counts(path):
            raise CaseError("число обязательных замечаний должно следовать из требований к этому массиву")
        findings, evidence = [], []
        for finding in raw["findings"]:
            citations = verified_source_citations(finding["evidence"], excerpts)
            values = review_field_values("item_includes", finding["matches"])
            choices = {item["field"]: item["values"] for item in finding["choices"]}
            text_fields, phrases = finding["text_fields"], finding["phrases"]
            fields = {*values, *choices, *text_fields}
            if not fields <= self.arrays[path] or len(choices) != len(finding["choices"]) or values.keys() & choices.keys():
                raise CaseError("поля замечания должны быть объявлены в формате и однозначно связаны")
            if not values or not all(source_identity(value, citations) for value in values.values()):
                raise CaseError("значения для привязки замечания должны совпадать с именами в цитируемом исходнике")
            options = self.options.get(path, {})
            if any(key in options and value not in options[key] for key, value in values.items()):
                raise CaseError("имя из исходника отсутствует среди допустимых значений поля отчёта")
            for key, alternatives in choices.items():
                declared = options.get(key, [])
                if not alternatives or not set(alternatives) <= set(value for value in declared if isinstance(value, str)):
                    raise CaseError("категории замечания должны входить в публичный список для его поля")
            if len(text_fields) != len(set(text_fields)) or set(text_fields) & (values.keys() | choices.keys()):
                raise CaseError("для текста нужны разные поля объяснения")
            if choices and not phrases:
                raise CaseError("типизация замечания требует признаков содержания, связанных с той же записью")
            findings.append({
                "values": values, "choices": choices, "text_fields": text_fields, "phrases": phrases,
                "ignore_case": sorted(self.casefold.get(path, set()) & (values.keys() | choices.keys())),
                "text": {key: minimum for key, minimum in self.text_lengths.get(path, {}).items() if key in text_fields},
            })
            evidence.append(source_explanation(finding, citations, values.values()))
        encoded = review_spec(list(path), "source_records", {"minimum": minimum, "findings": findings})
        encoded["source_evidence"] = evidence
        review_assertions(encoded)
        return encoded

    def compile_model(
        self, raw: dict, criterion: str | None, excerpts: dict[str, str] | None = None,
    ) -> dict:
        op = raw["op"]
        if op == "unsupported" or (criterion is not None and op not in self.model_operations(criterion)):
            raise CaseError("критерий не выражен поддерживаемой операцией проверки отчёта")
        if op == "source_records":
            path = tuple(raw["path"])
            expected = self.array_for(criterion) if criterion is not None else None
            if expected is not None and path != expected:
                raise CaseError("путь замечаний не совпадает с массивом, указанным в критерии")
            return self.compile_source_records(path, raw, excerpts or {})
        if op == "source_value":
            path, value = raw["path"], raw["value"]
            citations = verified_source_citations(raw["evidence"], excerpts or {})
            if not self.known_path(tuple(path)) or not source_identity(value, citations):
                raise CaseError("путь должен быть объявлен, значение должно следовать из цитаты исходника")
            encoded = review_spec(path, "equals", value)
            encoded["source_evidence"] = [{"citations": citations}]
            return encoded
        if op == "json_schema":
            if raw["path"] or not self.schemas:
                raise CaseError("нужна публичная JSON Schema для отчёта целиком")
            return {"assertions": [{"path": [], "op": op, "expected": schema} for _, schema in self.schemas]}
        raw = {"fields": [], "count": 0, "matches": [], "value": {"kind": "null", "value": "null"}} | raw
        path, fields, count = tuple(raw["path"]), raw["fields"], raw["count"]
        record_ops = {"record_matches", "record_text", "all_items_keys", "distinct_by", "allowed_values"}
        expected_path = self.array_for(criterion) if criterion is not None else None
        if self.paths and not self.known_path(path):
            raise CaseError("путь проверки отсутствует в публичном JSON-формате")
        if self.arrays and op in record_ops and path not in self.arrays:
            raise CaseError("для проверки записей нужен путь к массиву")
        if expected_path is not None and op in record_ops | REVIEW_LENGTH_OPERATIONS and path != expected_path:
            raise CaseError("путь проверки не совпадает с массивом, указанным в критерии")
        if (
            (op != "record_matches" and raw["matches"])
            or (op not in record_ops and fields) or (op not in REVIEW_LENGTH_OPERATIONS and count)
            or (op not in {"type", "equals", "contains"} and raw["value"] != {"kind": "null", "value": "null"})
        ):
            raise CaseError("параметры условия не соответствуют выбранной операции")
        values = review_field_values("item_includes", raw["matches"])
        if self.arrays.get(path) and not set(fields + list(values)) <= self.arrays[path]:
            raise CaseError("условие ссылается на отсутствующее поле записи")
        if op == "record_matches":
            required = self.record_literals(path, criterion) if criterion is not None else {}
            if any(not self.has_relation(path, key, value) for key, value in values.items()):
                raise CaseError("сравнение записи содержит связь поля и значения без подтверждения в публичных требованиях")
            if any(values.get(key) != value for key, value in required.items()):
                raise CaseError("сравнение записи пропустило явно требуемое значение")
            # Empty literals are meaningful only when the criterion explicitly requires them.
            if any(value == "" and required.get(key) != "" for key, value in values.items()):
                raise CaseError("пустая строка в сравнении не должна подменять проверку описания")
            result = self.record_match(path, values, {
                key: self.text_lengths[path][key] for key in fields if key in self.text_lengths.get(path, {})
            })
        elif op == "record_text":
            result = self.text_lengths.get(path, {})
            if not fields or not set(fields) <= result.keys():
                raise CaseError("минимальная длина текста должна быть задана публичным контрактом")
            result = {key: result[key] for key in fields}
        elif op == "allowed_values":
            options = self.options.get(path, {})
            if len(fields) != 1 or fields[0] not in options:
                raise CaseError("у поля нет объявленного списка допустимых значений")
            key = fields[0]
            op = "all_items_values_in_casefold" if key in self.casefold.get(path, ()) else "all_items_values_in"
            result = {key: options[key]}
        elif op in {"all_items_keys", "distinct_by"}:
            result = fields
        elif op in REVIEW_LENGTH_OPERATIONS:
            bound = (op, count)
            known = self.record_counts(criterion, path) if criterion is not None else set()
            if bound not in self.declared_record_counts(path):
                raise CaseError("количество записей не подтверждено для этого массива")
            if known and known != {bound}:
                raise CaseError("проверка количества изменила явно заданную границу")
            if criterion is not None and not known and not COUNT_SUBJECT.search(criterion):
                raise CaseError("проверка количества не соответствует заявленному критерию")
            result = count
        else:
            result = review_typed_value(raw["value"]["kind"], raw["value"]["value"])
            if op in {"equals", "contains"} and (
                not self.has_literal(result)
                or (criterion is not None and not mentions(criterion, result if isinstance(result, str) and result else json.dumps(result)))
            ):
                raise CaseError("ожидаемое значение результата не подтверждено критериями и публичными материалами")
        check = review_spec(list(path), op, result)
        review_assertions(check)
        return check


def verified_source_citations(citations: list[dict], excerpts: dict[str, str]) -> list[dict]:
    if not 1 <= len(citations) <= MAX_SOURCE_CITATIONS:
        raise CaseError("для замечания нужны цитаты исходника")
    verified = []
    for citation in citations:
        path, line, quote = citation["file"], citation["line"], citation["quote"].strip()
        numbered_line = f"{line}: "
        if line < 1 or not quote or not any(
            row.startswith(numbered_line) and row[len(numbered_line):].strip() == quote
            for row in excerpts.get(path, "").splitlines()
        ):
            raise CaseError(f"цитата не совпадает с исходником {path}:{line}")
        proof = {**citation, "quote": quote}
        if proof not in verified:
            verified.append(proof)
    return verified


def source_identity(value, citations: list[dict]) -> bool:
    return isinstance(value, str) and bool(review_words(value)) and any(
        value in {item["file"], PurePosixPath(item["file"]).name} or mentions(item["quote"], value)
        for item in citations
    )


def source_explanation(finding: dict, citations: list[dict], names) -> dict:
    mechanism = finding["mechanism"].strip()
    if finding["phrases"] and (
        not review_words(mechanism) or mechanism in names
        or not any(mechanism in citation["quote"] for citation in citations)
    ):
        raise CaseError("для объяснения нужен фрагмент конструкции из процитированного исходника")
    return {"mechanism": mechanism, "citations": citations}


def verified_finding_count(condition: dict, excerpts: dict[str, str]) -> int:
    """Count findings the predicate cannot satisfy with names or format alone."""
    assertions = review_assertions(condition)
    evidence = condition.get("source_evidence")
    if len(assertions) != 1 or not isinstance(evidence, list):
        return 0
    _, operation, expected = assertions[0]
    if operation == "source_records":
        findings = expected["findings"]
        observations = [(item["values"].values(), item["phrases"]) for item in findings]
        minimum = expected["minimum"]
    elif operation == "source_fragments":
        observations = [(expected["names"], expected["phrases"])]
        minimum = 1
    else:
        return 0
    if len(evidence) != len(observations):
        return 0
    verified = 0
    for (names, phrases), proof in zip(observations, evidence, strict=True):
        if not phrases or not isinstance(proof, dict) or not isinstance(proof.get("mechanism"), str):
            continue
        try:
            citations = verified_source_citations(proof["citations"], excerpts)
            source_explanation({"mechanism": proof["mechanism"], "phrases": phrases}, citations, names)
        except (CaseError, KeyError, TypeError, AttributeError):
            continue
        if all(source_identity(name, citations) for name in names):
            verified += 1
    return max(0, minimum - (len(observations) - verified))
