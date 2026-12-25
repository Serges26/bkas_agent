"""A bounded, offline subset of JSON Schema for public review-report structure."""

from .inputs import CaseError


_TYPES = {
    "null": (type(None),), "boolean": (bool,), "integer": (int,), "number": (int, float),
    "string": (str,), "array": (list,), "object": (dict,),
}
_DIALECTS = {
    "http://json-schema.org/draft-07/schema", "https://json-schema.org/draft/2019-09/schema",
    "https://json-schema.org/draft/2020-12/schema",
}
_ANNOTATIONS = {"$schema", "$id", "$comment", "title", "description", "examples", "default"}
_MAPS = {"properties", "$defs", "definitions"}
_BOUNDARIES = {"minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"}
_COMBINATORS = {"allOf", "anyOf", "oneOf"}


def local_reference(root, reference):
    if not isinstance(reference, str) or not reference.startswith("#/"):
        raise ValueError(f"неподдерживаемая ссылка схемы {reference!r}")
    node = root
    for token in reference[2:].split("/"):
        node = node[token.replace("~1", "/").replace("~0", "~")]
    return node


def validate_supported_schema(schema) -> None:
    def visit(node, path, seen=()):
        if type(node) is bool:
            return
        if not isinstance(node, dict):
            raise CaseError(f"JSON Schema {path}: ожидался объект или логическое значение")
        known = _ANNOTATIONS | _MAPS | _BOUNDARIES | _COMBINATORS | {
            "type", "required", "items", "additionalProperties", "enum", "const", "$ref",
        }
        if unknown := set(node) - known:
            raise CaseError(f"JSON Schema {path}: неподдерживаемые ограничения {', '.join(sorted(unknown))}")
        if "$schema" in node and (
            not isinstance(node["$schema"], str) or node["$schema"].rstrip("#") not in _DIALECTS
        ):
            raise CaseError(f"JSON Schema {path}: неподдерживаемый диалект {node['$schema']!r}")
        if "$ref" in node:
            reference = node["$ref"]
            try:
                target = local_reference(schema, reference)
            except (TypeError, KeyError, ValueError):
                raise CaseError(f"JSON Schema {path}: не разрешена локальная ссылка {reference!r}") from None
            if reference in seen:
                raise CaseError(f"JSON Schema {path}: рекурсивная ссылка {reference!r} не поддерживается")
            if set(node) - (_ANNOTATIONS | {"$ref"}):
                raise CaseError(f"JSON Schema {path}: ограничения рядом с $ref требуют уточнения диалекта")
            visit(target, reference, (*seen, reference))
        if "type" in node:
            names = node["type"] if isinstance(node["type"], list) else [node["type"]]
            if not names or any(not isinstance(name, str) or name not in _TYPES for name in names):
                raise CaseError(f"JSON Schema {path}: неизвестный тип {node['type']!r}")
        if "required" in node and (
            not isinstance(node["required"], list) or not all(isinstance(name, str) for name in node["required"])
        ):
            raise CaseError(f"JSON Schema {path}: required должен быть списком имён")
        if "enum" in node and (not isinstance(node["enum"], list) or not node["enum"]):
            raise CaseError(f"JSON Schema {path}: enum должен быть непустым массивом")
        for key in node.keys() & _BOUNDARIES:
            if type(node[key]) is not int or node[key] < 0:
                raise CaseError(f"JSON Schema {path}/{key}: ожидается неотрицательное целое число")
        for key in node.keys() & _MAPS:
            if not isinstance(node[key], dict):
                raise CaseError(f"JSON Schema {path}/{key}: ожидается объект")
            for name, child in node[key].items():
                visit(child, f"{path}/{key}/{name}", seen)
        for key in node.keys() & _COMBINATORS:
            if not isinstance(node[key], list) or not node[key]:
                raise CaseError(f"JSON Schema {path}/{key}: ожидается непустой массив схем")
            for index, child in enumerate(node[key]):
                visit(child, f"{path}/{key}/{index}", seen)
        for key in node.keys() & {"items", "additionalProperties"}:
            visit(node[key], f"{path}/{key}", seen)

    visit(schema, "#")


def json_equal(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    return type(left) is type(right) and left == right


def report_schema_error(value, schema, root=None, path="#"):
    """Return one structural mismatch, or None when a supported schema accepts value."""
    root = schema if root is None else root
    if type(schema) is bool:
        return None if schema else f"{path}: значение запрещено"
    if "$ref" in schema:
        return report_schema_error(value, local_reference(root, schema["$ref"]), root, path)
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(
            type(value) in _TYPES[kind] or (kind == "integer" and type(value) is float and value.is_integer())
            for kind in kinds
        ):
            return f"{path}: ожидался тип {schema['type']!r}"
    if "enum" in schema and not any(json_equal(value, option) for option in schema["enum"]):
        return f"{path}: значение вне enum"
    if "const" in schema and not json_equal(value, schema["const"]):
        return f"{path}: значение отличается от const"
    for key in sorted(schema.keys() & {"allOf", "anyOf", "oneOf"}):
        branches = schema[key]
        count = sum(report_schema_error(value, child, root, path) is None for child in branches)
        if (key == "allOf" and count != len(branches)) or not count or (key == "oneOf" and count != 1):
            return f"{path}: значение не соответствует {key}"
    if isinstance(value, (str, list, dict)):
        suffix = {str: "Length", list: "Items", dict: "Properties"}[type(value)]
        if len(value) < schema.get("min" + suffix, 0) or len(value) > schema.get("max" + suffix, len(value)):
            return f"{path}: длина вне ограничений схемы"
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            if error := report_schema_error(item, schema["items"], root, f"{path}/{index}"):
                return error
    if isinstance(value, dict):
        required = set(schema.get("required", ()))
        if missing := required - value.keys():
            return f"{path}: отсутствует обязательное поле {sorted(missing)[0]}"
        fields = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for key, child in value.items():
            item_path = key.replace("~", "~0").replace("/", "~1")
            if error := report_schema_error(child, fields.get(key, additional), root, f"{path}/{item_path}"):
                return error
    return None


def schema_source() -> str:
    """Inline the trusted verifier implementation into a hidden check."""
    from inspect import getsource

    types = ", ".join(
        f"{kind!r}: (" + ", ".join("type(None)" if item is type(None) else item.__name__ for item in values) + ",)"
        for kind, values in _TYPES.items()
    )
    return "\n".join((
        "_TYPES = {" + types + "}",
        *(getsource(function) for function in (local_reference, json_equal, report_schema_error)),
    ))
