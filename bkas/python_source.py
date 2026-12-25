"""Static checks for explicit, closed Python API exclusion lists."""

import ast
from hashlib import sha256
from inspect import getsource
from pathlib import PurePosixPath
import re
import sys


def prohibited_uses(tree, names, attributes, modules, calls, methods):
    """Report syntax, ignoring comments and strings. Shared with the generated check."""
    hits = set()
    builtins_names = {"builtins"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            builtins_names.update(a.asname for a in node.names if a.name == "builtins" and a.asname)
        if isinstance(node, ast.ImportFrom) and not node.level and node.module == "builtins":
            calls = [*calls, *(a.asname for a in node.names if a.name in calls and a.asname)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits.update(a.name for a in node.names if a.name.split(".")[0] in modules)
        elif isinstance(node, ast.ImportFrom):
            if not node.level and (node.module or "").split(".")[0] in modules:
                hits.add(node.module)
            if not node.level and node.module == "builtins":
                hits.update(a.name for a in node.names if a.name in names)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in calls:
                hits.add(node.func.id)
            if isinstance(node.func, ast.Attribute) and (
                node.func.attr in methods or node.func.attr in calls
                and isinstance(node.func.value, ast.Name) and node.func.value.id in builtins_names
            ):
                hits.add(node.func.attr)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in names:
            hits.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if node.attr in attributes or (isinstance(node.value, ast.Name)
                                           and node.value.id in builtins_names and node.attr in names):
                hits.add(node.attr)
    return hits


def exclusion_list(clause: str) -> tuple | None:
    """Decline partial matches, scoped exceptions, conditions and free-form prose."""
    match = re.fullmatch(
        r"(?:[-*+]|\d+[.)])?\s*(?:forbidden(?: APIs?)?|do not use|not allowed|prohibited|"
        r"(?:запрещено|нельзя)(?: использовать)?)\s*:\s*(.+?)[.;]?",
        clause.strip(), re.I | re.S,
    )
    if not match:
        return None
    names, attributes, modules, calls, methods = set(), set(), set(), set(), set()
    for raw in match[1].split(","):
        token = re.fullmatch(r"(?:(import|импорт)\s+)?\x60(\.?)([^\W\d]\w*)(\(\))?\x60", raw.strip(), re.I)
        if not token:
            return None
        imported, dot, name, parens = token.groups()
        if imported and (dot or parens):
            return None
        if parens:
            (methods if dot else calls).add(name)
        elif dot:
            attributes.add(name)
        elif imported or name in sys.stdlib_module_names:
            modules.add(name)
        else:
            names.add(name)
    return tuple(sorted(values) for values in (names, attributes, modules, calls, methods))


def source_check(facts: dict, clauses: list[str], hashes: dict) -> tuple[str, str] | None:
    """Classify with the same predicate on complete source bytes, without importing them."""
    targets = facts.get("targets", [])
    if len(clauses) != 1 or len(targets) != 1 or len(hashes) != 1:
        return None
    target = targets[0]
    path = PurePosixPath(target)
    text = facts.get("source_excerpts", {}).get(target)
    if (path.is_absolute() or ".." in path.parts or path.suffix != ".py" or not text
            or sha256(text.encode()).hexdigest() != hashes.get(target)):
        return None
    rule = exclusion_list(clauses[0])
    if not rule:
        return None
    try:
        tree = ast.parse(text)
        scanner = getsource(prohibited_uses)
    except (SyntaxError, OSError):
        return None
    group = "fail_to_pass" if prohibited_uses(tree, *rule) else "pass_to_pass"
    script = "\n".join([
        "import ast", "from pathlib import Path", scanner,
        f"tree = ast.parse(Path({'/app/' + target!r}).read_text(encoding='utf-8'))",
        f"violations = prohibited_uses(tree, *{rule!r})",
        "assert not violations, violations",
    ])
    return group, script
