"""Bounded verifier-only mutations. No reference or mutant is sent to generation."""

import ast
from dataclasses import dataclass
from inspect import Parameter
from pathlib import Path
import shlex

from .checks import python_call_observation
from .python_evidence import constant, signature


@dataclass(frozen=True)
class Mutation:
    kind: str
    check: str
    source: str
    definitive: bool


def mutation_subject(root: Path) -> tuple[str, str] | None:
    """Only modify an unambiguous single-file oracle installed by the builder."""
    path = root / "solution/reference.py"
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 256_000:
        return None
    try:
        lines = (root / "solution/solve.sh").read_text(encoding="utf-8").splitlines()
        commands = [shlex.split(line) for line in lines if line.strip() and not line.startswith("#")]
        copies = [c for c in commands if c[:2] == ["cp", "/solution/reference.py"] and len(c) == 3]
        if (len(copies) != 1 or any(c != copies[0] and c != ["set", "-eu"] and c[:2] != ["mkdir", "-p"]
                                    for c in commands)):
            return None
        return Path(copies[0][2]).stem, path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None


def mutations(module: str, source: str, scripts: dict[str, str]) -> list[Mutation]:
    """Select one concrete counterexample per fault family, at most three trials."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError):
        return []
    public = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
              and not n.name.startswith("_")]
    if len(public) != 1 or not isinstance(public[0], ast.FunctionDef) or public[0].decorator_list or any(
        isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(public[0])
    ):
        return []
    function = public[0]
    params = function.args
    positional = [*params.posonlyargs, *params.args]
    defaults = dict(zip([p.arg for p in positional][len(positional) - len(params.defaults):], params.defaults))
    defaults.update({a.arg: v for a, v in zip(params.kwonlyargs, params.kw_defaults) if v is not None})
    sig = signature(params)
    chosen = {}

    def add(kind, replacement, definitive):
        if kind in chosen:
            return
        offset = int(ast.get_docstring(function) is not None)
        statement = ast.parse(replacement).body[0]
        function.body.insert(offset, statement)
        try:
            altered = ast.unparse(tree)
        finally:
            del function.body[offset]
        chosen[kind] = Mutation(kind, check, altered, definitive)

    for check, script in scripts.items():
        parsed = ast.parse(script)
        aliases = {a.asname or a.name for s in parsed.body if isinstance(s, ast.ImportFrom)
                   and (s.module or "").split(".")[-1] == module for a in s.names if a.name == function.name}
        calls = [node for node in ast.walk(parsed) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id in aliases]
        if len(calls) != 1:
            continue
        call = calls[0]
        if any(isinstance(v, ast.Starred) for v in call.args) or any(k.arg is None for k in call.keywords):
            continue
        try:
            args = sig.bind(*call.args, **{k.arg: k.value for k in call.keywords}).arguments
        except TypeError:
            continue
        direct = python_call_observation(script, direct=True)
        if direct and "expected_value_expression" in direct:
            value = constant(direct["expected_value_expression"])
            if value is not NotImplemented:
                add("wrong_result", "return False" if value is None else "return None", True)
        for name, value in args.items():
            if sig.parameters[name].kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                continue
            default = defaults.get(name)
            if (isinstance(default, ast.Constant) and isinstance(value, (ast.Lambda, ast.Constant))
                    and ast.dump(value) != ast.dump(default)):
                # A non-default input might legitimately have no effect on this
                # particular example. Surviving this mutant is diagnostic only.
                add("ignore_argument", f"{name} = {ast.unparse(default)}", False)
            if isinstance(value, ast.Name) and value.id == "_argument" and any(
                isinstance(s, ast.Assign) and s.value is call and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "_result" for s in parsed.body
            ) and any(isinstance(s, ast.Assert) and ast.unparse(s.test) == "_result is not _argument"
                      for s in parsed.body):
                add("alias_input", f"return {name}", True)
    return list(chosen.values())
