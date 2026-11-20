"""Deterministic checks for the stable bubble-sort contract."""

import ast
from pathlib import PurePosixPath
from textwrap import dedent


def entrypoint(starter: str) -> str | None:
    functions = [
        node for node in ast.parse(starter).body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    ]
    if len(functions) != 1:
        return None
    function = functions[0]
    args = function.args
    if (
        args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
        or [arg.arg for arg in args.args[1:]] != ["key", "reverse"]
        or len(args.defaults) != 2
        or not isinstance(args.defaults[0], ast.Constant)
        or args.defaults[0].value is not None
        or not isinstance(args.defaults[1], ast.Constant)
        or args.defaults[1].value is not False
    ):
        return None
    return function.name


BEHAVIOR = {
    "orders_values": (
        "Сортировка списка и кортежа, пустой и одиночный вход, повторы и обратный порядок.",
        """
        for values in ([], [4], [4, 1, -2, 1, 3], (3, -1, 2), ["z", "aa", "a"]):
            for reverse in (False, True):
                result = subject(values, reverse=reverse)
                assert isinstance(result, list)
                assert result == sorted(values, reverse=reverse)
        """,
    ),
    "rejects_invalid_input": (
        "Для входа, отличного от list и tuple, выбрасывается TypeError.",
        """
        for value in (None, 3, "abc", {"a": 1}, {3, 1}, iter([3, 1])):
            try:
                subject(value)
            except TypeError:
                continue
            raise AssertionError("Ожидался TypeError")
        """,
    ),
    "returns_new_list": (
        "Сохраняет вход и всегда возвращает новый список.",
        """
        for values in ([], [1], [3, 1, 2], [1, 2, 3]):
            before = values[:]
            for reverse in (False, True):
                result = subject(values, reverse=reverse)
                assert values == before
                assert isinstance(result, list) and result is not values
                assert result == sorted(before, reverse=reverse)
        """,
    ),
    "preserves_ties": (
        "Устойчивый результат с key при сортировке в обе стороны.",
        """
        values = [(2, "first"), (1, "second"), (2, "third"), (1, "fourth"), (3, "last")]
        for reverse in (False, True):
            key = lambda item: item[0]
            assert subject(values, key=key, reverse=reverse) == sorted(values, key=key, reverse=reverse)
        """,
    ),
    "uses_less_than": (
        "Входные элементы и ключи сравниваются только через оператор <.",
        """
        class Item:
            def __init__(self, value):
                self.value = value

            def __lt__(self, other):
                return self.value < other.value

            def forbidden(self, other):
                raise AssertionError("Для сравнения разрешён только <")

            __le__ = __eq__ = __ne__ = __gt__ = __ge__ = forbidden

        for reverse in (False, True):
            numbers = [4, 2, 1, 3]
            expected = sorted(numbers, reverse=reverse)
            items = [Item(number) for number in numbers]
            assert [item.value for item in subject(items, reverse=reverse)] == expected
            assert subject(numbers, key=Item, reverse=reverse) == expected
        """,
    ),
    "stops_early": (
        "Ровно n − 1 сравнений на упорядоченном входе.",
        """
        for size in (2, 6, 9):
            for reverse in (False, True):
                ordered = list(range(size))
                if reverse:
                    ordered.reverse()
                calls, result = measure(ordered, reverse)
                assert result == ordered
                assert calls == size - 1
        """,
    ),
    "shrinks_passes": (
        "Обратный вход укладывается в n(n − 1)/2 сравнений.",
        """
        for size in (5, 8):
            ordered = list(range(size))
            for reverse in (False, True):
                expected = ordered[::-1] if reverse else ordered
                calls, result = measure(expected[::-1], reverse)
                assert result == expected
                assert calls <= size * (size - 1) // 2
        """,
    ),
}

MEASURE = dedent("""\
    def measure(numbers, reverse):
        comparisons = 0

        class Item:
            def __init__(self, value):
                self.value = value

            def __lt__(self, other):
                nonlocal comparisons
                comparisons += 1
                return self.value < other.value

        result = subject([Item(number) for number in numbers], reverse=reverse)
        return comparisons, [item.value for item in result]
""")

PROHIBITED = dedent("""\
    import ast
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {"sorted", "eval", "exec", "compile", "getattr", "globals", "vars", "__import__", "__builtins__"}
    modules = {"heapq", "bisect", "builtins", "importlib", "ctypes", "subprocess"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in names
        elif isinstance(node, ast.Attribute):
            assert node.attr not in names | {"sort"}
        elif isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] not in modules for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in modules
""")

def test_plan(target: PurePosixPath, function_name: str, starter: str) -> dict:
    function = next(
        node for node in ast.parse(starter).body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    first = function.args.args[0].arg
    file_binding = f"from pathlib import Path\nsource = Path({str(PurePosixPath('/app') / target)!r})\n"
    import_subject = file_binding + dedent(f"""\
        import importlib.util
        spec = importlib.util.spec_from_file_location({target.stem!r}, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        subject = getattr(module, {function_name!r})
    """)
    test_cases = []
    for name, (requirement, body) in BEHAVIOR.items():
        support = MEASURE + "\n" if name in {"stops_early", "shrinks_passes"} else ""
        test_cases.append({
            "id": name, "requirements": [requirement],
            "code": import_subject + "\n" + support + dedent(body),
        })
    # Store the parameter contract without relying on annotations or docstrings.
    signature_check = dedent("""\
        import inspect
        parameters = list(inspect.signature(subject).parameters.values())
        assert [parameter.name for parameter in parameters] == expected_names
        assert all(parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in parameters)
        assert parameters[0].default is inspect.Parameter.empty
        assert parameters[1].default is None and parameters[2].default is False
    """)
    return {
        "fail_to_pass": test_cases,
        "pass_to_pass": [
            {
                "id": "public_signature", "requirements": ["Сохраняется публичная сигнатура функции."],
                "code": import_subject + f"expected_names = {[first, 'key', 'reverse']!r}\n" + signature_check,
            },
            {
                "id": "forbidden_operations", "requirements": ["Соблюдаются запреты на встроенную сортировку и указанные средства обхода."],
                "code": file_binding + PROHIBITED,
            },
        ],
        "anti_cheat": [
            "Встроенная сортировка и запрещённые функции и импорты проверяются по AST.",
            "Сравнение только через < проверяется объектами с явным отказом для остальных операторов.",
            "Ранний выход и сокращение проходов проверяются по счётчику вызовов __lt__.",
            "Мутация входа и разворот равных ключей выявляются отдельными тестами.",
        ],
    }
