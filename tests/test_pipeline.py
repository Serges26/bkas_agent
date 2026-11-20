import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import unittest

from bkas.docker import check_outcomes
from bkas.transactions import subject
from bkas.format import validate_package
from bkas.inputs import CaseError, Input
from bkas.pipeline import Build, classify_stub_checks, validate_checks


METADATA = """[task]
name = "demo/normalization"
description = "Implement a function"
authors = [{name = "Example Author", email = "example@example.org"}]
[metadata]
bank_domain = "example"
language = "python"
build_tool = "none"
difficulty = "easy"
source = "synthetic"
team = "example"
"""
STARTER = b"def convert(value):\r\n    raise NotImplementedError\r\n"
REFERENCE = b"# REFERENCE_SENTINEL\r\ndef convert(value):\r\n    return value.lower()\r\n"
ORDER = [
    "study_case", "study_rules", "write_instruction", "prepare_repository", "create_tests",
    "create_dockerfile", "create_test_script", "prepare_solution", "write_task_config",
]


class Model:
    model = "test-double"
    num_ctx = 16384

    def __init__(self, candidate: Path):
        self.candidate = candidate
        self.calls = []

    def ask(self, stage, facts, schema, log, *, output):
        self.calls.append(stage)
        record = json.dumps(facts)
        assert "REFERENCE_SENTINEL" not in record
        assert not (self.candidate / "solution").exists()
        assert not (self.candidate / "task.toml").exists()
        if stage == "study_case":
            assert "RULE_SENTINEL" not in record
            return {
                "language": "python", "title": "Convert", "goal": "Lowercase strings",
                "targets": ["convert.py"], "requirements": ["return lowercase"], "constraints": [],
                "ambiguities": [],
            }
        if stage == "study_rules":
            assert "RULE_SENTINEL" in record
            return {"applicable": ["use the standard library"], "conflicts": []}
        if stage == "repair_test":
            assert facts["name"] == "uppercase"
            return {"code": "from convert import convert\nassert convert('X') == 'x'"}
        if stage == "create_tests":
            assert (self.candidate / "instruction.md").is_file()
            assert (self.candidate / "environment/repo/convert.py").read_bytes() == STARTER
            assert not (self.candidate / "environment/Dockerfile").exists()
            assert not (self.candidate / "tests/test.sh").exists()
            return {
                "fail_to_pass": [
                    {"id": "uppercase", "requirements": ["lowercase"],
                     "code": "from convert import convert\nassert convert('A') == 'a'"},
                    {"id": "empty", "requirements": ["lowercase"],
                     "code": "from convert import convert\nassert convert('') == ''"},
                ],
                "pass_to_pass": [
                    {"id": "api", "requirements": ["function exists"],
                     "code": "from convert import convert\nassert callable(convert)"},
                ],
                "anti_cheat": [],
            }
        raise AssertionError(f"unexpected model call on {stage}")


class PipelineTest(unittest.TestCase):
    def prepare(self, root: Path, reference: bool) -> tuple[Path, Path]:
        source = root / "source"
        (source / "repo").mkdir(parents=True)
        (source / "task.md").write_text(
            "Implement convert(value) to return lowercase.\n\n"
            "#### 📝 **Формат вывода результата**\nВерни файл одним блоком.\n",
            encoding="utf-8",
        )
        (source / "rules.md").write_text("RULE_SENTINEL: use the standard library.\n")
        (source / "repo/convert.py").write_bytes(STARTER)
        if reference:
            (source / "reference.py").write_bytes(REFERENCE)
        metadata = root / "metadata.toml"
        metadata.write_text(METADATA)
        return source, metadata

    def test_stages_and_source_bytes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, metadata = self.prepare(root, reference=True)
            run = root / "run"
            model = Model(run / "candidate")
            with Input.open(source) as inputs:
                output = Build(inputs, run, metadata, [], model).run()
            events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
            self.assertEqual([event["stage"] for event in events if event["event"] == "completed"], ORDER)
            self.assertEqual(model.calls, ["study_case", "study_rules", "create_tests"])
            instruction = (output / "instruction.md").read_text()
            self.assertIn("Implement convert(value) to return lowercase.", instruction)
            self.assertNotIn("Верни файл одним блоком", instruction)
            self.assertEqual((output / "solution/reference.py").read_bytes(), REFERENCE)
            self.assertEqual((output / "environment/repo/convert.py").read_bytes(), STARTER)
            self.assertEqual(validate_package(output)["schema_version"], "1.1")
            (output / "tests/test.sh").chmod(0o644)
            with self.assertRaisesRegex(CaseError, "исполняемым"):
                validate_package(output)

    def test_retry_repairs_only_rejected_checks_and_keeps_order(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, metadata = self.prepare(root, reference=True)
            before, after = root / "before", root / "after"
            with Input.open(source) as inputs:
                original = Build(inputs, before, metadata, [], Model(before / "candidate")).run()
            evidence = before / "evidence"
            evidence.mkdir()
            (before / "status.json").write_text('{"status": "verification_failed"}')
            (evidence / "base.json").write_text(
                '{"outcomes": {"uppercase": "failed:Error", "empty": "failed:Error", "api": "passed"}}'
            )
            (evidence / "oracle.json").write_text(
                '{"outcomes": {"uppercase": "failed:Error", "empty": "passed", "api": "passed"}}'
            )
            model = Model(after / "candidate")
            with Input.open(source) as inputs:
                repaired = Build(inputs, after, metadata, [], model, retry_from=before).run()
            self.assertEqual(model.calls, ["study_case", "study_rules", "repair_test"])
            self.assertIn("convert('X')", (repaired / "tests/checks/uppercase.py").read_text())
            self.assertEqual(
                (repaired / "tests/checks/empty.py").read_bytes(),
                (original / "tests/checks/empty.py").read_bytes(),
            )
            trace = [json.loads(line) for line in (after / "events.jsonl").read_text().splitlines()]
            self.assertEqual([event["stage"] for event in trace if event["event"] == "completed"], ORDER)

    def test_missing_reference_stops_on_eighth_step(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, metadata = self.prepare(root, reference=False)
            run = root / "run"
            with self.assertRaisesRegex(CaseError, "шаг 8"), Input.open(source) as inputs:
                Build(inputs, run, metadata, [], Model(run / "candidate")).run()
            self.assertTrue((run / "candidate/tests/test.sh").is_file())
            self.assertFalse((run / "candidate/task.toml").exists())
            self.assertEqual(json.loads((run / "status.json").read_text())["status"], "failed")

    def test_classifies_checks_on_a_stub_by_invocation(self):
        runtime = {"code": "import convert as module\nassert module.convert('A') == 'a'"}
        structural = {"code": "from convert import convert\nassert callable(convert)"}
        plan = {"fail_to_pass": [structural], "pass_to_pass": [runtime]}
        classified = classify_stub_checks(plan, STARTER.decode(), PurePosixPath("convert.py"))
        self.assertEqual(classified["fail_to_pass"], [runtime])
        self.assertEqual(classified["pass_to_pass"], [structural])

    def test_rejects_check_that_redefines_the_target(self):
        plan = {
            "fail_to_pass": [{"code": "def convert(s): return s\nassert convert('a') == 'a'"}],
            "pass_to_pass": [],
        }
        with self.assertRaisesRegex(CaseError, "повторно объявляет"):
            classify_stub_checks(plan, STARTER.decode(), PurePosixPath("convert.py"))

    def test_validates_groups_after_classification(self):
        plan = {
            "fail_to_pass": [
                {"id": f"behavior_{n}", "requirements": ["behaviour"], "code": "assert True"}
                for n in range(9)
            ],
            "pass_to_pass": [{"id": "interface", "requirements": ["interface"], "code": "assert True"}],
        }
        validate_checks(plan)

    def test_rejects_timing_based_check(self):
        plan = {"fail_to_pass": [
            {"id": "duration", "requirements": ["comparison count"],
             "code": "import time\nassert time.monotonic() < 1"},
            {"id": "position", "requirements": ["behaviour"], "code": "assert True"},
        ], "pass_to_pass": [
            {"id": "signature", "requirements": ["interface"], "code": "assert True"},
        ], "anti_cheat": []}
        with self.assertRaisesRegex(CaseError, "использует время"):
            validate_checks(plan)

    def test_controls_must_fail_a_check_with_no_infrastructure_error(self):
        plan = {"fail_to_pass": ["behavior"], "pass_to_pass": ["interface"]}
        check_outcomes("control", "0", {"behavior": "failed:AssertionError", "interface": "passed"}, plan)
        with self.assertRaisesRegex(CaseError, "прошла весь verifier"):
            check_outcomes("control", "1", {"behavior": "passed", "interface": "passed"}, plan)
        with self.assertRaisesRegex(CaseError, "завершилась ошибкой"):
            check_outcomes("control", "0", {"behavior": "error:timeout", "interface": "passed"}, plan)

    def test_java_profile_derives_type_from_source(self):
        starter = """
            package demo.ledger;
            public final class LedgerMetrics {
                public static long total(List<Long> items) {}
                public static long max(List<Long> items) {}
                public static long min(List<Long> items) {}
                public static int countAbove(List<Long> items, long limit) {}
                public static List<Long> incomes(List<Long> items) {}
                public static String formatRub(long cents) {}
            }
        """
        contract = "ArithmeticException, IllegalArgumentException, Long.MIN_VALUE and Long.MAX_VALUE"
        filename = PurePosixPath("src/demo/ledger/LedgerMetrics.java")
        self.assertEqual(subject(starter, filename, contract), "demo.ledger.LedgerMetrics")
        self.assertIsNone(subject(starter.replace("int countAbove", "long countAbove"), filename, contract))
        self.assertIsNone(subject(starter, filename, "Unspecified edge cases"))

    def test_checks_require_correct_categories_and_no_environment_errors(self):
        plan = {"fail_to_pass": ["f1", "f2"], "pass_to_pass": ["p1"]}
        outcomes = {"f1": "failed:NotImplementedError", "f2": "failed:AssertionError", "p1": "passed"}
        check_outcomes("base", "0", outcomes, plan)
        check_outcomes("oracle", "1", {name: "passed" for name in outcomes}, plan)
        with self.assertRaisesRegex(CaseError, "ошибкой"):
            check_outcomes("base", "0", dict(outcomes, f1="error:timeout"), plan)
        with self.assertRaisesRegex(CaseError, "не подтвердила"):
            check_outcomes("base", "0", dict(outcomes, p1="failed:AssertionError"), plan)
