from pathlib import PurePosixPath
import json
import unittest

from bkas.checks import artifact_guard, code_body, java_check, review_assertions, review_script
from bkas.inputs import CaseError


class CheckPackagingTest(unittest.TestCase):
    def test_accepts_single_code_block_and_preserves_source(self):
        body = "assert Path('/app/output.json').is_file()"
        self.assertEqual(code_body("```python\n" + body + "\n```", "python"), body)
        with self.assertRaises(CaseError):
            code_body("```python\nassert True\n```\nadditional explanation", "python")

    def test_artifact_guard_checks_declared_files(self):
        script = artifact_guard([PurePosixPath("out/notes.json"), PurePosixPath("out/data.csv")])
        compile(script, "check", "exec")
        self.assertIn("/app/out/notes.json", script)
        self.assertIn("/app/out/data.csv", script)

    def test_java_runner_wraps_generated_assertion(self):
        body = 'assert demo.Clock.minutes(2, 0) == 120;'
        java, driver = java_check("minutes", body)
        self.assertIn(body, java)
        self.assertIn("public final class BkasCheck_minutes", java)
        self.assertIn("BkasCheck_minutes", driver)
        compile(driver, "driver", "exec")

    def test_review_verifier_reads_the_deliverable(self):
        data = {"assertions": [{"path": ["findings"], "op": "item_includes",
                                "expected_json": '{"line": 2}'}]}
        review_assertions(data)
        self.assertEqual(
            review_assertions({"assertions": [{"path": [], "op": "type", "expected_json": "array"}]}),
            [([], "type", "array")],
        )
        script = review_script(PurePosixPath("notes.json"), json.dumps(data))
        compile(script, "review", "exec")
        self.assertIn("json.loads(output.read_text", script)
        with self.assertRaisesRegex(CaseError, "должно быть JSON"):
            review_assertions({"assertions": [{"path": [], "op": "item_includes", "expected_json": "not-json"}]})
        with self.assertRaisesRegex(CaseError, "проверяемые условия"):
            review_assertions({"assertions": []})
