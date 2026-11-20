from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from bkas.inputs import CaseError, Input, new_file_from_context, relative_path


class InputTest(unittest.TestCase):
    def test_selected_zip_contains_only_sources(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "example.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("pair/01_in/task.txt", "Fix the case")
                archive.writestr("pair/example-output/instruction.md", "Reference basket")
                archive.writestr("pair/example-output/task.toml", "example")
                archive.writestr("pair/example-output/environment/Dockerfile", "example")
                archive.writestr("pair/example-output/tests/test.sh", "example")
            with Input.open(path) as source:
                with self.assertRaisesRegex(CaseError, "--source"):
                    source.identify()
            with Input.open(path, "pair/01_in") as source:
                self.assertEqual(set(source.entries), {"task.txt"})
                self.assertEqual(source.identify().task, "task.txt")
                self.assertEqual(source.read("task.txt"), b"Fix the case")

    def test_zip_rejects_traversal_even_outside_selected_subtree(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "example.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("sources/task.txt", "Example")
                archive.writestr("sources/../../escaped.txt", "No")
            with self.assertRaises(CaseError), Input.open(path, "sources"):
                self.fail("unsafe ZIP was accepted")

    def test_rejects_aliases_in_relative_paths(self):
        for path in ("/absolute", "../escape", "d/../escape", "a//b", "a/./b", "C:/x", "a\\b"):
            with self.subTest(path=path), self.assertRaises(CaseError):
                relative_path(path)

    def test_manifest_assigns_arbitrarily_named_artifacts_without_overlap(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "workspace").mkdir()
            (root / "workspace/source.txt").write_text("source")
            (root / "assignment.data").write_text("task")
            (root / "expected.data").write_text("reference")
            manifest = root / "case-input.toml"
            manifest.write_text(
                'task = "assignment.data"\nrepository = "workspace"\nreference = "expected.data"\n'
            )
            with Input.open(root) as source:
                roles = source.identify()
                self.assertEqual(roles.task, "assignment.data")
                self.assertEqual(roles.repository_prefix, "workspace/")
                self.assertEqual(roles.reference, "expected.data")
            manifest.write_text(
                'task = "assignment.data"\nrepository = "workspace"\nreference = "workspace/source.txt"\n'
            )
            with Input.open(root) as source, self.assertRaisesRegex(CaseError, "несколько ролей"):
                source.identify()

    def test_reconstructs_numbered_new_file(self):
        input_text = "oldPath: <old_file_not_found>\nnewPath: root/sub/file.py\n1 + test = 1\n2 +\n3 + print(test)\n"
        path, contents = new_file_from_context(input_text)
        self.assertEqual(path, PurePosixPath("sub/file.py"))
        self.assertEqual(contents, b"test = 1\n\nprint(test)\n")
        with self.assertRaisesRegex(CaseError, "нумерация"):
            new_file_from_context(input_text.replace("2 +", "3 +"))
