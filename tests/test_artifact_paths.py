"""Compatibility of saved file names and Python keyword arguments."""

import unittest
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory

from main import import_workflow

paths = import_workflow("experiments.artifact_paths")


class SavedPathTests(unittest.TestCase):
    def test_old_and_new_files_and_custom_override(self):
        with TemporaryDirectory() as directory:
            current = Path(directory) / "trials.csv"
            old = current.with_name("trial_manifest.csv")
            custom = current.with_name("my_trials.csv")
            names = current.name, old.name
            self.assertEqual(paths.renamed_path(current, *names), current)
            old.touch()
            self.assertEqual(paths.renamed_path(current, *names), old)
            self.assertEqual(paths.renamed_path(custom, *names), custom)
            current.touch()
            self.assertEqual(paths.renamed_path(current, *names), current)
            self.assertEqual(paths.renamed_path(old, *names), old)
            old.unlink()
            self.assertEqual(paths.renamed_path(old, *names), current)

    def test_public_signature_and_legacy_keyword(self):
        @paths.renamed_keyword("manifest", "trials")
        def read_rows(trials, count):
            return trials, count

        self.assertEqual(list(signature(read_rows).parameters), ["trials", "count"])
        self.assertEqual(read_rows("rows", 2), read_rows(manifest="rows", count=2))
        with self.assertRaises(TypeError):
            read_rows(manifest="old", trials="new", count=2)
