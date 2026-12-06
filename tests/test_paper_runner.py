"""Exercise catalog selection through the paper runner's command-line interface."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

RUNNER = Path(__file__).resolve().parents[1] / "main.py"


def run_cli(*arguments):
    return subprocess.run(
        [sys.executable, "-B", str(RUNNER), *arguments], capture_output=True, text=True
    )


class PaperRunnerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name) / "catalog.yaml"

    def write_catalog(self, stages, **options):
        entries = {
            stage: {"call": "builtins:print", "args": {"end": stage + "\n"}}
            for stage in stages
        }
        self.config.write_text(
            json.dumps(
                {"experiments": {"demo": {"dataset": "example", **entries}}, **options}
            )
        )

    def test_catalog_typos_fail_before_listing_or_execution(self):
        for key, value in (("selection", "demo"), ("stage", {"download": False})):
            self.write_catalog(["download"], **{key: value})
            for mode in ("--list", "--execute"):
                with self.subTest(key=key, mode=mode):
                    result = run_cli("--config", self.config, mode)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(
                        f"unknown top-level catalog keys: '{key}'", result.stderr
                    )
                    self.assertEqual(result.stdout, "")

    def test_overlapping_joint_operations_execute_independently(self):
        self.write_catalog(["train+val", "val+test+analysis"])
        for phases, expected in (
            (["train", "val"], ["train+val"]),
            (["val", "test", "analysis"], ["val+test+analysis"]),
        ):
            with self.subTest(phases=phases):
                result = run_cli("--config", self.config, "--stage", *phases, "--execute")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines(), expected)

    def test_partial_selection_still_blocks_execution(self):
        self.write_catalog(["train+val", "val+test+analysis"])
        for phases in (["val"], ["train", "val", "test"]):
            with self.subTest(phases=phases):
                result = run_cli("--config", self.config, "--stage", *phases, "--execute")
                self.assertEqual(result.returncode, 2)
                self.assertIn("select val+test+analysis together", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_nested_operations_can_be_selected_together_or_separately(self):
        self.write_catalog(["train+val", "val"])
        for arguments, expected in (
            ([], ["train+val", "val"]),
            (["--stage", "train", "val"], ["train+val", "val"]),
            (["--stage", "val"], ["val"]),
            (["--stage", "train+val"], ["train+val"]),
        ):
            with self.subTest(arguments=arguments):
                result = run_cli("--config", self.config, *arguments, "--execute")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines(), expected)

    def test_unmatched_explicit_group_fails_before_execution(self):
        self.write_catalog(["val", "test"])
        result = run_cli(
            "--config", self.config, "--stage", "val+test", "test", "--execute"
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("No selected experiment defines: val+test", result.stderr)
        self.assertEqual(result.stdout, "")
