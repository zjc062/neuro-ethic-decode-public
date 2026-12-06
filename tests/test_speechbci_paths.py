"""Check that the paper runner passes the selected run's paths to SpeechBCI."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import main


class SpeechBCIPathTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(workspace.name)
        self.analysis = main.import_workflow(
            "experiments.ieeg.speechbci"
        ).analyze_factorial
        metrics = main.import_workflow("experiments.ieeg.speechbci_metrics")
        edits = metrics.paired("example", "example", "example")
        self.rows = "\n".join(
            json.dumps(
                {"sample_id": i, "session": i % 15, "aligned": edits, "donor": edits}
            )
            for i in range(591)
        )

    def test_catalog_paths(self):
        for name, use_archive, use_report in (
            ("default", False, False),
            ("input_only", True, False),
            ("output_only", False, True),
            ("both", True, True),
        ):
            with self.subTest(case=name):
                run_dir = Path(name) / "new-run"
                rows = run_dir / "paired_rows.jsonl"
                report = run_dir / "alignment_rescoring.json"
                overrides = ["--set", f"output_dir={run_dir}"]
                if use_archive:
                    rows = Path(name) / "archive" / "published.jsonl"
                    overrides.extend(["--set", f"paired_rows={rows}"])
                if use_report:
                    report = Path(name) / "reports" / "custom.json"
                    overrides.extend(["--set", f"summary={report}"])
                rows.parent.mkdir(parents=True)
                rows.write_text(self.rows, encoding="utf-8")
                preview = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(main.ROOT / "main.py"),
                        "--experiment",
                        "ieeg/speech/speechbci_decoding_and_rescoring",
                        "--stage",
                        "analysis",
                        "--json",
                        *overrides,
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                (step,) = json.loads(preview.stdout)["steps"]
                self.assertFalse(step["missing"])
                self.analysis(**step["args"])
                summary = json.loads(report.read_text(encoding="utf-8"))
                self.assertEqual(summary["input"], str(rows))
                self.assertEqual(summary["overall"]["n_trials"], 591)

    def test_direct_call_with_two_positional_paths(self):
        Path("published.jsonl").write_text(self.rows, encoding="utf-8")
        summary = self.analysis("published.jsonl", "report.json")
        self.assertEqual(
            json.loads(Path("report.json").read_text(encoding="utf-8")), summary
        )
