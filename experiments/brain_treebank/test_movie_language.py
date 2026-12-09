import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from . import movie_language


class MovieLanguageSummaryTest(unittest.TestCase):
    def test_resume_with_fold_events_in_both_layouts(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            for name in ("folds", "predictions", "context", "fold_events", "manifests"):
                (output / name).mkdir()
            for trial in (1, 2):
                for task in movie_language.TASKS:
                    stem = f"s1_test{trial}_{task}"
                    for name, extension in (("folds", "json"), ("predictions", "npz")):
                        (output / name / f"{stem}.{extension}").touch()
                    if task == "word_part_speech":
                        (output / "context" / f"{stem}.json").touch()
                    parent = "manifests" if trial == 1 else "fold_events"
                    events = output / parent / f"{stem}.json"
                    events.touch()
                    self.assertEqual(
                        movie_language.saved_fold_events(output, stem), events
                    )

            with (
                patch.dict("sys.modules", torch=Mock()),
                patch.object(movie_language.np.random, "seed"),
                patch.object(movie_language, "_fit_fold") as fit_fold,
            ):
                movie_language.fit(1, output, output, output, max_seconds=0)
                fit_fold.assert_not_called()

            stem = "s1_test1_speech"
            preferred = output / "fold_events" / f"{stem}.json"
            preferred.touch()
            self.assertEqual(movie_language.saved_fold_events(output, stem), preferred)

    def test_no_folds_reports_prerequisite_without_writing_summaries(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "movie"
            for create_fold_dir in (False, True):
                with self.subTest(create_fold_dir=create_fold_dir):
                    if create_fold_dir:
                        (output / "folds").mkdir(parents=True)
                    with self.assertRaisesRegex(
                        FileNotFoundError, "0/36.*--stage train test --execute"
                    ):
                        movie_language.summarize(output)
                    self.assertFalse(any(path.is_file() for path in output.rglob("*")))

    def test_partial_summary_reports_coverage(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            folds = output / "folds"
            folds.mkdir()
            scores = {"test": {"auroc": 0.6, "accuracy": 0.5, "cross_entropy": 0.7}}
            report = {
                "subject": 1,
                "test_trial": 2,
                "task": "speech",
                "arms": {"A_native": scores, "B_window": scores},
            }
            (folds / "s1_test2_speech.json").write_text(json.dumps(report))
            console = StringIO()
            with redirect_stdout(console):
                movie_language.summarize(output)
            summary = json.loads((output / "cohort_summary.json").read_text())

        self.assertFalse(summary["complete"])
        self.assertEqual(summary["completed_fold_tasks"], 1)
        self.assertEqual(summary["expected_fold_tasks"], 36)
        self.assertEqual(summary["equal_participant_means"], {})
        self.assertIn("partial with 1/36", console.getvalue())

    def test_full_coverage_requires_every_official_fold(self):
        from .neuroprobe_lite import NEUROPROBE_LITE_SUBJECT_TRIALS

        with TemporaryDirectory() as directory:
            output = Path(directory)
            folds = output / "folds"
            folds.mkdir()
            scores = {"test": {"auroc": 0.6, "accuracy": 0.5, "cross_entropy": 0.7}}
            for subject, trial in NEUROPROBE_LITE_SUBJECT_TRIALS:
                for task in movie_language.TASKS:
                    arms = ["A_native", "B_window"]
                    if task == "word_part_speech":
                        arms.extend(["context_plus_A", "oracle_past_context"])
                    report = {
                        "subject": subject,
                        "test_trial": trial,
                        "task": task,
                        "arms": dict.fromkeys(arms, scores),
                    }
                    (folds / f"{subject}_{trial}_{task}.json").write_text(
                        json.dumps(report)
                    )
            target = folds / "1_2_speech.json"
            original = json.loads(target.read_text())
            for change, error in [
                ({"subject": 99}, "Unexpected"),
                ({"task": "unknown"}, "Unexpected"),
                ({"subject": 2, "test_trial": 3}, "Unexpected"),
                ({"test_trial": 1}, "Duplicate"),
            ]:
                with self.subTest(change=change):
                    target.write_text(json.dumps(original | change))
                    with self.assertRaisesRegex(ValueError, error):
                        movie_language.aggregate(output)
                    self.assertEqual(list(output.iterdir()), [folds])

            target.write_text(json.dumps(original))
            console = StringIO()
            with redirect_stdout(console):
                movie_language.aggregate(output)
            summary = json.loads((output / "cohort_summary.json").read_text())
            self.assertTrue(summary["complete"])
            self.assertIn("complete with 36/36", console.getvalue())
