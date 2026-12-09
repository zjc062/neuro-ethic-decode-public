"""Sensitivity of saved THINGS-EEG2 retrieval counts to target presence."""

import csv
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "settings/configs/things_eeg2/target_presence.json"
)


@dataclass(frozen=True)
class MenuCounts:
    """Accepted predictions from the two 199-image menus in one test condition.

    Attributes
    ----------
    subject : int
        Participant number in THINGS-EEG2.
    repeats : int
        Number of EEG repetitions per query, either one or four.
    queries : int
        Number of queries evaluated in each menu.
    correct_present, wrong_present : int
        Correct and incorrect accepted answers when the target was present.
    wrong_absent : int
        Accepted answers when the target was absent. All such answers are wrong.
    """

    subject: int
    repeats: int
    queries: int
    correct_present: int
    wrong_present: int
    wrong_absent: int

    @classmethod
    def from_row(
        cls, row: dict[str, str], expected_queries: int | None = None
    ) -> "MenuCounts":
        """Read one participant and repetition condition from the reliability table.

        Parameters
        ----------
        row : dict of str to str
            CSV fields containing evaluated, accepted, rejected and missing
            counts for the two matched candidate menus.
        expected_queries : int, optional
            Number of evaluation queries for this repetition condition.

        Returns
        -------
        MenuCounts
            Counts after checking that all queries in each menu are accounted for.
        """
        counts = cls(
            int(row["subject"]),
            int(row["repeats"]),
            int(row["n_present"]),
            int(row["present_correct_accepted_n"]),
            int(row["present_wrong_accepted_n"]),
            int(row["absent_accepted_n"]),
        )
        n = counts.queries
        if expected_queries is None:
            query_counts = json.loads(DEFAULT_CONFIG.read_text())["query_counts"]
            expected_queries = query_counts.get(str(counts.repeats))
        if n <= 0 or n != expected_queries or int(row["n_absent"]) != n:
            raise ValueError("Unexpected query count for this repetition condition")
        if int(row["present_missing_n"]) or int(row["absent_missing_n"]):
            raise ValueError("Candidate menus have missing queries")
        accepted = counts.correct_present + counts.wrong_present
        if min(counts.correct_present, counts.wrong_present, counts.wrong_absent) < 0:
            raise ValueError("Negative acceptance count")
        if (
            accepted > n
            or counts.wrong_absent > n
            or accepted != int(row["present_accepted_n"])
        ):
            raise ValueError("Acceptance counts do not reconcile")
        if accepted + int(row["present_rejected_n"]) != n:
            raise ValueError("Present-menu counts do not exhaust the available queries")
        if counts.wrong_absent + int(row["absent_rejected_n"]) != n:
            raise ValueError("Absent-menu counts do not exhaust the available queries")
        return counts

    def scenario(self, prevalence: float) -> dict:
        """Mix target-present and target-absent outcomes at fixed conditional rates.

        Parameters
        ----------
        prevalence : float
            Assumed fraction of queries whose menu includes the target, in [0, 1].

        Returns
        -------
        dict
            Expected correct, wrong and total answers per 1,000 queries and the
            correct fraction among accepted answers. The fraction is undefined
            when the expected total accepted count is zero.
        """
        if not 0 <= prevalence <= 1:
            raise ValueError("Target-presence probability must be in [0, 1]")
        correct = prevalence * (self.correct_present / self.queries)
        wrong = prevalence * (self.wrong_present / self.queries)
        wrong += (1 - prevalence) * (self.wrong_absent / self.queries)
        retained = correct + wrong
        return dict(
            subject=self.subject,
            repeats=self.repeats,
            target_present_fraction=prevalence,
            correct_per_1000=1000 * correct,
            wrong_per_1000=1000 * wrong,
            retained_per_1000=1000 * retained,
            retained_correctness=correct / retained if retained else None,
        )


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_candidate_presence(
    counts: str | Path,
    output_dir: str | Path,
    subjects: Sequence[int] | None = None,
    repeats: Sequence[int] | None = None,
    prevalences: Sequence[float] | None = None,
    config: str | Path = DEFAULT_CONFIG,
) -> dict:
    """Estimate accepted outputs under hypothetical target-presence probabilities.

    Parameters
    ----------
    counts : str or Path
        Reliability CSV with one row per participant, arm, repetition count
        and variant. The settings select the test counts for each participant
        and repetition's calibration threshold.
    output_dir : str or Path
        Destination for per_person.csv, scenarios.csv, protocol.json and summary.json.
    subjects : sequence of int
        Participants to weight equally. Defaults to all ten participants.
    repeats : sequence of int
        Number of EEG repetitions per query. The default includes R1 and R4.
    prevalences : sequence of float
        Hypothetical fractions of menus containing the target. Defaults to
        0 through 1 in steps of 0.05, plus 0.01.
    config : str or Path
        JSON specifying the participant and repetition conditions, expected query counts,
        model and control, and target-presence scenarios.

    Returns
    -------
    dict
        Cohort summary. Each scenario's correctness is the mean expected correct
        count divided by the mean expected accepted count across participants.
    """
    settings = json.loads(Path(config).read_text())
    query_counts = {
        int(repeat): count for repeat, count in settings["query_counts"].items()
    }
    subjects = tuple(settings["subjects"] if subjects is None else subjects)
    repeats = tuple(query_counts if repeats is None else repeats)
    prevalences = tuple(settings["prevalences"] if prevalences is None else prevalences)
    if any(
        not values or len(set(values)) != len(values)
        for values in (subjects, repeats, prevalences)
    ):
        raise ValueError(
            "Choose nonempty, unique participants, repeats and prevalence scenarios"
        )
    if set(repeats).difference(query_counts) or any(not 0 <= p <= 1 for p in prevalences):
        raise ValueError(
            "Expected configured repetition conditions and prevalences in [0, 1]"
        )
    expected = {(r, s) for r in repeats for s in subjects}
    cells = {}
    source = Path(counts)
    with source.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] != settings["arm"] or row["variant"] != settings["variant"]:
                continue
            key = int(row["repeats"]), int(row["subject"])
            if key in expected:
                if key in cells:
                    raise ValueError(f"Duplicate repetition/participant cell {key}")
                cells[key] = MenuCounts.from_row(row, query_counts[key[0]])
    if cells.keys() != expected:
        raise ValueError(
            f"Missing repetition/participant cells {sorted(expected - cells.keys())}"
        )

    individuals = [cells[key].scenario(p) for key in sorted(cells) for p in prevalences]
    aggregate = []
    for repeat in sorted(repeats):
        for p in prevalences:
            sample = [
                r
                for r in individuals
                if r["repeats"] == repeat and r["target_present_fraction"] == p
            ]
            correct = sum(r["correct_per_1000"] for r in sample) / len(sample)
            wrong = sum(r["wrong_per_1000"] for r in sample) / len(sample)
            retained = correct + wrong
            aggregate.append(
                dict(
                    repeats=repeat,
                    target_present_fraction=p,
                    participants=len(sample),
                    correct_per_1000=correct,
                    wrong_per_1000=wrong,
                    retained_per_1000=retained,
                    retained_correctness=correct / retained if retained else None,
                )
            )

    result = dict(
        status="complete",
        participants=len(subjects),
        source_cells=len(cells),
        scenario_rows=len(aggregate),
        individual_rows=len(individuals),
        highlights=[
            r
            for r in aggregate
            if r["target_present_fraction"] in settings["highlight_prevalences"]
        ],
        limitations=[
            "Conditional performance held fixed across prevalence scenarios.",
            f"Both present and absent candidate menus contain {settings['candidates_per_menu']} images.",
            "No observed deployment prevalence or false outputs/hour is estimated.",
            "Repeated queries/images do not increase independent participant count.",
        ],
    )
    for row in aggregate:
        if row["repeats"] == 4 and row["target_present_fraction"] == 0.5:
            result["scenario/precision_at_half_R4"] = row["retained_correctness"]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "per_person.csv", individuals)
    _write_csv(out / "scenarios.csv", aggregate)
    protocol = dict(
        source=os.path.relpath(source.resolve(), out.resolve()),
        arm=settings["arm"],
        variant=settings["variant"],
        subjects=subjects,
        repeats=repeats,
        prevalences=prevalences,
        thresholds=(
            f"Existing per-person and repetition target-absent q{settings['calibration_quantile'] * 100:g}"
            " calibration thresholds"
        ),
        aggregation="Equal-person expected counts and the ratio of mean correct to mean retained",
        previously_inspected_test=True,
        new_model_calls=0,
    )
    for name, report in (("protocol.json", protocol), ("summary.json", result)):
        (out / name).write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return result
