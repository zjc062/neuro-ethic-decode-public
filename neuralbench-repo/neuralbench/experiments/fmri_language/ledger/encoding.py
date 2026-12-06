"""Join Tang held-out encoding outcomes to per-session reacquisition scenarios."""

import math
from hashlib import sha256

from ...artifact_paths import existing_path, renamed_keyword
from .common import check_scope, close, finite, indexed, read_csv, read_json

FRACTIONS = (0.1, 0.25, 0.5, 1.0)
SUBJECTS = ("S1", "S2", "S3")
TEST_STORY = "wheretheressmoke"
ARMS = ("acoustic_timing", "acoustic_timing_contextual")
FACILITY_URL = "https://lucascenter.stanford.edu/rates/"


def facility_fees():
    """Build the dated facility rates and fixed-duration billing scenarios.

    Returns
    -------
    rates, scenarios : tuple of list of dict
        Two Peak MR rates in USD/hour and eight fee scenarios in USD.
    """
    rates = []
    scenarios = []
    for category, rate in (
        ("Internal/SU affiliated", 620),
        ("External nonprofit", 964.72),
    ):
        rates.append(
            dict(
                facility="Stanford Lucas Center",
                service="Peak MR",
                category=category,
                usd_per_hour=rate,
                billing_interval_hours=0.5,
                effective_date="2026-09-01",
                accessed_date="2026-10-27",
                includes="One Lucas Center technologist during peak MR scan",
                source=FACILITY_URL,
                application="Illustrative facility scenario, not the original data collection bill",
            )
        )
        for hours in (0.5, 1.0, 2.0, 4.0):
            scenarios.append(
                dict(
                    category=category,
                    assumed_billed_hours=hours,
                    usd_per_hour=rate,
                    scan_and_included_technologist_usd=round(hours * rate, 2),
                    source=FACILITY_URL,
                    evidence="scenario-assumed hours with source-reported rate",
                )
            )
    return rates, scenarios


@renamed_keyword("manifest", "story_inputs")
def training_fees(story_inputs, budget, rates):
    """Calculate the six reacquisition fees for one participant's training stories.

    Parameters
    ----------
    story_inputs : dict
        Story records with the source session and recording length in seconds.
    budget : dict
        One ordered whole-story training prefix with its target fraction and duration.
    rates : list of dict
        Two Peak MR rates with billing interval (hours) and price (USD/hour).

    Returns
    -------
    list of dict
        Six rows combining two rate categories and 0, 15 or 30 overhead minutes per
        source session. Each appointment rounds up independently to a half hour.
    """
    sessions = {}
    for name in budget["stories"]:
        story = story_inputs["stories"][name]
        session = story["session"]
        sessions[session] = sessions.get(session, 0) + story["recording_seconds"]
    rows = []
    for overhead in (0, 15, 30):
        for rate in rates:
            interval = rate["billing_interval_hours"]
            hours = sum(
                interval * math.ceil((sec / 3600 + overhead / 60) / interval)
                for sec in sessions.values()
            )
            rows.append(
                dict(
                    training_fraction=budget["fraction"],
                    stories=len(budget["stories"]),
                    source_sessions=len(sessions),
                    recording_minutes=budget["recording_seconds"] / 60,
                    assumed_additional_billed_minutes_per_session=overhead,
                    assumed_billed_hours=hours,
                    category=rate["category"],
                    usd_per_hour=rate["usd_per_hour"],
                    training_scan_fee_usd=round(hours * rate["usd_per_hour"], 2),
                    scope="Hypothetical reacquisition of selected training stories; one appointment per source session; excludes test/other costs",
                )
            )
    return rows


@renamed_keyword("manifest", "story_inputs")
def check_budgets(story_inputs, readiness, summary):
    """Reconcile the frozen and completed whole-story budgets.

    Parameters
    ----------
    story_inputs : dict
        Training order, test story, participant keys and native story durations in seconds.
    readiness, summary : dict
        Frozen and completed experiment records, each containing four budget rows.

    Returns
    -------
    list of dict
        Budgets in ascending target fraction order, with the held-out story excluded.
    """
    check_scope(story_inputs["subjects"], list(SUBJECTS), "encoding participants")
    check_scope(story_inputs["test_stories"], [TEST_STORY], "encoding test story")
    budgets = indexed(readiness["budgets"], ("fraction",), "frozen training budget")
    check_scope(set(budgets), {(f,) for f in FRACTIONS}, "training fractions")
    check_scope(
        indexed(summary["budgets"], ("fraction",), "observed budget"),
        budgets,
        "completed budgets",
    )
    order = story_inputs["training_order"]
    durations = [
        finite(story_inputs["stories"][s]["recording_seconds"], "story duration")
        for s in order
    ]
    if (
        not durations
        or min(durations) <= 0
        or len(set(order)) != len(order)
        or TEST_STORY in order
    ):
        raise ValueError("Invalid encoding training stories or durations")
    total = sum(durations)
    for (fraction,), budget in budgets.items():
        stories = budget["stories"]
        if not stories or stories != order[: len(stories)]:
            raise ValueError(
                "Training budget must use an ordered prefix of whole stories"
            )
        seconds = sum(durations[: len(stories)])
        close(budget["recording_seconds"], seconds, "training duration")
        close(budget["realized_fraction"], seconds / total, "realized fraction")
        if not seconds - durations[len(stories) - 1] < fraction * total <= seconds:
            raise ValueError(
                "Training budget must be the smallest prefix reaching the target duration"
            )
    return [budgets[fraction,] for fraction in FRACTIONS]


def encoding_tables(folder, rates):
    """Reconcile paired encoding outcomes and join the six fee assumptions.

    Parameters
    ----------
    folder : pathlib.Path
        Encoding experiment directory containing the summary, independent paired
        CSV, validation, story inputs and frozen readiness JSON.
    rates : list of dict
        Facility rate categories in USD/hour with half-hour billing intervals.

    Returns
    -------
    budgets, fees, linked : tuple of list of dict
        Four budgets, 24 training fee scenarios, and 72 outcome-fee rows.
        The twelve distinct outcomes use S1–S3, four personal training budgets and
        the single held-out story wheretheressmoke. Each outcome contains mean
        voxelwise R2 for two feature sets, their difference and the voxel count.
    """
    story_path = existing_path(folder / "story_inputs.json", "input_manifest.json")
    story_inputs = read_json(story_path)
    readiness = read_json(folder / "input_readiness.json")
    summary = read_json(folder / "summary.json")
    validation = read_json(folder / "validation.json")
    check_scope(validation["status"], "passed", "encoding validation status")
    digests = {
        name: sha256((folder / name).read_bytes()).hexdigest()
        for name in ("summary.json", "input_readiness.json", "validation.json")
    }
    for name in ("summary.json", "input_readiness.json"):
        check_scope(validation["sources"][name], digests[name], f"validated input {name}")
    story_digest = sha256(story_path.read_bytes()).hexdigest()
    # An archive can retain its original checksum keys after the input file is renamed.
    for record, keys in (
        (validation["sources"], ("story_inputs.json", "input_manifest.json")),
        (readiness, ("story_inputs_sha256", "manifest_sha256")),
    ):
        found = [key for key in keys if key in record]
        if not found:
            raise ValueError(f"Missing checksum for story inputs ({keys[0]})")
        for key in found:
            check_scope(record[key], story_digest, f"story inputs checksum ({key})")
    accounting = read_json(folder / "resource_accounting.json")
    check_scope(
        accounting["summary_sha256"],
        digests["summary.json"],
        "resource accounting summary",
    )
    check_scope(
        (
            summary["status"],
            summary["mode"],
            summary["completed_final_fits"],
            summary["independent_people"],
            summary["test_stories"],
        ),
        ("complete", "fit", 24, 3, [TEST_STORY]),
        "completed encoding scope",
    )
    budgets = check_budgets(story_inputs, readiness, summary)
    pairs = indexed(
        summary["paired_story_metrics"],
        ("subject", "fraction", "story"),
        "paired outcome",
    )
    expected = {(s, f, TEST_STORY) for s in SUBJECTS for f in FRACTIONS}
    check_scope(set(pairs), expected, "paired participant-budget outcomes")
    aggregates = indexed(summary["budget_summaries"], ("fraction",), "budget summary")
    check_scope(set(aggregates), {(f,) for f in FRACTIONS}, "summarized budgets")
    reconciled = {}
    for row in read_csv(folder / "paired_outcomes.csv"):
        key = (row["subject"], float(row["budget_fraction"]), row["evaluation_story"])
        if key in reconciled:
            raise ValueError(
                f"Duplicate independently reconciled encoding outcome: {key}"
            )
        reconciled[key] = row
    check_scope(set(reconciled), expected, "independently reconciled encoding outcomes")

    fees = []
    linked = []
    for budget in budgets:
        fraction = budget["fraction"]
        assumptions = training_fees(story_inputs, budget, rates)
        fees.extend(assumptions)
        agg = aggregates[fraction,]
        if agg["primary"] is not (fraction == 1.0):
            raise ValueError("Encoding primary endpoint must be the full training budget")
        people = indexed(agg["participants"], ("subject",), "participant")
        check_scope(set(people), {(s,) for s in SUBJECTS}, "budget participants")
        deltas = []
        for subject in SUBJECTS:
            key = (subject, fraction, TEST_STORY)
            outcome = pairs[key]
            pair_csv = reconciled[key]
            check_scope(set(outcome["means"]), set(ARMS), "encoding feature arms")
            baseline, augmented = (finite(outcome["means"][arm], arm) for arm in ARMS)
            delta = outcome["joint_minus_baseline"]
            close(delta, augmented - baseline, "paired R2 difference")
            close(
                people[subject,]["equal_story_mean_delta"],
                delta,
                "participant mean difference",
            )
            n = outcome["valid_voxels"]
            if (
                type(n) is not int
                or not 0
                < n
                <= story_inputs["stories"][TEST_STORY]["response_columns"][subject]
            ):
                raise ValueError("Invalid common voxel denominator")
            for field, expected_value in (
                ("baseline_mean_r2", baseline),
                ("joint_mean_r2", augmented),
                ("joint_minus_baseline", delta),
                ("valid_voxels", n),
                ("recording_minutes", budget["recording_seconds"] / 60),
                ("training_stories", len(budget["stories"])),
            ):
                close(
                    float(pair_csv[field]),
                    expected_value,
                    f"paired CSV {field}",
                    tolerance=1e-11,
                )
            deltas.append(delta)
            for fee in assumptions:
                linked.append(
                    dict(
                        subject=subject,
                        test_story=TEST_STORY,
                        **{k: v for k, v in fee.items() if k != "scope"},
                        realized_training_fraction=budget["realized_fraction"],
                        baseline_mean_voxelwise_R2=baseline,
                        augmented_mean_voxelwise_R2=augmented,
                        augmented_minus_baseline_R2=delta,
                        common_valid_voxels=n,
                        metric_units="R2; dimensionless; negative values retained",
                        outcome_source=str(folder / "summary.json"),
                        outcome_source_sha256=digests["summary.json"],
                        story_inputs_sha256=story_digest,
                        input_readiness_sha256=digests["input_readiness.json"],
                        validation_source=str(folder / "validation.json"),
                        validation_source_sha256=digests["validation.json"],
                        rate_source=FACILITY_URL,
                        rate_effective_date=rates[0]["effective_date"],
                        rate_accessed_date=rates[0]["accessed_date"],
                        scope="One participant; hypothetical reacquisition fee paired with retrospective held-out outcome; not actual cost or cost-effectiveness",
                    )
                )
        close(
            agg["equal_participant_mean_delta"],
            sum(deltas) / len(deltas),
            "equal-person mean difference",
        )
    return (
        budgets,
        fees,
        sorted(linked, key=lambda r: (r["subject"], r["training_fraction"])),
    )
