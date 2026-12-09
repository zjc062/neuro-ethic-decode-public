"""Join Tang held-out encoding outcomes to per-session reacquisition scenarios."""

import math

from ...artifact_paths import existing_path, renamed_keyword
from .common import (
    check_scope,
    close,
    finite,
    indexed,
    read_csv,
    read_json,
    read_protocol,
)


def facility_fees(facility=None):
    """Build the dated facility rates and fixed-duration billing scenarios.

    Parameters
    ----------
    facility : dict, optional
        Facility schedule, fee categories, billing interval and visit durations.

    Returns
    -------
    rates, scenarios : tuple of list of dict
        Facility rates in USD/hour and fees for the configured visit durations.
    """
    if facility is None:
        facility = read_protocol()["facility"]
    interval = finite(facility["billing_interval_hours"], "billing interval")
    if interval <= 0:
        raise ValueError("Billing interval must be positive")
    for key in ("assumed_billed_hours", "overhead_minutes_per_session"):
        durations = facility[key]
        if not durations or any(finite(value, key) < 0 for value in durations):
            raise ValueError(f"{key} requires nonnegative durations")
        if len(set(durations)) != len(durations):
            raise ValueError(f"Duplicate duration in {key}")
    schedules = facility["rates"]
    if not schedules:
        raise ValueError("At least one facility rate is required")
    indexed(schedules, ("category",), "fee category")
    rates = []
    scenarios = []
    for schedule in schedules:
        category = schedule["category"]
        rate = finite(schedule["usd_per_hour"], "facility hourly rate")
        if rate < 0:
            raise ValueError(f"Negative facility hourly rate for {category}")
        rates.append(
            dict(
                facility=facility["facility"],
                service=facility["service"],
                category=category,
                usd_per_hour=rate,
                billing_interval_hours=interval,
                effective_date=facility["effective_date"],
                accessed_date=facility["accessed_date"],
                includes=facility["includes"],
                source=facility["source"],
                application="Illustrative facility scenario, not the original data collection bill",
            )
        )
        for hours in facility["assumed_billed_hours"]:
            scenarios.append(
                dict(
                    category=category,
                    assumed_billed_hours=hours,
                    usd_per_hour=rate,
                    scan_and_included_technologist_usd=round(hours * rate, 2),
                    source=facility["source"],
                    evidence="scenario-assumed hours with source-reported rate",
                )
            )
    return rates, scenarios


@renamed_keyword("manifest", "story_inputs")
def training_fees(story_inputs, budget, rates, overhead_minutes=None):
    """Calculate the reacquisition fees for one participant's training stories.

    Parameters
    ----------
    story_inputs : dict
        Story records with the source session and recording length in seconds.
    budget : dict
        One ordered whole-story training prefix with its target fraction and duration.
    rates : list of dict
        Facility rates with billing interval (hours) and price (USD/hour).
    overhead_minutes : list of number, optional
        Additional minutes billed per source session for each scenario.

    Returns
    -------
    list of dict
        One row per overhead assumption and fee category. Each appointment rounds
        up to the configured billing interval.
    """
    if overhead_minutes is None:
        overhead_minutes = read_protocol()["facility"]["overhead_minutes_per_session"]
    sessions = {}
    for name in budget["stories"]:
        story = story_inputs["stories"][name]
        session = story["session"]
        sessions[session] = sessions.get(session, 0) + story["recording_seconds"]
    rows = []
    for overhead in overhead_minutes:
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
def check_budgets(story_inputs, readiness, summary, encoding=None):
    """Reconcile the frozen and completed whole-story budgets.

    Parameters
    ----------
    story_inputs : dict
        Training order, test story, participant keys and native story durations in seconds.
    readiness, summary : dict
        Frozen and completed experiment records with one row per budget.
    encoding : dict, optional
        Expected participants, held-out story and training fractions.

    Returns
    -------
    list of dict
        Budgets in the configured training fraction order, with the held-out story excluded.
    """
    if encoding is None:
        encoding = read_protocol()["encoding"]
    fractions = encoding["training_fractions"]
    test_story = encoding["test_story"]
    check_scope(story_inputs["subjects"], encoding["subjects"], "encoding participants")
    check_scope(story_inputs["test_stories"], [test_story], "encoding test story")
    budgets = indexed(readiness["budgets"], ("fraction",), "frozen training budget")
    check_scope(set(budgets), {(f,) for f in fractions}, "training fractions")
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
        or test_story in order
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
    return [budgets[fraction,] for fraction in fractions]


def encoding_tables(folder, rates, encoding=None, overhead_minutes=None):
    """Reconcile paired encoding outcomes and join the configured fee assumptions.

    Parameters
    ----------
    folder : pathlib.Path
        Encoding experiment directory containing the summary, independent paired
        CSV, validation, story inputs and frozen readiness JSON.
    rates : list of dict
        Facility rate categories in USD/hour and billing intervals in hours.
    encoding : dict, optional
        Participant IDs, held-out story, ordered baseline and augmented feature
        sets, and training fractions.
    overhead_minutes : list of number, optional
        Additional minutes billed per source session for each scenario.

    Returns
    -------
    budgets, fees, linked : tuple of list of dict
        Training budgets, fee scenarios, and linked participant-budget outcomes.
        Each outcome includes mean voxelwise R2 for both feature sets, their
        difference, and the common voxel count.
    """
    story_path = existing_path(folder / "story_inputs.json", "input_manifest.json")
    story_inputs = read_json(story_path)
    readiness = read_json(folder / "input_readiness.json")
    summary = read_json(folder / "summary.json")
    validation = read_json(folder / "validation.json")
    check_scope(validation["status"], "passed", "encoding validation status")
    if encoding is None:
        encoding = read_protocol()["encoding"]
    fractions = encoding["training_fractions"]
    subjects = encoding["subjects"]
    test_story = encoding["test_story"]
    arms = encoding["feature_arms"]
    expected_pairs = len(subjects) * len(fractions)
    expected_fits = expected_pairs * len(arms)
    for field, count in (
        ("model_cells", expected_fits),
        ("paired_outcomes", expected_pairs),
    ):
        if field in validation:
            check_scope(validation[field], count, f"validated encoding {field}")
    for flag in (
        "common_valid_support",
        "exact_target_defined_support_verified",
        "full_released_voxel_coverage",
    ):
        if flag in validation and validation[flag] is not True:
            raise ValueError(f"Encoding validation did not verify {flag}")
    check_scope(
        (
            summary["status"],
            summary["mode"],
            summary["completed_final_fits"],
            summary["independent_people"],
            summary["test_stories"],
        ),
        ("complete", "fit", expected_fits, len(subjects), [test_story]),
        "completed encoding scope",
    )
    budgets = check_budgets(story_inputs, readiness, summary, encoding)
    pairs = indexed(
        summary["paired_story_metrics"],
        ("subject", "fraction", "story"),
        "paired outcome",
    )
    expected = {(s, f, test_story) for s in subjects for f in fractions}
    check_scope(set(pairs), expected, "paired participant-budget outcomes")
    aggregates = indexed(summary["budget_summaries"], ("fraction",), "budget summary")
    check_scope(set(aggregates), {(f,) for f in fractions}, "summarized budgets")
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
        assumptions = training_fees(story_inputs, budget, rates, overhead_minutes)
        fees.extend(assumptions)
        agg = aggregates[fraction,]
        if agg["primary"] is not (fraction == 1.0):
            raise ValueError("Encoding primary endpoint must be the full training budget")
        people = indexed(agg["participants"], ("subject",), "participant")
        check_scope(set(people), {(s,) for s in subjects}, "budget participants")
        deltas = []
        for subject in subjects:
            key = (subject, fraction, test_story)
            outcome = pairs[key]
            pair_csv = reconciled[key]
            check_scope(set(outcome["means"]), set(arms), "encoding feature arms")
            baseline, augmented = (finite(outcome["means"][arm], arm) for arm in arms)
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
                <= story_inputs["stories"][test_story]["response_columns"][subject]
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
                        test_story=test_story,
                        **{k: v for k, v in fee.items() if k != "scope"},
                        realized_training_fraction=budget["realized_fraction"],
                        baseline_mean_voxelwise_R2=baseline,
                        augmented_mean_voxelwise_R2=augmented,
                        augmented_minus_baseline_R2=delta,
                        common_valid_voxels=n,
                        metric_units="R2; dimensionless; negative values retained",
                        outcome_source=str(folder / "summary.json"),
                        validation_source=str(folder / "validation.json"),
                        rate_source=rates[0]["source"],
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
