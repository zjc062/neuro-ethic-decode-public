"""Export the recording and resource ledger from completed experiments' saved summaries."""

import csv
import io
import json
from pathlib import Path

from .common import finite, read_csv, read_json, read_protocol
from .encoding import encoding_tables, facility_fees
from .tasks import task_resources


def ledger_rows(directories, profile_path, budgets, linked, resources, settings=None):
    """Assemble recording, setup, support, compute and measured outcome rows.

    Parameters
    ----------
    directories : dict of str to pathlib.Path
        Saved output directories keyed by task E1, E2 and E3.
    profile_path : pathlib.Path
        EEG CPU inference profile with latency in milliseconds, load time in seconds
        and peak process memory in MiB.
    budgets, linked : list of dict
        Four whole-story training budgets and their 72 participant-level fee links.
    resources : dict
        Measured outcome and allocation records keyed by task.

    Returns
    -------
    list of dict
        Ledger rows with value, unit, source, evidence class and interpretation scope.
        Each unknown burden has an empty value.
    """
    rows = []

    def add(task, component, value, unit, evidence, source, scope):
        rows.append(
            dict(
                task=task,
                component=component,
                value=value,
                unit=unit,
                evidence=evidence,
                source=str(source),
                scope=scope,
            )
        )

    settings = read_protocol() if settings is None else settings
    encoding = settings["encoding"]
    repetition = settings["eeg_repetitions"]
    profile_scope = settings["inference_profile"]
    transfer = settings["word_transfer"]
    transfer_subjects = transfer["condition_encoding_by_participant"]
    review = settings["human_review"]
    facility = settings["facility"]
    protocol = "Recording requirements and resource ledger protocol"
    add(
        "all",
        "new participant recording for this reanalysis",
        settings["new_recording_sessions"],
        "sessions",
        "protocol-derived",
        protocol,
        "Existing public recordings",
    )
    add(
        "E1",
        "participant count",
        len(encoding["subjects"]),
        "people",
        "protocol-derived",
        protocol,
        ", ".join(encoding["subjects"]),
    )
    add(
        "E1",
        "personal training budgets",
        ";".join(f"{100 * f:g}" for f in encoding["training_fractions"]),
        "percent of training recording duration",
        "protocol-derived",
        protocol,
        "Target budgets for complete training stories",
    )
    add(
        "E1",
        "fMRI response sampling interval",
        encoding["sampling_interval_seconds"],
        "seconds",
        "source-reported",
        "Tang semantic-decoding stimulus utilities",
        "Native response TR before trimming or delays",
    )
    add(
        "E2",
        "participant count",
        repetition["participants"],
        "people",
        "source-reported",
        directories["E2"] / "summary.json",
        "The same participants supply repeated recordings",
    )
    add(
        "E2",
        "recordings per query",
        ";".join(map(str, repetition["repeats"])),
        "repetitions",
        "protocol-derived",
        protocol,
        f"Same {repetition['recordings_per_image']} selected recordings per image, with R2 pairs crossing sessions",
    )
    window_seconds = profile_scope["samples"] / profile_scope["sampling_hz"]
    add(
        "E2",
        "model input per repetition",
        int(window_seconds) if window_seconds.is_integer() else window_seconds,
        "seconds",
        "source-reported",
        "EEG inference profiling protocol",
        f"{profile_scope['channels']} channels, {profile_scope['samples']} samples at {profile_scope['sampling_hz']} Hz",
    )
    add(
        "E2",
        "new training",
        repetition["new_training_fits"],
        "fits",
        "protocol-derived",
        protocol,
        "Existing participant-specific pretrained-initialized DEV-selected checkpoints",
    )
    add(
        "E3",
        "participant count",
        len(transfer_subjects),
        "people",
        "source-reported",
        directories["E3"] / "summary.json",
        ", ".join(transfer_subjects),
    )
    add(
        "E3",
        "readout observation window",
        transfer["readout_window_seconds"],
        "seconds",
        "protocol-derived",
        protocol,
        "Released prefiltered features after the known go cue",
    )
    add(
        "E4",
        "independent human review workload",
        review["utterance_pairs"] * review["outputs_per_pair"] * review["annotators"],
        "single-output judgments",
        "protocol-derived",
        protocol,
        f"{review['utterance_pairs']} pairs, {review['outputs_per_pair']} outputs, {review['annotators']} annotators, excluding pilots and adjudication",
    )
    add(
        "E4",
        "new model inference",
        review["new_inference_calls"],
        "calls",
        "protocol-derived",
        protocol,
        "Saved text outputs only",
    )
    components = settings["unmeasured_components"]
    for task in directories:
        for component in components:
            add(
                task,
                component,
                "",
                "minutes or monetary amount",
                "unknown",
                protocol,
                "Requires study-specific records",
            )
    add(
        "E3",
        "implant surgery and follow-up",
        "",
        "episodes/time/monetary amount",
        "unknown",
        protocol,
        "Separate system-establishment burden",
    )
    profile = read_json(profile_path)
    participant = profile.get("subject", profile_scope["participant"])
    batch = profile.get("batch_size", profile_scope["batch_size"])
    device = str(profile.get("device", profile_scope["device"])).upper()
    repetitions = profile.get("timed_forwards", profile_scope["timed_forwards"])
    for key, unit in (
        ("median_latency_ms", "milliseconds"),
        ("p95_latency_ms", "milliseconds"),
        ("model_load_seconds", "seconds"),
        ("whole_process_peak_rss_mib", "MiB"),
    ):
        add(
            "A1",
            key,
            finite(profile[key], key),
            unit,
            "measured",
            profile_path,
            f"Participant {participant}, batch {batch}, {device} forward pass, {repetitions} repetitions",
        )
    for budget in budgets:
        add(
            "E1",
            f"realized training recording budget {budget['fraction']:g}",
            budget["recording_seconds"] / 60,
            "minutes",
            "protocol-derived",
            directories["E1"] / "input_readiness.json",
            "Native training-story response coverage. Evaluation and appointment overhead are excluded.",
        )
    for task, resource in resources.items():
        for component, key, unit in (
            (
                "current analysis compute",
                "allocated_cpu_seconds",
                "CPU allocation seconds",
            ),
            (
                "current analysis GPU allocation",
                "allocated_gpu_seconds",
                "GPU allocation seconds",
            ),
        ):
            add(
                task,
                component,
                resource[key],
                unit,
                "measured",
                resource["source"],
                resource["resource_scope"],
            )
        for row in resource["outcome_rows"]:
            add(
                task,
                row["component"],
                row["value"],
                row["unit"],
                "measured",
                resource["outcome_source"],
                row["scope"],
            )
    outcomes = len({(r["subject"], r["training_fraction"]) for r in linked})
    add(
        "E1",
        "validated participant-budget paired outcomes",
        outcomes,
        "participant-budget outcomes",
        "measured",
        resources["E1"]["outcome_source"],
        f"{len(encoding['subjects'])} participants and {len(budgets)} budgets per participant",
    )
    add(
        "E1",
        "outcome-linked hypothetical fee scenarios",
        len(linked),
        "scenario rows",
        "scenario-assumed fees with measured outcomes",
        resources["E1"]["outcome_source"],
        f"{len(facility['rates']) * len(facility['overhead_minutes_per_session'])} hypothetical fees reuse each measured outcome",
    )
    unknown = [row for row in rows if row["evidence"] == "unknown"]
    if len(unknown) != len(directories) * len(components) + 1 or any(
        row["value"] != "" for row in unknown
    ):
        raise ValueError("Expected a blank row for each unmeasured burden")
    return rows


def csv_text(rows):
    """Serialize a table using its first row's column order.

    Parameters
    ----------
    rows : list of dict
        A nonempty sequence of records with a shared schema.

    Returns
    -------
    str
        CSV including its column header.
    """
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def ledger_readme(facility, pairs, assumptions):
    """Describe the assumptions behind the exported fee and outcome tables."""
    overhead = ", ".join(f"{v:g}" for v in facility["overhead_minutes_per_session"])
    hours = ", ".join(f"{v:g}" for v in facility["assumed_billed_hours"])
    return f"""# Recording burden and illustrative fee scenarios

Each ledger row identifies the source, unit and evidence type. Blank burdens require
study records for acquisition, setup, equipment or support. The EEG epoch and neural
readout window measure model input duration. CPU and GPU seconds are measured
allocation times for the whole task, including the attempts in its accounting file.

{facility["facility"]} lists {facility["service"]} rates effective {facility["effective_date"]},
recorded {facility["accessed_date"]}. The published description of coverage reads
“{facility["includes"]}”.
Each scenario assumes one visit per source session for one participant. Recording
time for the selected training stories is summed by session. Overhead scenarios
add {overhead} minutes per visit. Each visit is rounded upward in increments of
{facility["billing_interval_hours"]:g} hours. These illustrative reacquisition fees
exclude the held-out evaluation, participant payments and other services. The
fixed-hour scenarios cover {hours} hours. [Facility rates]({facility["source"]})

The outcome-fee table pairs each of {pairs} participant-budget outcomes with
{assumptions} fee assumptions. Baseline and augmented mean voxelwise R2 values and
their paired difference are dimensionless. Negative values are retained. EEG
repetition changes the number of query opportunities. Word transfer compares
instructed conditions that differ across participants. The ledger cannot establish
comparative cost effectiveness.
"""


def finalize(encoding_dir, eeg_dir, transfer_dir, profile_dir, output_dir, config=None):
    """Export the recording-resource ledger from three completed experiments.

    Parameters
    ----------
    encoding_dir : str or pathlib.Path
        Tang encoding summary.json, validation.json, resource_accounting.json,
        story_inputs.json, input_readiness.json and paired_outcomes.csv. The
        frozen training order supplies the configured whole-story budgets.
    eeg_dir : str or pathlib.Path
        THINGS-EEG2 repetition summary.json, validation.json and launches.json.
    transfer_dir : str or pathlib.Path
        Kunz word transfer summary.json, validation.json and resource_accounting.json
        for the configured participant cohort.
    profile_dir : str or pathlib.Path
        Directory containing the saved CPU inference_profile.json. Existing
        rate_sources.csv, fee_scenarios.csv and encoding_training_fee_scenarios.csv
        are checked against the regenerated scenarios when present here.
    output_dir : str or pathlib.Path
        Destination for the ledger, source rates, assumed fees, linked outcomes,
        and validation and status reports.
    config : str or pathlib.Path, optional
        Study scope, dated facility rates and fee assumptions.

    Returns
    -------
    dict
        Status and table counts, linkage information and outstanding unknown burdens.
        Each participant-budget outcome is linked to every fee assumption.
    """
    directories = {
        "E1": Path(encoding_dir),
        "E2": Path(eeg_dir),
        "E3": Path(transfer_dir),
    }
    profile_dir = Path(profile_dir)
    settings = read_protocol(config)
    facility = settings["facility"]
    rates, scenarios = facility_fees(facility)
    budgets, fees, linked = encoding_tables(
        directories["E1"],
        rates,
        settings["encoding"],
        facility["overhead_minutes_per_session"],
    )
    resources = {
        task: task_resources(task, folder, settings)
        for task, folder in directories.items()
    }
    rows = ledger_rows(
        directories,
        profile_dir / "inference_profile.json",
        budgets,
        linked,
        resources,
        settings,
    )
    fees_and_rates = {
        "encoding_training_fee_scenarios.csv": fees,
        "fee_scenarios.csv": scenarios,
        "rate_sources.csv": rates,
    }
    for name, values in fees_and_rates.items():
        if (profile_dir / name).exists():
            previous = read_csv(profile_dir / name)
            if previous != list(csv.DictReader(io.StringIO(csv_text(values)))):
                raise ValueError(f"Previously exported fee assumptions differ: {name}")
    pairs = len({(row["subject"], row["training_fraction"]) for row in linked})
    assumptions = len(rates) * len(facility["overhead_minutes_per_session"])
    status = dict(
        status="partial_resource_ledger",
        ledger_rows=len(rows),
        rate_rows=len(rates),
        fee_scenarios=len(scenarios),
        encoding_training_fee_scenarios=len(fees),
        encoding_outcome_fee_scenarios=len(linked),
        encoding_outcome_linkage=dict(
            status="complete", paired_outcomes=pairs, scenario_rows=len(linked)
        ),
        encoding_resource_linkage=resources["E1"],
        completed_task_linkage={task: resources[task] for task in ("E2", "E3")},
        inference_profile_complete=True,
        remaining=["Study-specific acquisition/setup/support costs are unavailable"],
    )
    validation = dict(
        status="passed",
        paired_outcomes=pairs,
        fee_assumptions_per_outcome=assumptions,
        scenario_rows=len(linked),
        unknown_burden_rows=sum(row["evidence"] == "unknown" for row in rows),
        unknown_values_preserved=True,
        reconciled_outcome_csv_checked=True,
    )
    tables = {
        "ledger.csv": rows,
        **fees_and_rates,
        "encoding_outcome_fee_scenarios.csv": linked,
    }
    output = Path(output_dir)
    output.mkdir(exist_ok=True, parents=True)
    for name, values in tables.items():
        (output / name).write_bytes(csv_text(values).encode("utf-8"))
    (output / "README.md").write_text(
        ledger_readme(facility, pairs, assumptions), encoding="utf-8"
    )
    for name, data in (
        ("status.json", status),
        ("final_encoding_export_validation.json", validation),
    ):
        (output / name).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return status
