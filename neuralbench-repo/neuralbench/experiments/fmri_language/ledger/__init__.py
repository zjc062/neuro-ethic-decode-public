"""Export the recording and resource ledger from completed experiments' saved summaries."""

import csv
import io
import json
from hashlib import sha256
from pathlib import Path

from .common import finite, read_csv, read_json
from .encoding import encoding_tables, facility_fees
from .tasks import task_resources


def ledger_rows(directories, profile_path, budgets, linked, resources):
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
        Each of the nineteen unknown burdens has an empty value.
    """
    rows = []
    source_hashes = {}

    def add(task, component, value, unit, evidence, source, scope):
        if source not in source_hashes:
            path = Path(source)
            source_hashes[source] = (
                sha256(path.read_bytes()).hexdigest() if path.is_file() else ""
            )
        rows.append(
            dict(
                task=task,
                component=component,
                value=value,
                unit=unit,
                evidence=evidence,
                source=str(source),
                source_sha256=source_hashes[source],
                scope=scope,
            )
        )

    protocol = "Recording requirements and resource ledger protocol"
    add(
        "all",
        "new participant recording for this reanalysis",
        0,
        "sessions",
        "protocol-derived",
        protocol,
        "Existing public recordings",
    )
    add("E1", "participant count", 3, "people", "protocol-derived", protocol, "S1 to S3")
    add(
        "E1",
        "personal training budgets",
        "10;25;50;100",
        "percent of training recording duration",
        "protocol-derived",
        protocol,
        "Target budgets for complete training stories",
    )
    add(
        "E1",
        "fMRI response sampling interval",
        2,
        "seconds",
        "source-reported",
        "Tang semantic-decoding stimulus utilities",
        "Native response TR before trimming or delays",
    )
    add(
        "E2",
        "participant count",
        10,
        "people",
        "source-reported",
        directories["E2"] / "summary.json",
        "The same participants supply repeated recordings",
    )
    add(
        "E2",
        "recordings per query",
        "1;2;4",
        "repetitions",
        "protocol-derived",
        protocol,
        "Same four selected recordings per image, with R2 pairs crossing sessions",
    )
    add(
        "E2",
        "model input per repetition",
        1,
        "seconds",
        "source-reported",
        "EEG inference profiling protocol",
        "63 channels, 200 samples at 200 Hz",
    )
    add(
        "E2",
        "new training",
        0,
        "fits",
        "protocol-derived",
        protocol,
        "Existing participant-specific pretrained-initialized DEV-selected checkpoints",
    )
    add(
        "E3",
        "participant count",
        4,
        "people",
        "source-reported",
        directories["E3"] / "summary.json",
        "T12, T15, T16, T17",
    )
    add(
        "E3",
        "readout observation window",
        0.5,
        "seconds",
        "protocol-derived",
        protocol,
        "Released prefiltered features after the known go cue",
    )
    add(
        "E4",
        "independent human review workload",
        2364,
        "single-output judgments",
        "protocol-derived",
        protocol,
        "591 pairs, two outputs, two annotators, excluding pilots and adjudication",
    )
    add(
        "E4",
        "new model inference",
        0,
        "calls",
        "protocol-derived",
        protocol,
        "Saved text outputs only",
    )
    components = (
        "participant preparation/screening",
        "operator setup/calibration",
        "breaks and intertrial intervals",
        "failed/aborted acquisition",
        "equipment/facility establishment",
        "maintenance and long-term support",
    )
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
            "Participant 1, batch 1, CPU forward pass, 20 repetitions",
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
        "Three participants and four budgets per participant",
    )
    add(
        "E1",
        "outcome-linked hypothetical fee scenarios",
        len(linked),
        "scenario rows",
        "scenario-assumed fees with measured outcomes",
        resources["E1"]["outcome_source"],
        "Six hypothetical fees reuse each measured outcome",
    )
    unknown = [row for row in rows if row["evidence"] == "unknown"]
    if len(unknown) != 19 or any(row["value"] != "" for row in unknown):
        raise ValueError(
            "Expected nineteen blank setup, acquisition, device, and support burdens"
        )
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


README = """# Recording burden and illustrative fee scenarios

Each ledger row identifies the source, unit and evidence type. Blank burdens require
study records for acquisition, setup, equipment or support. The EEG epoch and neural
readout window measure model input duration. CPU and GPU seconds are measured
allocation times for the whole task, including the attempts in its accounting file.

The Stanford Lucas Center Peak MR facility scenarios use the FY27 rates effective
September 1, 2026 and recorded October 27, 2026. One technologist is included.
Each scenario assumes one visit per source session for one participant. Recording
time for the selected training stories is summed by session, then overhead of 0,
15 or 30 minutes is added to each visit. Each visit is rounded upward to a half-hour
billing unit. These illustrative reacquisition fees exclude the held-out evaluation,
participant payments and other services. The separate fixed-hour scenarios cover
0.5, 1, 2 and 4 hours. Source: https://lucascenter.stanford.edu/rates/

The outcome-fee table pairs each of twelve participant-budget outcomes with six
fee assumptions. Baseline and augmented mean voxelwise R2 values and their paired
difference are dimensionless. Negative values are retained. EEG repetition changes
the number of query opportunities. Word transfer compares instructed conditions that
differ across participants. The ledger cannot establish comparative cost effectiveness.
"""


def finalize(encoding_dir, eeg_dir, transfer_dir, profile_dir, output_dir):
    """Export the recording-resource ledger from three completed experiments.

    Parameters
    ----------
    encoding_dir : str or pathlib.Path
        Tang encoding summary.json, validation.json, resource_accounting.json,
        story_inputs.json, input_readiness.json and paired_outcomes.csv. The
        frozen training order supplies four whole-story budgets for S1–S3.
        Each model evaluates the same held-out story, wheretheressmoke.
    eeg_dir : str or pathlib.Path
        THINGS-EEG2 repetition summary.json, validation.json and launches.json.
    transfer_dir : str or pathlib.Path
        Kunz word transfer summary.json, validation.json and resource_accounting.json
        for participants T12, T15, T16 and T17.
    profile_dir : str or pathlib.Path
        Directory containing the saved CPU inference_profile.json. Existing
        rate_sources.csv, fee_scenarios.csv and encoding_training_fee_scenarios.csv
        are checked against the regenerated scenarios when present here.
    output_dir : str or pathlib.Path
        Destination for the ledger, source rates, assumed fees, linked outcomes,
        and validation and status reports.

    Returns
    -------
    dict
        Status and table counts, linkage information and outstanding unknown burdens.
        Each of the twelve participant-budget outcomes contributes six fee rows.
    """
    directories = {
        "E1": Path(encoding_dir),
        "E2": Path(eeg_dir),
        "E3": Path(transfer_dir),
    }
    profile_dir = Path(profile_dir)
    rates, scenarios = facility_fees()
    budgets, fees, linked = encoding_tables(directories["E1"], rates)
    resources = {
        task: task_resources(task, folder) for task, folder in directories.items()
    }
    rows = ledger_rows(
        directories, profile_dir / "inference_profile.json", budgets, linked, resources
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
    status = dict(
        status="partial_resource_ledger",
        ledger_rows=len(rows),
        rate_rows=len(rates),
        fee_scenarios=len(scenarios),
        encoding_training_fee_scenarios=len(fees),
        encoding_outcome_fee_scenarios=len(linked),
        encoding_outcome_linkage=dict(
            status="complete", paired_outcomes=12, scenario_rows=len(linked)
        ),
        encoding_resource_linkage=resources["E1"],
        completed_task_linkage={task: resources[task] for task in ("E2", "E3")},
        inference_profile_complete=True,
        remaining=["Study-specific acquisition/setup/support costs are unavailable"],
    )
    validation = dict(
        status="passed",
        paired_outcomes=12,
        fee_assumptions_per_outcome=6,
        scenario_rows=len(linked),
        unknown_burden_rows=19,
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
    (output / "README.md").write_text(README, encoding="utf-8")
    for name, data in (
        ("status.json", status),
        ("final_encoding_export_validation.json", validation),
    ):
        (output / name).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return status
