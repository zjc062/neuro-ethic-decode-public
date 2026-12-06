"""Reconcile recorded allocation seconds and the EEG and intracortical outcome summaries."""

from .common import check_scope, close, finite, indexed, read_json

TERMINAL = {
    "completed",
    "failed",
    "cancelled",
    "cancelled_before_start",
    "timeout",
    "preempted",
    "node_fail",
    "out_of_memory",
    "boot_fail",
    "deadline",
    "revoked",
}
CONDITIONS = {
    "T12": {"0": "imagined", "1": "attempted"},
    "T15": {"0": "imaginedlistening", "1": "attempted"},
    "T16": {"0": "imagined", "1": "mimed"},
    "T17": {"0": "imaginedlistening", "1": "attempted"},
}


def check_allocations(task, receipt, summary):
    """Reconcile whole-task allocation times against saved per-attempt records.

    Parameters
    ----------
    task : str
        E1 (encoding), E2 (EEG repetitions) or E3 (word transfer).
    receipt : dict
        Saved accounting or launch record, including terminal allocation attempts.
    summary : dict
        Original completed outcome summary identifying the full E2 or E3 run.

    Returns
    -------
    cpu_seconds, gpu_seconds : tuple of float
        Whole-task elapsed allocation seconds multiplied by allocated CPU/GPU counts.
        E3 records CPU seconds per attempt and a single aggregate GPU value.
    """
    allocations = indexed(receipt["jobs"], ("job_id",), f"{task} allocation")
    if not allocations:
        raise ValueError(f"No recorded allocations for {task}")
    if task in ("E2", "E3"):
        full = allocations[str(summary["job_id"]),]
        check_scope(
            full["state"].lower(), "completed", f"{task} full inference/fit state"
        )
    cpu_seconds = gpu_seconds = 0
    for allocation in allocations.values():
        state = allocation["state"].lower().split()
        if not state or state[0] not in TERMINAL:
            raise ValueError(f"Incomplete {task} allocation")
        if task == "E3":
            seconds = finite(allocation["allocated_cpu_seconds"], "allocated CPU seconds")
            if seconds < 0:
                raise ValueError("Negative allocated CPU time")
            cpu_seconds += seconds
            continue
        elapsed = finite(allocation["elapsed_seconds"], "elapsed seconds")
        if task == "E1":
            cpus, gpus = allocation["allocated_cpus"], allocation["gpu_count"]
        else:
            cpus, gpus = allocation["resources"]["cpus"], allocation["resources"]["gpu"]
        if elapsed < 0 or any(
            type(count) is not int or count < 0 for count in (cpus, gpus)
        ):
            raise ValueError(f"Invalid {task} allocation time or size")
        if task == "E1" and elapsed > 0 and cpus == 0:
            raise ValueError("Positive E1 allocation time requires an allocated CPU")
        if task == "E2":
            if state[0] == "cancelled_before_start":
                close(elapsed, 0, "time for cancellation before start")
            else:
                close(
                    allocation["allocated_cpu_seconds"],
                    elapsed * cpus,
                    "E2 allocated CPU seconds",
                )
        cpu_seconds += elapsed * cpus
        gpu_seconds += elapsed * gpus
    close(
        receipt["total_allocated_cpu_seconds"],
        cpu_seconds,
        f"{task} allocated CPU seconds",
    )
    gpu_key = "gpu_seconds" if task == "E3" else "total_gpu_seconds"
    close(receipt[gpu_key], gpu_seconds, f"{task} allocated GPU seconds")
    return cpu_seconds, gpu_seconds


def eeg_outcomes(summary):
    """Extract aligned repetition yields after checking the EEG controls.

    Parameters
    ----------
    summary : dict
        Nine repetition/control conditions for ten participants and 200 shared
        images. The all-target-present denominator is specific to each repetition.

    Returns
    -------
    list of dict
        Six yield and query-count rows for one, two and four repetitions.
    """
    check_scope(
        (summary["participants"], summary["repeats"]),
        (10, [1, 2, 4]),
        "EEG repetitions scope",
    )
    conditions = indexed(
        summary["conditions"], ("repeats", "variant"), "EEG repetition condition"
    )
    expected = {
        (r, v) for r in (1, 2, 4) for v in ("aligned", "pairing_control", "no_eeg_prior")
    }
    check_scope(set(conditions), expected, "EEG repetitions and controls")
    outcomes = []
    scope = (
        "Ten participants and 200 shared images. Repetition changes the number of query "
        "opportunities. Yield is the fraction retained and correct under frozen cutoffs."
    )
    for repeat, n in ((1, 8000), (2, 4000), (4, 2000)):
        condition = conditions[repeat, "aligned"]
        check_scope(condition["n_queries"], n, "EEG query denominator")
        value = finite(condition["means"]["present_correct_yield"], "EEG yield")
        if not 0 <= value <= 1:
            raise ValueError("EEG retained yield must be a fraction")
        outcomes.extend(
            [
                dict(
                    component=f"correct retained yield R{repeat}",
                    value=value,
                    unit="fraction of all target-present queries",
                    scope=scope,
                ),
                dict(
                    component=f"target-present query count R{repeat}",
                    value=n,
                    unit="queries across ten participants",
                    scope=scope,
                ),
            ]
        )
    close(
        summary["primary_mean_R4_minus_R1"],
        conditions[4, "aligned"]["means"]["present_correct_yield"]
        - conditions[1, "aligned"]["means"]["present_correct_yield"],
        "EEG primary yield difference",
    )
    return outcomes


def transfer_outcomes(summary, receipt):
    """Reconcile the word transfer gap across four participant sessions.

    Parameters
    ----------
    summary, receipt : dict
        Completed cross- and within-condition fits and their saved accounting
        record. Participant keys are T12, T15, T16 and T17.

    Returns
    -------
    list of dict
        Equal-person cross-minus-within balanced-accuracy difference and trial count.
    """
    check_scope(
        (summary["n_participants"], summary["n_trials"]),
        (4, 1421),
        "word transfer coverage",
    )
    pairs = (
        ("full_word_fits", "word_model_fits"),
        ("full_binary_fits", "behavior_model_fits"),
        ("profile_fits", "profile_model_fits"),
    )
    for receipt_key, summary_key in pairs:
        check_scope(
            receipt[receipt_key], summary[summary_key], f"word transfer {summary_key}"
        )
    check_scope(
        summary["condition_encoding_by_participant"],
        CONDITIONS,
        "instructed-condition labels",
    )
    people = indexed(
        summary["participants"], ("participant",), "word transfer participant"
    )
    check_scope(set(people), {(s,) for s in CONDITIONS}, "word transfer participants")
    gap = finite(summary["primary_equal_person_transfer_gap"], "transfer gap")
    close(
        gap,
        sum(
            finite(p["primary_transfer_gap"], "participant transfer gap")
            for p in people.values()
        )
        / len(people),
        "equal-person transfer gap",
    )
    scope = (
        "One session per participant. T12 performed imagined/attempted conditions, T15 and T17 "
        "imaginedlistening/attempted, and T16 imagined/mimed."
    )
    return [
        dict(
            component="equal-person cross-minus-within word balanced-accuracy gap",
            value=gap,
            unit="balanced-accuracy difference (fraction)",
            scope=scope,
        ),
        dict(
            component="evaluated trial count",
            value=summary["n_trials"],
            unit="trials across four participant sessions",
            scope=scope,
        ),
    ]


def task_resources(task, folder):
    """Read measured outcomes and allocation times for a completed task.

    Parameters
    ----------
    task : str
        E1 (encoding), E2 (EEG repetitions) or E3 (word transfer).
    folder : pathlib.Path
        Directory containing the native summary, validation and accounting files.

    Returns
    -------
    dict
        Source paths, whole-task CPU/GPU allocation seconds and measured outcome rows.
    """
    summary_path = folder / "summary.json"
    resource_path = folder / (
        "launches.json" if task == "E2" else "resource_accounting.json"
    )
    summary = read_json(summary_path)
    receipt = read_json(resource_path)
    check_scope(summary["status"], "complete", f"{task} summary status")
    check_scope(
        read_json(folder / "validation.json")["status"],
        "passed",
        f"{task} validation status",
    )
    state_key, state_value = {
        "E1": ("status", "complete"),
        "E2": ("execution_status", "complete"),
        "E3": ("status", "all_e3_jobs_terminal"),
    }[task]
    check_scope(receipt[state_key], state_value, f"{task} resource accounting status")
    cpu, gpu = check_allocations(task, receipt, summary)
    if task == "E2":
        outcomes = eeg_outcomes(summary)
        scope = "Whole-task allocations for profiling and inference, including failed or cancelled attempts."
    elif task == "E3":
        outcomes = transfer_outcomes(summary, receipt)
        scope = "Whole-task allocations covering profiling, fitting, failed attempts, and saved-output validation."
    else:
        outcomes = []
        scope = "Elapsed allocation across all recorded phases, including failed or cancelled attempts."
    return dict(
        status="complete",
        source=str(resource_path),
        outcome_source=str(summary_path),
        allocated_cpu_seconds=cpu,
        allocated_gpu_seconds=gpu,
        resource_scope=scope,
        outcome_rows=outcomes,
    )
