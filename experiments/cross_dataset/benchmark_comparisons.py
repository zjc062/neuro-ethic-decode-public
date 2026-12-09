"""Descriptive controls for the released NeuralBench EEG score table.

A task contributes once to each group contrast. Dummy-to-perfect normalization
preserves metric direction and is defined only for a published, valid dummy.
"""

import csv
import json
import math
import os
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from neuralbench.plots._constants import (
    METRIC_HIGHER_IS_BETTER,
    METRIC_PERFECT_SCORE,
    TASK_CATEGORIES,
)
from neuralbench.plots._models import MODELS

SETTINGS = Path(__file__).resolve().parents[2] / "settings"


def _split_evidence(split):
    # Deliberately do not use the upstream classifier's within-subject default
    # or valid_split_by fallback as evidence about the actual test split.
    kind = split.get("name", "unknown")
    key = split.get("split_by")
    query = split.get("test_split_query")
    if key:
        return "group:" + key, key == "subject", "split_by=" + key
    if query and query != "null":
        for unit in ("subject", "release", "session", "sequence_id", "run"):
            if unit in query:
                person = (
                    True if unit == "subject" else (None if unit == "release" else False)
                )
                return "query:" + unit, person, query
        return "unknown_predefined", None, query
    if kind == "SimilaritySplit":
        return (
            "similarity_split_unit_unknown",
            None,
            "SimilaritySplit; no explicit person grouping",
        )
    return (
        "unknown_predefined",
        None,
        "No explicit test grouping/query; validation grouping not used as proxy",
    )


def _describe(values):
    if not values:
        return dict(
            n_tasks=0,
            mean=None,
            median=None,
            minimum=None,
            maximum=None,
            positive_tasks=0,
        )
    return dict(
        n_tasks=len(values),
        mean=statistics.mean(values),
        median=statistics.median(values),
        minimum=min(values),
        maximum=max(values),
        positive_tasks=sum(v > 0 for v in values),
    )


def analyze(
    score_snapshot: str | Path | None = None,
    output_dir: str | Path | None = None,
    task_configs: str | Path | None = None,
    *,
    config: str | Path | None = None,
) -> dict:
    """Summarize the released EEG scores across tasks and model families.

    Parameters
    ----------
    score_snapshot : str or pathlib.Path
        Released JSON score table with a published mean, standard deviation and
        rank for each available model/task pair.
    output_dir : str or pathlib.Path
        Directory for task_contrasts.json, model_task_cells.csv and summary.json.
    task_configs : str or pathlib.Path
        Directory containing one task/config.yaml per EEG task, used to label
        dataset families and documented test-set splits.
    config : str or pathlib.Path
        Released table dimensions, dataset families and pretraining overlap rules.

    Returns
    -------
    dict
        The summary also saved to summary.json. Each eligible score is expressed
        as (score - dummy) / (perfect - dummy). The primary estimate gives equal
        weight to each task's foundation-minus-classic model-group mean. Sensitivity
        analyses vary group aggregation, exclusions, overlap and stratification.
    """
    defaults: dict[str, str] = {}
    if None in (score_snapshot, task_configs, output_dir, config):
        # Python callers that omit an argument use the same defaults as main.py.
        catalog = yaml.safe_load((SETTINGS / "experiment.yaml").read_text())
        defaults = catalog["experiments"]["cross_dataset/benchmark_comparisons"][
            "parameters"
        ]
    config_path = (
        Path(config) if config is not None else SETTINGS.parent / defaults["config"]
    )
    protocol = json.loads(config_path.read_text())
    score_snapshot = Path(
        score_snapshot if score_snapshot is not None else defaults["score_snapshot"]
    )
    output = Path(output_dir if output_dir is not None else defaults["output_dir"])
    task_configs = Path(
        task_configs if task_configs is not None else defaults["task_configs"]
    )
    aliases = {(a["model"], a["task"]): a for a in protocol["overlap_aliases"]}
    task_families = {
        task: (family, rule["study_prefix"])
        for family, rule in protocol["task_families"].items()
        for task in rule["tasks"]
    }
    scores = json.loads(score_snapshot.read_text())
    registry = {m.cli_name: m for m in MODELS if m.cli_name and m.device == "eeg"}
    categories = {task: cat for cat, tasks in TASK_CATEGORIES.items() for task in tasks}
    model_categories = {entry["name"]: entry["category"] for entry in scores["models"]}
    groups = {
        group: [model for model, family in model_categories.items() if family == group]
        for group in ("foundation", "classic")
    }
    expected = protocol["expected_counts"]
    observed = {"tasks": len(scores["tasks"]), **{g: len(m) for g, m in groups.items()}}
    if expected != observed:
        raise ValueError(
            f"Expected released EEG score table counts {expected}, found {observed}"
        )
    modeled = groups["foundation"] + groups["classic"]
    for group, names in groups.items():
        for name in names:
            if registry[name].family != group:
                raise ValueError(
                    f"Published category {group!r} disagrees with registry for {name!r}"
                )
    rows, cell_rows = [], []
    for task in scores["tasks"]:
        task_name, task_id = task["name"], task["id"]
        raw = scores["results"][task_id]
        yaml_path = task_configs / task_name / "config.yaml"
        # BaseLoader reads configuration as plain data without executing tags.
        task_config = yaml.load(yaml_path.read_text(), Loader=yaml.BaseLoader)
        study = task_config["data"]["study"]["source"]["name"]
        split = task_config["data"]["study"]["split"]
        split_stratum, heldout_person, split_source = _split_evidence(split)
        family = protocol["study_families"].get(study, study)
        if task_name in task_families:
            family, study_prefix = task_families[task_name]
            if not study.startswith(study_prefix):
                raise ValueError(
                    f"Unexpected {family} source {study!r} for {task_name!r}"
                )
        metric = task["metric"]
        higher = METRIC_HIGHER_IS_BETTER[metric]
        if higher == task["lower_is_better"]:
            raise ValueError(f"Metric direction disagrees between registry and {task_id}")
        perfect = METRIC_PERFECT_SCORE[metric]
        dummy = raw.get("dummy", {}).get("mean")
        eligible = (
            dummy is not None and ((perfect - dummy) if higher else (dummy - perfect)) > 0
        )
        row = dict(
            task_id=task_id,
            task=task_name,
            objective=task["objective"],
            metric=metric,
            higher_is_better=higher,
            perfect_score=perfect,
            dummy_score=dummy,
            normalization_eligible=eligible,
            source_study=study,
            dataset_family=family,
            task_category=categories[task_name],
            test_split_stratum=split_stratum,
            heldout_person_explicit=heldout_person,
            test_split_evidence=split_source,
            raw_split=split,
            config_source=os.path.relpath(yaml_path, output),
            current_config_join_not_run_embedded=True,
            missing_models=[name for name in modeled if name not in raw],
            scores={name: entry["mean"] for name, entry in raw.items()},
            normalized_scores={},
            documented_overlap_models=[],
        )
        for model, entry in raw.items():
            if not all(math.isfinite(entry[key]) for key in ("mean", "std")):
                raise ValueError(f"Nonfinite published score for {task_id}/{model}")
            norm = (entry["mean"] - dummy) / (perfect - dummy) if eligible else None
            if norm is not None:
                row["normalized_scores"][model] = norm
            overlap = model in registry and study in (
                registry[model].pretraining_overlap or ()
            )
            overlap_source = (
                "official model registry exact study match"
                if overlap
                else "not documented in used registry"
            )
            alias = aliases.get((model, task_name))
            if alias:
                if study != alias["task_study"] or alias["registry_study"] not in (
                    registry[model].pretraining_overlap or ()
                ):
                    raise ValueError(
                        f"Task {task_name!r} and model {model!r} disagree with the configured overlap alias"
                    )
                overlap = True
                overlap_source = alias["evidence"]
            if overlap:
                row["documented_overlap_models"].append(model)
            cell_rows.append(
                dict(
                    task_id=task_id,
                    model=model,
                    category=model_categories[model],
                    mean=entry["mean"],
                    published_std=entry["std"],
                    published_rank=entry["rank"],
                    metric=metric,
                    strict_dummy_normalized=norm,
                    overlap_status="documented" if overlap else "not documented",
                    overlap_evidence=overlap_source,
                )
            )
        for statistic in ["mean", "median"]:
            fn = getattr(statistics, statistic)
            values = {
                g: fn([raw[m]["mean"] for m in members if m in raw])
                for g, members in groups.items()
            }
            row["raw_group_" + statistic] = values
            row["raw_directional_difference_" + statistic] = (
                values["foundation"] - values["classic"]
            ) * (1 if higher else -1)
        rows.append(row)

    def summary(
        selected, *, group_statistic="mean", drop_model=None, overlap_filter=None
    ):
        contrasts, included = [], []
        for row in selected:
            if not row["normalization_eligible"]:
                continue
            group_values = {}
            for group, members in groups.items():
                kept = [
                    m
                    for m in members
                    if m != drop_model and m in row["normalized_scores"]
                ]
                if overlap_filter:
                    if overlap_filter.get("exclude_documented_overlap"):
                        kept = [
                            m for m in kept if m not in row["documented_overlap_models"]
                        ]
                    excluded = overlap_filter.get("exclude_tasks_by_model", {})
                    kept = [m for m in kept if row["task"] not in excluded.get(m, ())]
                if kept:
                    group_values[group] = getattr(statistics, group_statistic)(
                        [row["normalized_scores"][m] for m in kept]
                    )
            if len(group_values) == 2:
                contrasts.append(group_values["foundation"] - group_values["classic"])
                included.append(row["task"])
        return dict(
            **_describe(contrasts),
            tasks=included,
            normalized_difference_by_task=dict(zip(included, contrasts)),
        )

    primary = summary(rows)
    missing = {
        m["name"]: [
            t["name"]
            for t in scores["tasks"]
            if m["name"] not in scores["results"][t["id"]]
        ]
        for m in scores["models"]
    }
    normalized_exclusions = [r["task"] for r in rows if not r["normalization_eligible"]]
    b07 = {
        case + "_" + stat: summary(
            [r for r in rows if case == "available_case" or not r["missing_models"]],
            group_statistic=stat,
        )
        for case in ["available_case", "complete_case"]
        for stat in ["mean", "median"]
    }
    influence = {}
    for label, omissions, key in [
        ("model", modeled, None),
        ("dataset_family", sorted({r["dataset_family"] for r in rows}), "dataset_family"),
        ("task_category", sorted({r["task_category"] for r in rows}), "task_category"),
    ]:
        contrasts_by_omission = {}
        for value in omissions:
            result = (
                summary(rows, drop_model=value)
                if key is None
                else summary([r for r in rows if r[key] != value])
            )
            result["change_from_primary_mean"] = result["mean"] - primary["mean"]
            result["change_from_primary_median"] = result["median"] - primary["median"]
            contrasts_by_omission[value] = result
        influence[label] = contrasts_by_omission
    strata = {
        key: {
            value: summary([r for r in rows if r[key] == value])
            for value in sorted({r[key] for r in rows})
        }
        for key in ["test_split_stratum", "objective"]
    }
    above = [
        r
        for r in rows
        if r["normalization_eligible"]
        and (r["raw_group_mean"]["foundation"] - r["dummy_score"])
        * (1 if r["higher_is_better"] else -1)
        > 0
    ]
    heldout = [r for r in above if r["heldout_person_explicit"] is True]
    funnel = dict(
        status="partial; later protocol gates not established",
        released_tasks=len(rows),
        valid_dummy_tasks=len(rows) - len(normalized_exclusions),
        dummy_unknown_tasks=normalized_exclusions,
        foundation_group_mean_above_dummy=dict(
            n_tasks=len(above), tasks=[r["task"] for r in above]
        ),
        then_explicit_heldout_person=dict(
            n_tasks=len(heldout),
            tasks=[r["task"] for r in heldout],
            unknown_tasks=[
                r["task"] for r in above if r["heldout_person_explicit"] is None
            ],
        ),
        subsequent_low_calibration_no_averaging_broad_output=dict(
            n_evidenced_pass=0,
            n_unknown=len(heldout),
            tasks=[r["task"] for r in heldout],
            note="Unknowns do not pass; zero evidenced pass is not evidence that zero tasks truly satisfy these conditions.",
        ),
    )
    overlap_summaries = {
        label: summary(rows, overlap_filter=rule)
        for label, rule in protocol["overlap_sensitivities"].items()
    }
    for result in overlap_summaries.values():
        result["change_from_primary_mean"] = result["mean"] - primary["mean"]
    excluded_cells = [
        c
        for c in cell_rows
        if c["overlap_status"] == "documented" and c["category"] == "foundation"
    ]
    result = dict(
        status="completed",
        source_description=(
            "Descriptive analysis of the checked-in official score snapshot. The public table "
            "reports rounded aggregate means, standard deviations and ranks."
        ),
        score_snapshot=os.path.relpath(score_snapshot, output),
        coverage=dict(
            tasks=len(rows),
            modeled_entries=len(modeled),
            model_categories=groups,
            baseline_entries=protocol["baseline_models"],
            released_cells=len(cell_rows),
            missing_cells=missing,
            complete_modeled_tasks=sum(not row["missing_models"] for row in rows),
            strict_dummy_normalized_tasks=len(rows) - len(normalized_exclusions),
            normalized_exclusions=normalized_exclusions,
        ),
        B03=dict(
            per_task_file="task_contrasts.json",
            no_cross_task_raw_score_pooling=True,
        ),
        B04=dict(
            primary=primary,
            group_median_secondary=summary(rows, group_statistic="median"),
        ),
        B05=strata,
        B06=funnel,
        B07=b07,
        B08=influence,
        B09={**overlap_summaries, "excluded_cells": excluded_cells},
        metric_metadata_sources=[
            "neuralbench.plots._constants",
            "neuralbench.plots._models",
        ],
        uncertainty="Descriptive point summaries only; no confidence intervals or participant-level analysis.",
        limitations=[
            "Observational architecture/training comparison, not a causal effect of pretraining.",
            "Rounded aggregate scores cannot support seed-level or participant-level inference; published standard deviations are retained but never interpreted as confidence intervals.",
            "Current local task YAML metadata are joined by official task name; the score snapshot does not embed dataset IDs, detailed run configuration or its own suite-version stamp.",
            "The official renderer can display mock or real inputs; these outputs analyze the checked-in official public table and do not independently reconstruct its underlying runs.",
            protocol["overlap_caveat"],
            "Missing protocol evidence remains unknown; fine-grained calibration/repeat/output funnel is partial.",
        ],
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        (staging / "task_contrasts.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n"
        )
        with (staging / "model_task_cells.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(cell_rows[0]))
            writer.writeheader()
            writer.writerows(cell_rows)
        (staging / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        for filename in ("task_contrasts.json", "model_task_cells.csv", "summary.json"):
            (staging / filename).replace(output / filename)
    return result
