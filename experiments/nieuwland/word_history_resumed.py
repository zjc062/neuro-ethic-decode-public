"""Complete a frozen GPU prefix of word-history trajectories on CPU."""

import hashlib
from pathlib import Path

import numpy as np

from ..artifact_paths import renamed_path
from ..language.fusion_metrics import equal_person
from ..language.fusion_scoring import FrozenScorer
from .word_history import (
    ContextScores,
    WordHistorySplit,
    _arrays,
    _history_counts,
    _read,
    _Readout,
    _save,
)
from .word_history_policy import ARMS


def _gpu_prefix(group_index, directory, data, count):
    path = renamed_path(group_index, "GPU_prefix_groups.json", "GPU_prefix_manifest.json")
    entries = _read(path)["entries"]
    if not 0 < count < len(data.groups) or len(entries) != count:
        raise ValueError(
            "The GPU group list must include every group completed in the original run"
        )
    for i, entry in enumerate(entries):
        group, events = data.groups[i]
        if (
            entry["index"] != i
            or tuple(entry["group"]) != group
            or entry["events"] != len(events)
            or entry["backend"] != "original_GPU"
        ):
            raise ValueError(
                f"GPU prefix group {i} does not match the TEST event schedule"
            )
        # Archived entries may refer to old storage mounts. Only the exported
        # filename identifies the member within the configured data directory.
        path = Path(directory) / Path(entry["predictions"]["path"]).name
        identity = entry["predictions"]
        if path.stat().st_size != identity["bytes"]:
            raise ValueError(f"Archived GPU scores changed size for group {i}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != identity["sha256"]:
                raise ValueError(f"Archived GPU scores changed for group {i}")
        values = _arrays(path, ("event_ids", *ARMS))
        if values.pop("event_ids").tolist() != [e["event_id"] for e in events]:
            raise ValueError(f"Unexpected row order in exported GPU group {i}")
        if any(
            v.shape != (len(events), len(data.candidates)) or not np.isfinite(v).all()
            for v in values.values()
        ):
            raise ValueError(f"Unexpected candidate scores in exported GPU group {i}")
        yield values


def evaluate_continuation(config):
    """Retain the original GPU prefix and score the remaining groups on CPU.

    Parameters
    ----------
    config : str or Path
        JSON pointing to the shared history configuration, list of completed GPU groups,
        previously computed GPU group score directory and output directory.
        The prefix and suffix are consecutive groups in the TEST schedule.
        The reference case contains 1,395 GPU groups and 2,099 CPU groups.

    Returns
    -------
    dict
        Nine-arm TEST summary and group counts for both backends. The separate
        anchor comparison records CPU-vs-GPU score effects on the same rows.
    """
    c = _read(config)
    parent = _read(c["history_config"])
    data = WordHistorySplit(parent, "test")
    model = FrozenScorer(parent["snapshot"], device="cpu")
    score = ContextScores(model, data.candidates)
    oracle = data.oracle
    cpu_oracle = dict(
        row_to_context=oracle["row_to_context"],
        scores=np.stack([score(str(t)) for t in oracle["contexts"]]),
        prior=score(""),
    )
    for key in ("scores", "prior"):
        if not np.allclose(cpu_oracle[key], oracle[key], atol=2e-4, rtol=2e-5):
            raise ValueError(f"CPU {key} outside the published GPU anchor tolerance")

    count = c["gpu_completed_groups"]
    group_index = (
        c["gpu_prefix_groups"] if "gpu_prefix_groups" in c else c["gpu_prefix_manifest"]
    )
    prefix = iter(_gpu_prefix(group_index, c["gpu_group_directory"], data, count))
    readout = _Readout(data)
    original_anchors = _Readout(data)
    anchor_choices = {}
    cpu_rows = nonempty = ongoing = 0
    for i, (_, events) in enumerate(data.groups):
        indices = [e["index"] for e in events]
        original = data.anchors(indices, oracle)
        if i < count:
            recurrent = next(prefix)
            anchors = original
        else:
            recurrent = data.recurrent(events, score)
            anchors = data.anchors(indices, cpu_oracle)
            cpu_rows += len(indices)
        for arm in ("oracle_C", "oracle_CN", "P", "nohistory_CN"):
            changed = (anchors[arm].argmax(axis=1) != original[arm].argmax(axis=1)).sum()
            anchor_choices[arm] = anchor_choices.get(arm, 0) + int(changed)
        original_anchors.add(indices, {a: original[a] for a in anchor_choices})
        readout.add(indices, {**recurrent, **anchors})
        n, o = _history_counts(events)
        nonempty += n
        ongoing += o

    results = readout.summary((nonempty, ongoing))
    results["backend_group_counts"] = {
        "original_GPU": count,
        "CPU_v2": len(data.groups) - count,
    }
    comparison = {}
    for arm, stats in original_anchors.values.items():
        comparison[arm] = {
            "original_GPU_allrows": {
                k: equal_person(v, data.subject) for k, v in stats.items()
            },
            "matched_backend_minus_original_GPU": {
                k: equal_person(readout.values[arm][k] - v, data.subject)
                for k, v in stats.items()
            },
            "changed_argmax_CPU_rows": anchor_choices[arm],
        }
    output = Path(c["output"])
    _save(
        output / "anchor_backend_comparison.json",
        {
            "CPU_rows": cpu_rows,
            "context_max_abs_error": float(
                np.abs(cpu_oracle["scores"] - oracle["scores"]).max()
            ),
            "prior_max_abs_error": float(
                np.abs(cpu_oracle["prior"] - oracle["prior"]).max()
            ),
            "context_argmax_changed_indices": np.flatnonzero(
                cpu_oracle["scores"].argmax(axis=1) != oracle["scores"].argmax(axis=1)
            ).tolist(),
            "prior_argmax_changed": bool(
                cpu_oracle["prior"].argmax() != oracle["prior"].argmax()
            ),
            "anchors": comparison,
        },
    )
    _save(output / "summary.json", results)
    return results
