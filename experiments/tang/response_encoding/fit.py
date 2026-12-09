"""Fit paired ridge models over nested story-duration budgets."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from ...artifact_paths import renamed_keyword
from .ridge import (
    RidgeDesign,
    delayed_story,
    nested_story_budgets,
    response_scores,
    restore_response_columns,
    select_and_fit,
)

ARMS = ("acoustic_timing", "acoustic_timing_contextual")
BUDGETS = (0.1, 0.25, 0.5, 1.0)
PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
MISSINGNESS_POLICY = "official_zero_for_all_nan_story_columns"


def response_block(row, subject, first, last):
    """Read a contiguous block of held-out or training response voxels.

    Parameters
    ----------
    row : EncodingStory
        Per-story response files and expected shape.
    subject : str
        Participant identifier.
    first, last : int
        Start and exclusive stop in the original voxel ordering.

    Returns
    -------
    numpy.ndarray
        Response matrix with rows after the four-TR lag and one column per selected voxel.
    """
    import h5py
    import numpy as np

    with h5py.File(row.responses[subject], "r") as stream:
        values = stream["data"]
        if values.shape != (row.response_rows, row.response_columns[subject]):
            raise ValueError(
                f"Response shape disagrees with metadata for {subject}/{row.story}"
            )
        block = np.asarray(values[4:, first:last], dtype=np.float64)
    return restore_response_columns(block)


def delayed_predictors(features, stories, arm):
    import numpy as np

    columns = (
        ("acoustic", "timing", "contextual") if arm == ARMS[1] else ("acoustic", "timing")
    )
    return {
        story: delayed_story(
            np.concatenate([features[story][name] for name in columns], axis=1)
        )
        for story in stories
    }


def paired_metrics(rows, subjects, plans, test_stories):
    """Pool voxel sums within story before giving participants equal weight."""
    import numpy as np

    pairs, summaries = [], []
    for plan in plans:
        fraction = plan["fraction"]
        participants = []
        for subject in subjects:
            deltas = []
            for story in test_stories:
                values = [rows[subject, fraction, story, arm] for arm in ARMS]
                if values[0][1] != values[1][1] or not values[0][1]:
                    raise ValueError(
                        f"Missing or unequal paired target support for {subject}/{story}"
                    )
                means = {arm: total / count for arm, (total, count) in zip(ARMS, values)}
                delta = means[ARMS[1]] - means[ARMS[0]]
                pairs.append(
                    dict(
                        subject=subject,
                        fraction=fraction,
                        story=story,
                        means=means,
                        valid_voxels=values[0][1],
                        joint_minus_baseline=delta,
                    )
                )
                deltas.append(delta)
            participants.append(
                dict(subject=subject, equal_story_mean_delta=float(np.mean(deltas)))
            )
        summaries.append(
            dict(
                fraction=fraction,
                participants=participants,
                primary=fraction == 1.0,
                equal_participant_mean_delta=float(
                    np.mean([p["equal_story_mean_delta"] for p in participants])
                ),
            )
        )
    return pairs, summaries


@renamed_keyword("manifest", "story_inputs")
def fit(data_root, output_root, story_inputs="", device="cpu", max_seconds=13800):
    """Fit all three participants, four fixed budgets and both feature sets.

    Parameters
    ----------
    data_root : path-like
        Directory with the released BOLD responses, story audio, TextGrids and GPT assets.
    output_root : path-like
        Directory for result.json and per-voxel fit blocks.
    story_inputs : path-like, optional
        Story input JSON with recording paths, timing and split assignments. An empty
        string uses the released session metadata.
    device : str, optional
        Torch device for the frozen GPT forward pass.
    max_seconds : float, optional
        Maximum elapsed seconds checked between story, feature and fit batches.

    Returns
    -------
    dict
        Paired story metrics and equal-participant budget summaries. Blocks are
        written to an invocation-specific directory before the final JSON is published.
    """
    import numpy as np

    from .features import StoryFeatureEncoder
    from .inputs import load_story_inputs

    if max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    started = time.monotonic()

    def check():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Response-encoding time limit reached")

    dataset = load_story_inputs(data_root, story_inputs_path=story_inputs or None)
    if list(dataset.subjects) != ["S1", "S2", "S3"] or list(dataset.test_stories) != [
        "wheretheressmoke"
    ]:
        raise ValueError(
            "The published comparison uses S1–S3 and held-out wheretheressmoke"
        )
    plans = nested_story_budgets(
        dataset.training_order,
        {story: row.recording_seconds for story, row in dataset.stories.items()},
        BUDGETS,
    )
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=output, prefix="fit-"))
    encoder = StoryFeatureEncoder(dataset, device=device, deadline=check)
    features = {}
    totals = {}
    block_count = 0
    for plan in plans:
        train = plan["stories"]
        test = list(dataset.test_stories)
        for story in train + test:
            check()
            if story not in features:
                features[story] = encoder.story_features(dataset.stories[story])
        for arm in ARMS:
            predictors = delayed_predictors(features, train + test, arm)
            training_predictors = {s: predictors[s] for s in train}
            design = RidgeDesign(training_predictors, max_folds=5, check=check)
            for subject in dataset.subjects:
                nvox = dataset.stories[train[0]].response_columns[subject]
                cell = f"{subject}-budget{plan['fraction']:g}-{arm}"
                for story in test:
                    totals[subject, plan["fraction"], story, arm] = [0.0, 0]
                for first in range(0, nvox, 256):
                    check()
                    last = min(first + 256, nvox)
                    targets = {
                        s: response_block(dataset.stories[s], subject, first, last)
                        for s in train
                    }
                    factor, weights, center, alphas, cv = select_and_fit(
                        training_predictors,
                        targets,
                        PENALTIES,
                        check=check,
                        design=design,
                    )
                    r2, correlation = [], []
                    for story in test:
                        observed = response_block(
                            dataset.stories[story], subject, first, last
                        )
                        predicted = factor.predict(predictors[story], weights, center)
                        scores, correlations = response_scores(observed, predicted)
                        r2.append(scores)
                        correlation.append(correlations)
                        accumulator = totals[subject, plan["fraction"], story, arm]
                        accumulator[0] += float(np.nansum(scores))
                        accumulator[1] += int(np.isfinite(scores).sum())
                    np.savez(
                        run / f"{cell}-voxels{first}-{last}.npz",
                        r2=r2,
                        correlation=correlation,
                        weights=weights,
                        selected_alphas=alphas,
                        x_mean=factor.mean,
                        x_scale=factor.scale,
                        y_mean=center,
                        internal_scores=cv,
                    )
                    block_count += 1
            del design
    pairs, summaries = paired_metrics(
        totals, dataset.subjects, plans, dataset.test_stories
    )
    result = dict(
        status="complete",
        mode="fit",
        budgets=plans,
        test_stories=list(dataset.test_stories),
        independent_people=len(dataset.subjects),
        completed_final_fits=len(ARMS) * len(plans) * len(dataset.subjects),
        paired_story_metrics=pairs,
        budget_summaries=summaries,
        blocks_complete=block_count,
        response_missingness_policy=MISSINGNESS_POLICY,
        block_directory=run.name,
        elapsed_seconds=time.monotonic() - started,
    )
    # Publish after every cell and its summaries are present.
    temporary_result = run / ".result.json"
    temporary_result.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary_result.replace(output / "result.json")
    return result
