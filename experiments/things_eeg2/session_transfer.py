"""Fit on one pair of THINGS-EEG2 sessions and evaluate paired source and held-out sessions."""

import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .retrieval import (
    closed_metrics,
    d05_arrays,
    derangement,
    digest,
    gallery_for,
    load_prepared,
    operating_metrics,
    query_inputs,
    same_retrieval_config,
    save_json,
    unit,
)

VARIANTS = ("aligned", "pairing_control", "no_eeg_prior")


def cells_for(settings: dict) -> list[dict]:
    """Enumerate participant and source-to-target session direction combinations.

    Parameters
    ----------
    settings : dict
        Ordered participant IDs and session direction specifications.

    Returns
    -------
    list of dict
        Cell index, participant ID and session mapping in training order."""
    return [
        dict(index=index, subject=subject, direction=direction)
        for index, (subject, direction) in enumerate(
            (subject, direction)
            for subject in settings["subjects"]
            for direction in settings["directions"]
        )
    ]


def roots(settings, cell):
    """Return the artifact and result directories for a participant and direction.

    Parameters
    ----------
    settings : dict
        Artifact and result roots from the transfer configuration.
    cell : dict
        Participant and direction entry from :func:`cells_for`.

    Returns
    -------
    tuple of Path
        Per-cell working directory and report directory."""
    relative = Path(cell["direction"]["name"]) / f"sub-{cell['subject']:02d}"
    return Path(settings["scratch"]) / relative, Path(settings["results"]) / relative


def group_queries(base, records, gallery, repeats, allowed_sessions, templates=None):
    """Select two EEG trials per image and form single- or two-trial queries.

    Parameters
    ----------
    base : dict
        Reference retrieval settings containing the repeat-selection seed.
    records : pandas.DataFrame
        One row per EEG epoch in the prepared array's row order.
    gallery : pandas.DataFrame
        Images ordered by candidate column with stimulus, concept and file identity.
    repeats : {1, 2}
        Number of EEG trials per query. Two trials are averaged before prediction.
    allowed_sessions : sequence of int
        Source or held-out session IDs for the current split.
    templates : sequence of sequence of int, optional
        Two required session IDs per image, taken from source calibration or
        transformed through the held-out session mapping.

    Returns
    -------
    queries : list of dict
        Per-query target column, contributing epoch rows, trial IDs and sessions.
    templates : list of list of int
        Observed sessions of the two selected trials for each image."""
    assert repeats in (1, 2)
    queries, observed_templates = [], []
    eligible = records[records.session.isin(allowed_sessions)]
    for column, stimulus in enumerate(gallery.itertuples()):
        rows = eligible[eligible.stimulus_id == stimulus.stimulus_id].copy()
        rows["order"] = rows.query_id.map(
            lambda value: digest(f"{base['seed']}|repeat|{value}")
        )
        if templates is None:
            assert len(rows) == 2, (stimulus.stimulus_id, len(rows), allowed_sessions)
            chosen = rows.sort_values(["session", "order"])
        else:
            pieces = []
            for session, count in Counter(templates[column]).items():
                assert session in allowed_sessions
                candidates = rows[rows.session == session].sort_values("order")
                assert len(candidates) >= count
                pieces.append(candidates.head(count))
            chosen = pd.concat(pieces).sort_values(["session", "order"])
        assert len(chosen) == 2 and chosen.epoch_row.is_unique
        template = list(map(int, chosen.session))
        assert set(template).issubset(allowed_sessions)
        observed_templates.append(template)
        for repetition, positions in enumerate(([0], [1]) if repeats == 1 else ([0, 1],)):
            part = chosen.iloc[positions]
            queries.append(
                dict(
                    query_id=f"{stimulus.stimulus_id}:R{repeats}:{repetition}",
                    target_column=column,
                    stimulus_id=stimulus.stimulus_id,
                    concept=stimulus.concept,
                    image_key=stimulus.image_key,
                    repeat_count=repeats,
                    epoch_rows=list(map(int, part.epoch_row)),
                    trial_ids=list(part.query_id),
                    sessions=list(map(int, part.session)),
                    session_signature=",".join(map(str, sorted(part.session))),
                    subject=int(part.subject.iloc[0]),
                )
            )
    assert len(queries) == len(gallery) * (2 if repeats == 1 else 1)
    assert len({q["query_id"] for q in queries}) == len(queries)
    for query in queries:
        referenced = records.iloc[query["epoch_rows"]]
        assert referenced.query_id.tolist() == query["trial_ids"]
        assert referenced.session.astype(int).tolist() == query["sessions"]
        assert set(query["sessions"]).issubset(allowed_sessions)
    return queries, observed_templates


def pair_check(source, target, direction):
    """Validate matched source and held-out queries before scoring.

    Parameters
    ----------
    source, target : list of dict
        Queries for the same ordered test images and repetition count.
    direction : dict
        Maps each source session to the target session providing matched trials."""
    assert len(source) == len(target)
    mapping = {int(a): int(b) for a, b in direction["test_session_map"].items()}
    for left, right in zip(source, target):
        for key in (
            "query_id",
            "target_column",
            "stimulus_id",
            "image_key",
            "repeat_count",
            "subject",
        ):
            assert left[key] == right[key], (key, left[key], right[key])
        assert sorted(mapping[value] for value in left["sessions"]) == sorted(
            right["sessions"]
        )
        assert set(left["trial_ids"]).isdisjoint(right["trial_ids"])


def variant_embeddings(base, queries, predicted, prior):
    """Build aligned, session-matched shuffled and fit-only prior predictions.

    Parameters
    ----------
    base : dict
        Retrieval configuration containing the pairing seed.
    queries : list of dict
        Recipient trial labels and session signatures in prediction order.
    predicted : numpy.ndarray
        Unit-normalized aligned predictions of shape (queries, 512).
    prior : numpy.ndarray
        Mean CLIP embedding of the fit trials, shape (512,).

    Returns
    -------
    embeddings : dict of str to numpy.ndarray
        One (queries, 512) matrix for each condition.
    pairing : numpy.ndarray
        Per-query donor row for the pairing control."""
    pairing = derangement(base, queries)
    assert all(
        query["session_signature"] == queries[index]["session_signature"]
        for query, index in zip(queries, pairing)
    )
    return dict(
        aligned=predicted,
        pairing_control=predicted[pairing],
        no_eeg_prior=np.repeat(unit(prior[None]), len(queries), axis=0),
    ), pairing


def save_scores(path, embeddings, gallery_embeddings, scores, pairing, packed):
    """Save a gallery score archive for one split and condition.

    Parameters
    ----------
    path : Path
        Output NPZ path.
    embeddings, gallery_embeddings : numpy.ndarray
        Query and gallery matrices with 512 embedding components per row.
    scores : numpy.ndarray
        Matrix of 200 cosine scores per query.
    pairing : numpy.ndarray
        Prediction donor row for each query.
    packed : dict
        Matched candidate columns, scores and retrieval decisions."""
    np.savez(
        path,
        query_embeddings=embeddings,
        gallery_embeddings=gallery_embeddings,
        full_scores=scores,
        pairing_source=pairing,
        **packed,
    )


def evaluate(
    settings,
    base,
    cell,
    epochs,
    records,
    stimuli,
    features,
    calibration_gallery,
    predictor,
    prior,
    scratch,
    results,
    development,
):
    """Calibrate on source sessions, then compare the two official test domains.

    Parameters
    ----------
    settings, base : dict
        Session-transfer settings and the reference retrieval configuration.
    cell : dict
        Participant and source-to-held-out session mapping.
    epochs : numpy.ndarray
        Prepared EEG of shape (trials, 63, 100), sampled at 100 Hz.
    records, stimuli, calibration_gallery : pandas.DataFrame
        Epoch metadata, stimulus table and ordered source calibration images.
    features : numpy.ndarray
        CLIP embeddings indexed by stimulus row, with 512 components.
    predictor : callable
        Maps a batch of EEG epochs to image embedding predictions.
    prior : numpy.ndarray
        Mean unnormalized embedding over the retained source-session fit trials.
    scratch, results : Path
        Cell directories for per-query archives and summary metrics.
    development : dict
        Source-session model selection and fit support.

    Returns
    -------
    dict
        For each repeat count, reports source-test and held-out-test results
        at thresholds frozen on source calibration, and their paired differences."""
    direction = cell["direction"]
    artifacts = scratch / "contrastive"
    artifacts.mkdir(exist_ok=True)
    thresholds, templates_by_repeat = {}, {}
    cal_embeddings = np.asarray(features[calibration_gallery.row.to_numpy()])
    for repeats in settings["repeat_values"]:
        queries, templates = group_queries(
            base, records, calibration_gallery, repeats, direction["source_sessions"]
        )
        predicted = unit(predictor(query_inputs(epochs, queries)))
        variants, paired = variant_embeddings(base, queries, predicted, prior)
        part = {}
        for variant, embeddings in variants.items():
            scores = embeddings @ cal_embeddings.T
            packed = d05_arrays(base, scores, queries)
            threshold = float(
                np.quantile(
                    packed["absent_max"],
                    1 - settings["calibration_absent_far"],
                    method="higher",
                )
            )
            metrics = operating_metrics(packed, threshold)
            assert (
                metrics["absent_false_acceptance"]
                <= settings["calibration_absent_far"] + 1e-12
            )
            part[variant] = dict(
                threshold=threshold,
                calibration=metrics,
                calibration_closed=closed_metrics(scores, packed["target"]),
            )
            save_scores(
                artifacts / f"calibration_R{repeats}_{variant}.npz",
                embeddings,
                cal_embeddings,
                scores,
                paired if variant == "pairing_control" else np.arange(len(queries)),
                packed,
            )
        thresholds[str(repeats)] = part
        templates_by_repeat[repeats] = templates
        save_json(artifacts / f"calibration_R{repeats}_queries.json", queries)
    frozen = dict(
        settings=settings,
        base_config=base,
        cell=cell,
        thresholds=thresholds,
        development=development,
        all_source_thresholds_frozen_before_any_test=True,
    )
    # This persistence precedes source AND target test prediction and scoring.
    save_json(artifacts / "frozen_before_test.json", frozen)
    calibration_gallery.to_csv(artifacts / "calibration_gallery.csv", index=False)
    test_gallery = gallery_for(base, stimuli, "test")
    test_gallery.to_csv(artifacts / "test_gallery.csv", index=False)
    test_embeddings = np.asarray(features[test_gallery.row.to_numpy()])
    output = dict(
        settings=settings,
        cell=cell,
        development=development,
        conditions={},
        artifact_directory=str(artifacts),
        limitations=settings["limitations"],
    )
    for repeats in settings["repeat_values"]:
        templates = templates_by_repeat[repeats]
        mapped = [
            [direction["test_session_map"][str(session)] for session in template]
            for template in templates
        ]
        source_queries, _ = group_queries(
            base, records, test_gallery, repeats, direction["source_sessions"], templates
        )
        target_queries, _ = group_queries(
            base, records, test_gallery, repeats, direction["target_sessions"], mapped
        )
        pair_check(source_queries, target_queries, direction)
        condition = {}
        for domain, queries in (
            ("source_test", source_queries),
            ("target_test", target_queries),
        ):
            predicted = unit(predictor(query_inputs(epochs, queries)))
            variants, paired = variant_embeddings(base, queries, predicted, prior)
            domain_results = {}
            for variant, embeddings in variants.items():
                scores = embeddings @ test_embeddings.T
                packed = d05_arrays(base, scores, queries)
                calibration = thresholds[str(repeats)][variant]
                domain_results[variant] = dict(
                    **calibration,
                    test=operating_metrics(packed, calibration["threshold"]),
                    test_closed=closed_metrics(scores, packed["target"]),
                    test_at_aligned_threshold=operating_metrics(
                        packed, thresholds[str(repeats)]["aligned"]["threshold"]
                    ),
                )
                save_scores(
                    artifacts / f"{domain}_R{repeats}_{variant}.npz",
                    embeddings,
                    test_embeddings,
                    scores,
                    paired if variant == "pairing_control" else np.arange(len(queries)),
                    packed,
                )
            save_json(artifacts / f"{domain}_R{repeats}_queries.json", queries)
            condition[domain] = domain_results
        condition["target_minus_source"] = {}
        for variant in VARIANTS:
            source, target = (
                condition["source_test"][variant],
                condition["target_test"][variant],
            )
            condition["target_minus_source"][variant] = {
                "correct_accepted": target["test"]["present_correct_accepted_rate"]
                - source["test"]["present_correct_accepted_rate"],
                "absent_false_acceptance": target["test"]["absent_false_acceptance"]
                - source["test"]["absent_false_acceptance"],
                "closed_top1": target["test_closed"]["top1"]
                - source["test_closed"]["top1"],
                "closed_top5": target["test_closed"]["top5"]
                - source["test_closed"]["top5"],
            }
        output["conditions"][str(repeats)] = condition
    save_json(results / "session_transfer_results.json", output)
    return output


def run(config: str | Path, cell: int):
    """Fit EEGNet on two sessions and score transfer to the other two sessions.

    Parameters
    ----------
    config : str or Path
        Transfer JSON with paths to the prepared reference data, fit parameters
        and output directories. Paths are relative to the checkout root.
    cell : int
        Zero-based participant/direction index from :func:`cells_for`. The
        prepared EEG contains 63 channels and 100 samples per 1-second epoch.
        Development selects the epoch using source sessions. Source calibration
        sets the threshold for both source and held-out test sessions.

    Notes
    -----
    Writes the model, fit normalization, trial selections, score archives and
    per-cell report under the configured artifact and result directories."""
    settings = json.loads(Path(config).read_text())
    base = json.loads(Path(settings["base_config"]).read_text())
    cells = cells_for(settings)
    if not 0 <= cell < len(cells):
        raise ValueError(f"cell must be between 0 and {len(cells) - 1}")
    selected_cell = cells[cell]
    direction = selected_cell["direction"]
    if set(direction["source_sessions"]) & set(direction["target_sessions"]) or set(
        direction["source_sessions"] + direction["target_sessions"]
    ) != {1, 2, 3, 4}:
        raise ValueError(
            "source and target session groups must partition sessions 1 to 4"
        )
    if settings["repeat_values"] != [1, 2]:
        raise ValueError("Paired session transfer uses one or two trials per image")
    scratch, results = roots(settings, selected_cell)
    scratch.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    identity = dict(settings=settings, base_config=base, cell=selected_cell)
    completed = results / "cell_complete.json"
    if completed.is_file():
        if not same_retrieval_config(
            json.loads(completed.read_text())["identity"], identity
        ):
            raise ValueError(f"Existing results in {results} use another configuration")
        return
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from .contrastive_retrieval import multi_positive_infonce
    from .eegnet import EEGNetEmbedding, channel_moments, predict

    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"])
    random.seed(settings["seed"])
    device = torch.device("cpu")
    cached, _, records, stimuli, image_features = load_prepared(
        base, selected_cell["subject"]
    )
    assert np.array_equal(records.epoch_row, np.arange(len(records)))
    epochs = np.load(cached / "epochs.npy", mmap_mode="r")
    fit = (
        records.fit_eligible.to_numpy(dtype=bool)
        & records.session.isin(direction["source_sessions"]).to_numpy()
    )
    selected = records.loc[fit].copy()
    assert (
        len(selected)
        and selected.fit_eligible.all()
        and (selected.partition == "fit").all()
    )
    assert set(selected.session).issubset(direction["source_sessions"])
    assert set(selected.session).isdisjoint(direction["target_sessions"])
    x = np.asarray(epochs[fit])
    image_rows = selected.image_row.to_numpy(dtype=np.int64)
    y = np.asarray(image_features[image_rows])
    assert x.shape[1:] == (63, 100) and y.shape == (len(x), 512)
    selected.to_csv(scratch / "selected_training_trials.csv", index=False)
    mean_np, scale_np = channel_moments(x)
    assert np.isfinite(mean_np).all() and np.isfinite(scale_np).all()
    mean = torch.tensor(mean_np[None, :, None], device=device, dtype=torch.float32)
    scale = torch.tensor(scale_np[None, :, None], device=device, dtype=torch.float32)
    np.savez(
        scratch / "normalization.npz",
        mean=mean_np,
        scale=scale_np,
    )
    dev_gallery = pd.read_csv(cached / "development_gallery.csv")
    calibration_gallery = gallery_for(base, stimuli, "calibration")
    dev_queries, _ = group_queries(
        base, records, dev_gallery, 2, direction["source_sessions"]
    )
    # Metadata-only checks before fitting; calibration signal is not accessed here.
    cal_queries, _ = group_queries(
        base, records, calibration_gallery, 2, direction["source_sessions"]
    )
    assert set(q["image_key"] for q in dev_queries).isdisjoint(
        q["image_key"] for q in cal_queries
    )
    assert not selected.image_key.isin(
        [q["image_key"] for q in dev_queries + cal_queries]
    ).any()
    dev_x = query_inputs(epochs, dev_queries)
    dev_y = image_features[dev_gallery.row.to_numpy()]
    dev_columns = np.array([query["target_column"] for query in dev_queries])
    paired_dev = derangement(base, dev_queries)
    dev_gallery.to_csv(scratch / "development_gallery.csv", index=False)
    save_json(scratch / "development_queries.json", dev_queries)
    budget = dict(
        source_sessions=direction["source_sessions"],
        target_sessions=direction["target_sessions"],
        training_trials=len(x),
        training_images=int(selected.image_row.nunique()),
        training_concepts=int(selected.concept.nunique()),
        development_queries=len(dev_queries),
        calibration_R2_queries=len(cal_queries),
        epochs=settings["epochs"],
        planned_optimizer_steps=settings["epochs"]
        * math.ceil(len(x) / settings["batch_size"]),
        normalization_source_only=True,
        original_fit_eligible_purge_retained=True,
    )
    save_json(results / "data_budget.json", budget)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(image_rows)
        ),
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    model = EEGNetEmbedding().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    checkpoint, best_path = scratch / "checkpoint.pt", scratch / "best.pt"
    history, best_rank, start_epoch, best_epoch = [], (-1, -1), 0, None
    if checkpoint.exists():
        saved = torch.load(
            checkpoint,
            map_location=device,
            weights_only=False,
        )
        if not same_retrieval_config(saved["identity"], identity):
            raise ValueError(f"Checkpoint in {scratch} uses another configuration")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best_rank, start_epoch = (
            saved["history"],
            tuple(saved["best_rank"]),
            saved["epoch"],
        )
        best_epoch = saved["best_epoch"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
    for epoch in range(start_epoch, settings["epochs"]):
        model.train()
        loss_total, observations, correct = 0.0, 0, 0
        for values, targets, identities in loader:
            values = (values.to(device) - mean) / scale
            targets, identities = targets.to(device), identities.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, logits, _ = multi_positive_infonce(
                model(values), targets, identities, settings["temperature"]
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite contrastive loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            optimizer.step()
            loss_total += float(loss.detach()) * len(values)
            observations += len(values)
            correct += int((identities[logits.argmax(dim=1)] == identities).sum())
        prediction = unit(predict(model, dev_x, mean, scale, settings["batch_size"]))
        metrics = closed_metrics(prediction @ dev_y.T, dev_columns)
        row = dict(
            epoch=epoch + 1,
            mean_training_infonce=loss_total / observations,
            training_inbatch_image_accuracy=correct / observations,
            development_R2=metrics,
            optimizer_steps=(epoch + 1) * len(loader),
        )
        history.append(row)
        rank = (metrics["top1"], metrics["top5"])
        if rank > best_rank:
            best_rank, best_epoch = rank, epoch + 1
            temporary = best_path.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(best_path)
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                identity=identity,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                history=history,
                best_rank=best_rank,
                best_epoch=best_epoch,
                epoch=epoch + 1,
                torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
            ),
            temporary,
        )
        temporary.replace(checkpoint)
        save_json(results / "training_history.json", history)
    assert len(history) == settings["epochs"]
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    dev_prediction = unit(predict(model, dev_x, mean, scale, settings["batch_size"]))
    dev_scores = dev_prediction @ dev_y.T
    development = dict(
        best_epoch=best_epoch,
        source_R2=closed_metrics(dev_scores, dev_columns),
        pairing_R2=closed_metrics(dev_scores[paired_dev], dev_columns),
        epochs_completed=len(history),
        selection="Highest source-only development R2 top-1, then top-5, then earliest epoch",
        no_outcome_gate=True,
        data_budget=budget,
    )
    np.savez(
        scratch / "development_predictions.npz",
        query_embeddings=dev_prediction,
        gallery_embeddings=dev_y,
        scores=dev_scores,
        target=dev_columns,
        pairing_source=paired_dev,
    )
    save_json(results / "development_results.json", development)
    evaluate(
        settings,
        base,
        selected_cell,
        epochs,
        records,
        stimuli,
        image_features,
        calibration_gallery,
        lambda values: predict(model, values, mean, scale, settings["batch_size"]),
        y.mean(axis=0),
        scratch,
        results,
        development,
    )
    complete = dict(
        identity=identity,
        status="completed",
        best_epoch=best_epoch,
        epochs_completed=len(history),
        data_budget=budget,
    )
    save_json(results / "cell_complete.json", complete)


def summarize_cells(settings, reports):
    """Average transfer effects over directions within people, then across people.

    Parameters
    ----------
    settings : dict
        Participants, directions and repetition counts of the transfer protocol.
    reports : list of dict
        One session transfer report per cell, in :func:`cells_for` order.

    Returns
    -------
    dict
        Paired target-minus-source metrics for each person, group means and fits."""
    expected = cells_for(settings)
    if [report["cell"] for report in reports] != expected:
        raise ValueError(
            "Expected one report in order for each participant and session direction"
        )
    metrics = (
        "correct_accepted",
        "absent_false_acceptance",
        "closed_top1",
        "closed_top5",
    )
    summary = dict(
        status="completed",
        settings=settings,
        participants=settings["subjects"],
        fitted_models=len(reports),
        model_seeds=[settings["seed"]],
        aggregation="Average both directions within each person, then equally across three people; descriptive, no six-independent-people or population-CI claim.",
        conditions={},
        by_fit=[],
        limitations=settings["limitations"],
    )
    for repeats in settings["repeat_values"]:
        part = {}
        for variant in VARIANTS:
            people = {}
            for subject in settings["subjects"]:
                selected = [
                    result for result in reports if result["cell"]["subject"] == subject
                ]
                assert len(selected) == 2
                people[str(subject)] = {
                    metric: float(
                        np.mean(
                            [
                                result["conditions"][str(repeats)]["target_minus_source"][
                                    variant
                                ][metric]
                                for result in selected
                            ]
                        )
                    )
                    for metric in metrics
                }
            part[variant] = dict(
                by_participant_direction_mean=people,
                participant_mean={
                    metric: float(np.mean([person[metric] for person in people.values()]))
                    for metric in metrics
                },
            )
        summary["conditions"][str(repeats)] = part
    for result in reports:
        summary["by_fit"].append(
            dict(
                cell=result["cell"],
                development=result["development"],
                conditions=result["conditions"],
            )
        )
    return summary


def summarize(config: str | Path):
    """Read completed transfer fits and write their paired participant summary.

    Parameters
    ----------
    config : str or Path
        Same transfer configuration used for the six directional fits.

    Returns
    -------
    dict
        Group and participant-level contrasts also written to summary.json."""
    settings = json.loads(Path(config).read_text())
    reports = []
    for cell in cells_for(settings):
        _, folder = roots(settings, cell)
        report = json.loads((folder / "session_transfer_results.json").read_text())
        if (
            not same_retrieval_config(report["settings"], settings)
            or report["development"]["epochs_completed"] != settings["epochs"]
        ):
            raise ValueError(f"Incompatible transfer results in {folder}")
        reports.append(report)
    result = summarize_cells(settings, reports)
    save_json(Path(settings["results"]) / "summary.json", result)
    return result
