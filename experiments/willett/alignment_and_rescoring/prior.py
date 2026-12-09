"""Compare the training-utterance frequency prior with CTC on the same support."""

import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import load_settings


def candidates_from_train(data_dir, sessions, *, config=None):
    """Count released training utterance and phoneme-sequence pairs.

    Parameters
    ----------
    data_dir : str or Path
        Dryad release root containing the derived TFRecords.
    sessions : sequence of str
        Training sessions named by the RNN checkpoint.
    config : path-like or dict, optional
        Willett workflow settings for the TFRecord layout and phoneme inventory.

    Returns
    -------
    dict
        Candidate texts, zero-based phoneme IDs and log empirical frequencies,
        together with trial and support counts.
    """
    import tensorflow as tf

    settings = load_settings(config)
    release = settings["release_data"]
    max_sequence_length = settings["ctc_prior"]["max_sequence_length"]
    phone_count = settings["evaluation"]["emission_classes"] - 1
    counts = Counter()
    features = {
        "seqClassIDs": tf.io.FixedLenFeature((max_sequence_length,), tf.int64),
        "nSeqElements": tf.io.FixedLenFeature((), tf.int64),
        "transcription": tf.io.FixedLenFeature((max_sequence_length,), tf.int64),
    }
    n_train = 0
    for session in sessions:
        files = sorted(
            str(p)
            for p in (
                Path(data_dir) / release["tfrecord_directory"] / session / "train"
            ).glob("*.tfrecord")
        )
        if not files:
            raise RuntimeError("Missing native TRAIN support: " + session)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        for record in tf.data.TFRecordDataset(files).with_options(options):
            sample = tf.io.parse_single_example(record, features)
            letters = sample["transcription"].numpy()
            nonzero = np.flatnonzero(letters == 0)
            end = int(nonzero[0]) if len(nonzero) else len(letters)
            text = "".join(chr(int(c)) for c in letters[:end]).strip()
            phone_ids = sample["seqClassIDs"].numpy()
            phones = tuple(int(p) - 1 for p in phone_ids if p)
            if (
                not text
                or len(phones) != int(sample["nSeqElements"])
                or not all(0 <= p < phone_count for p in phones)
            ):
                raise RuntimeError("Native TRAIN text/phone boundary mismatch")
            counts[(text, phones)] += 1
            n_train += 1
    candidates = [
        {
            "text": text,
            "phones": list(phones),
            "train_frequency": frequency,
            "log_prior": math.log(frequency / n_train),
        }
        for (text, phones), frequency in sorted(counts.items())
    ]
    result = {
        "status": "frozen_from_train_only",
        "n_training_trials": n_train,
        "n_candidates": len(candidates),
        "sessions": list(sessions),
        "candidates": candidates,
        "current_test_target_forced_into_support": False,
        "context": "training frequency only; no current cue or assumed dialogue history",
    }
    return result


def score_ctc(logits, candidates, chunk_size=None):
    """Combine CTC sequence likelihood with each training utterance prior.

    Parameters
    ----------
    logits : ndarray
        Native emissions for one trial, shaped (valid time frames, 41 classes), with
        blank at column 40.
    candidates : sequence of dict
        Training utterances with phoneme IDs and log empirical frequencies.
    chunk_size : int
        Maximum number of candidates evaluated in a CTC loss batch.

    Returns
    -------
    ndarray
        Unnormalized log scores on the original candidate order, with minus infinity
        for unreachable alignments.
    """
    import torch

    if chunk_size is None:
        chunk_size = load_settings()["ctc_prior"]["candidate_batch_size"]
    if chunk_size <= 0:
        raise ValueError("The CTC candidate batch size must be positive")
    log_probs = torch.as_tensor(logits, dtype=torch.float32).log_softmax(-1)
    loss_function = torch.nn.CTCLoss(
        blank=log_probs.shape[-1] - 1, reduction="none", zero_infinity=False
    )
    scores = []
    with torch.no_grad():
        for offset in range(0, len(candidates), chunk_size):
            chunk = candidates[offset : offset + chunk_size]
            targets = torch.tensor(
                [p for c in chunk for p in c["phones"]], dtype=torch.long
            )
            target_lengths = torch.tensor(
                [len(c["phones"]) for c in chunk], dtype=torch.long
            )
            input_lengths = torch.full((len(chunk),), len(log_probs), dtype=torch.long)
            losses = loss_function(
                log_probs[:, None, :].expand(-1, len(chunk), -1).contiguous(),
                targets,
                input_lengths,
                target_lengths,
            )
            values = -losses.numpy().astype(np.float64) + np.asarray(
                [c["log_prior"] for c in chunk]
            )
            if np.isnan(values).any() or np.isposinf(values).any():
                raise RuntimeError("Invalid fixed CTC candidate scores")
            scores.extend(values.tolist())
    return np.asarray(scores)


def prior_metrics(items):
    """Evaluate frequency-only and CTC-selected hypotheses on the same references.

    Parameters
    ----------
    items : list of dict
        Per-trial reference, hypothesis texts, support flags and edit counts.

    Returns
    -------
    dict
        Word-weighted error rates, exact sentence accuracy, support coverage and
        fallback count.
    """
    words = sum(r["n_reference_words"] for r in items)
    pre = sum(r["prior_word_errors"] for r in items) / words
    post = sum(r["neural_word_errors"] for r in items) / words
    return {
        "n_trials": len(items),
        "reference_words": words,
        "prior_wer": pre,
        "neural_plus_prior_wer": post,
        "delta_wer_neural_minus_prior": post - pre,
        "target_text_training_support_fraction": sum(
            r["target_text_in_training_support"] for r in items
        )
        / len(items),
        "prior_sentence_accuracy": sum(r["prior_only"] == r["reference"] for r in items)
        / len(items),
        "neural_sentence_accuracy": sum(
            r["neural_plus_prior"] == r["reference"] for r in items
        )
        / len(items),
        "no_path_fallbacks": sum(r["no_finite_ctc_path_prior_fallback"] for r in items),
    }
