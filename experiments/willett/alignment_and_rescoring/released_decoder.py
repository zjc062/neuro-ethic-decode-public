"""Native inference on the Willett release and fixed-support decoding controls."""

from __future__ import annotations

import argparse
import csv
import json
import math
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import check_stage_protocol, load_settings, stage_protocol
from .metrics import align, paired, summarize


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf8"
    ) as fp:
        json.dump(data, fp, indent=2, allow_nan=False)
        fp.write("\n")
    Path(fp.name).replace(path)


def _read(path):
    with path.open(encoding="utf8") as stream:
        return json.load(stream)


def select_rescored_candidate(candidates, scores, weights=None):
    """Select the first maximum on the released 5-gram candidate list.

    Parameters
    ----------
    candidates : list of dict
        Decoded hypotheses with acoustic and old language-model scores.
    scores : sequence of float
        OPT log likelihood for each candidate, in the original order.
    weights : dict, optional
        Coefficients for OPT, the original language model and acoustic scores.
        Defaults to the workflow's rescoring settings.

    Returns
    -------
    index, text : tuple
        Winning index and hypothesis under the fixed interpolation, or (None, "") for
        an empty list.
    """
    if len(scores) != len(candidates) or not all(math.isfinite(s) for s in scores):
        raise ValueError("OPT must return one finite score per candidate")
    if not candidates:
        return None, ""
    if weights is None:
        weights = load_settings()["rescoring"]["score_weights"]
    if not all(math.isfinite(weights[key]) for key in ("opt", "original_lm", "acoustic")):
        raise ValueError("Expected finite rescoring weights")
    totals = []
    for candidate, score in zip(candidates, scores):
        acoustic = candidate["acoustic_score"]
        old_lm = candidate["old_lm_score"]
        if not math.isfinite(acoustic) or not math.isfinite(old_lm):
            raise ValueError("Nonfinite N-best score")
        totals.append(
            weights["opt"] * score
            + (weights["original_lm"] * old_lm + weights["acoustic"] * acoustic)
        )
    index = max(range(len(totals)), key=totals.__getitem__)
    return index, candidates[index]["text"]


class ReleasedSpeechDecoder:
    """Run frozen-model inference and word-level comparisons for one participant.

    The RNN writes one array archive per labeled session. Both word graphs use
    those emissions, and OPT reorders the candidates saved by the 5-gram graph.
    All comparisons identify a trial by its session and within-session index.

    Parameters
    ----------
    output_dir : path-like
        Working directory for native emissions, per-trial N-best scores and reports.
    config : path-like or dict, optional
        Willett workflow settings, including the release layout and evaluation scope.
    """

    def __init__(self, output_dir, config=None):
        self.settings = load_settings(config)
        self.evaluation = self.settings["evaluation"]
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def setup(data_dir, config=None):
        """Extract the released assets and install the word-graph decoder if needed."""
        from .dependencies import ensure_wfst

        data = Path(data_dir)
        settings = load_settings(config)
        for archive_name, assets in settings["release_data"]["archives"].items():
            if all((data / asset).exists() for asset in assets):
                continue
            with tarfile.open(data / archive_name, "r|gz") as archive:
                for member in archive:
                    dst = (data / member.name).resolve()
                    if not dst.is_relative_to(data.resolve()) or not (
                        member.isdir() or member.isfile()
                    ):
                        raise ValueError(f"Unexpected archive member: {member.name}")
                    if member.isdir():
                        dst.mkdir(parents=True, exist_ok=True)
                    else:
                        import shutil

                        dst.parent.mkdir(parents=True, exist_ok=True)
                        with (
                            archive.extractfile(member) as source,
                            tempfile.NamedTemporaryFile(
                                dir=dst.parent, delete=False
                            ) as out,
                        ):
                            shutil.copyfileobj(source, out)
                        Path(out.name).replace(dst)
            missing = [asset for asset in assets if not (data / asset).exists()]
            if missing:
                raise FileNotFoundError(
                    f"Missing assets after extracting {archive_name}: {missing}"
                )
        ensure_wfst(settings)

    @classmethod
    def rnn(cls, data_dir, output_dir, config=None):
        """Restore the released RNN and save emissions for labeled sessions 4–18."""
        import tensorflow as tf
        from omegaconf import OmegaConf

        from .rnn import FrozenSpeechRecognizer

        run = cls(output_dir, config)
        data = Path(data_dir)
        release = run.settings["release_data"]
        checkpoint_settings = data / release["checkpoint_settings"]
        cfg = OmegaConf.load(checkpoint_settings)
        sessions = list(map(str, cfg.dataset.sessions))
        if (
            cfg.dataset.get("testOnTrain", False)
            or sessions != run.evaluation["checkpoint_session_ids"]
        ):
            raise ValueError(
                "Expected the configured checkpoint sessions and testOnTrain=false"
            )
        checkpoint = tf.train.latest_checkpoint(str(checkpoint_settings.parent))
        if not checkpoint:
            raise FileNotFoundError(
                f"Missing released RNN checkpoint in {checkpoint_settings.parent}"
            )
        for idx in range(len(cfg.dataset.sessions)):
            cfg.dataset.dataDir[idx] = str(data / release["tfrecord_directory"])
        indices = run.evaluation["session_indices"]
        protocol = stage_protocol(run.settings, "rnn")
        _save(run.output / "native_rnn_progress.json", {"status": "in_progress"})
        _save(
            run.output / "native_inference_scope.json",
            {
                "sessions": [sessions[i] for i in indices],
                "session_indices": indices,
                "split": "released_test_used_for_validation_during_original_training",
                "unlabeled_competition_holdout_excluded": True,
            },
        )
        results = []
        with tf.device("/CPU:0"):
            recognizer = FrozenSpeechRecognizer(cfg, checkpoint)
            for idx in indices:
                inference = recognizer.session(idx)
                length = inference["logitLengths"]
                if (
                    len(length) != run.evaluation["trials_per_session"]
                    or inference["logits"].shape[-1] != run.evaluation["emission_classes"]
                    or not np.isfinite(inference["logits"]).all()
                ):
                    raise ValueError(f"Invalid native emission batch for {sessions[idx]}")
                relative = Path("rnn_test_logits") / (sessions[idx] + ".npz")
                path = run.output / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
                    np.savez_compressed(fp, **inference)
                Path(fp.name).replace(path)
                results.append(
                    {
                        "session": sessions[idx],
                        "session_index": idx,
                        "logits": str(relative),
                        "n_trials": len(length),
                    }
                )
        _save(
            run.output / "native_rnn_progress.json",
            {
                "status": "complete",
                "protocol": protocol,
                "sessions_complete": results,
                "n_trials": sum(s["n_trials"] for s in results),
            },
        )

    def _sessions(self):
        progress = _read(self.output / "native_rnn_progress.json")
        if progress["status"] != "complete":
            raise ValueError("The saved RNN stage is incomplete")
        check_stage_protocol(progress, self.settings, "rnn")
        sessions = progress["sessions_complete"]
        expected = [
            self.evaluation["checkpoint_session_ids"][i]
            for i in self.evaluation["session_indices"]
        ]
        if (
            [s["session"] for s in sessions] != expected
            or [s["session_index"] for s in sessions]
            != self.evaluation["session_indices"]
            or any(
                s["n_trials"] != self.evaluation["trials_per_session"] for s in sessions
            )
        ):
            raise ValueError(
                "Emitted sessions or trial counts differ from the evaluation settings"
            )
        return sessions

    def _item(self, folder, session, trial):
        return self.output / folder / session / f"{trial:05d}.json"

    @classmethod
    def nbest(cls, data_dir, output_dir, config=None):
        """Decode up to 100 hypotheses once per trial on the unpruned 5-gram graph."""
        from .wfst import WordDecoder, graph_logits, transcripts

        run = cls(output_dir, config)
        data = Path(data_dir)
        options = run.settings["word_decoder"]
        recipe = options["fivegram"]
        graph = data / recipe["directory"]
        for filename in options["graph_files"].values():
            if not (graph / filename).is_file():
                raise FileNotFoundError(graph / filename)
        decoder = WordDecoder(graph, recipe["nbest"], recipe["acoustic_scale"], options)
        emitted = run._sessions()
        _save(run.output / "shared_nbest_progress.json", {"status": "in_progress"})
        report = []
        for s in emitted:
            session = s["session"]
            with np.load(run.output / s["logits"], allow_pickle=False) as inf:
                logits = graph_logits(inf["logits"])
                references = transcripts(inf["transcriptions"])
                lengths = inf["logitLengths"]
            if len(lengths) != s["n_trials"] or len(references) != len(lengths):
                raise ValueError(f"Trial count changed for {session}")
            paths = []
            for t, (length, reference) in enumerate(zip(lengths, references)):
                nbest = decoder.decode(
                    logits[t, : int(length)],
                    blank_penalty=np.log(recipe["blank_penalty_factor"]),
                    rescore=True,
                )
                candidates = []
                for text, acoustic, old_lm in nbest:
                    if not text.strip():
                        continue
                    hyp = (
                        text.strip()
                        .replace(">", "")
                        .replace("  ", " ")
                        .replace(" ,", ",")
                        .replace(" .", ".")
                        .replace(" ?", "?")
                    )
                    if not np.isfinite([acoustic, old_lm]).all():
                        raise ValueError(f"Nonfinite N-best score for {session}/test/{t}")
                    candidates.append(
                        {
                            "text": hyp,
                            "acoustic_score": float(acoustic),
                            "old_lm_score": float(old_lm),
                        }
                    )
                idx = max(
                    range(len(candidates)),
                    key=lambda i: (
                        candidates[i]["old_lm_score"]
                        + recipe["acoustic_scale"] * candidates[i]["acoustic_score"]
                    ),
                    default=None,
                )
                path = run._item("shared_5gram_nbest", session, t)
                _save(
                    path,
                    {
                        "sample_id": f"{session}/test/{t}",
                        "session": session,
                        "trial_index": t,
                        "reference": reference.strip(),
                        "n_logit_frames": int(length),
                        "candidates": candidates,
                        "reference_candidate_index": idx,
                        "reference_decoded": candidates[idx]["text"]
                        if idx is not None
                        else "",
                        "status": "complete",
                    },
                )
                paths.append(str(path.relative_to(run.output)))
            report.append(
                {
                    "session": session,
                    "session_index": s["session_index"],
                    "n_trials": len(paths),
                    "nbest_paths": paths,
                }
            )
        _save(
            run.output / "shared_nbest_progress.json",
            {
                "status": "complete",
                "protocol": stage_protocol(run.settings, "nbest"),
                "sessions_complete": report,
                "n_trials": sum(s["n_trials"] for s in report),
            },
        )

    def _nbest_sessions(self):
        progress = _read(self.output / "shared_nbest_progress.json")
        if progress["status"] != "complete":
            raise ValueError("The saved N-best stage is incomplete")
        check_stage_protocol(progress, self.settings, "nbest")
        sessions = progress["sessions_complete"]
        expected = [
            self.evaluation["checkpoint_session_ids"][i]
            for i in self.evaluation["session_indices"]
        ]
        if (
            [s["session"] for s in sessions] != expected
            or (
                "protocol" in progress
                and [s.get("session_index") for s in sessions]
                != self.evaluation["session_indices"]
            )
            or any(
                s["n_trials"] != self.evaluation["trials_per_session"]
                or len(s["nbest_paths"]) != s["n_trials"]
                for s in sessions
            )
        ):
            raise ValueError(
                "N-best sessions or trial counts differ from the evaluation settings"
            )
        return sessions

    @classmethod
    def rescore(cls, output_dir, opt_dir, config=None):
        """Re-rank the same N-best hypotheses with frozen 8-bit OPT-6.7B on CUDA."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        run = cls(output_dir, config)
        sessions = run._nbest_sessions()
        rescoring = run.settings["rescoring"]
        torch.manual_seed(rescoring["seed"])
        tokenizer = AutoTokenizer.from_pretrained(str(opt_dir), local_files_only=True)
        tokenizer.padding_side = "right"
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            str(opt_dir),
            local_files_only=True,
            load_in_8bit=True,
            device_map="auto",
        )
        if not model.is_loaded_in_8bit or not torch.cuda.is_available():
            raise RuntimeError(
                "SpeechBCI OPT rescoring requires the released CUDA int8 model"
            )
        model.eval()
        device = model.get_input_embeddings().weight.device
        _save(run.output / "opt_rescore_progress.json", {"status": "in_progress"})
        count = 0
        for s in sessions:
            for t in range(s["n_trials"]):
                item = _read(run._item("shared_5gram_nbest", s["session"], t))
                candidates = item["candidates"]
                scores = []
                if candidates:
                    encoded = tokenizer(
                        [c["text"] for c in candidates], padding=True, return_tensors="pt"
                    ).to(device)
                    with torch.inference_mode():
                        logits = model(**encoded).logits.float().log_softmax(-1)
                        tokens = (
                            logits[:, :-1]
                            .gather(-1, encoded.input_ids[:, 1:, None])
                            .squeeze(-1)
                            .cpu()
                            .numpy()
                        )
                    # The released scorer sums per-token log probabilities in sequence order.
                    for row, length in zip(
                        tokens, encoded.attention_mask.sum(1).cpu().tolist()
                    ):
                        scores.append(float(sum(row[: length - 1])))
                idx, text = select_rescored_candidate(
                    candidates, scores, rescoring["score_weights"]
                )
                _save(
                    run._item("opt_rescored", s["session"], t),
                    {
                        "sample_id": item["sample_id"],
                        "n_candidates": len(candidates),
                        "candidate_opt_log_scores": scores,
                        "rescored_candidate_index": idx,
                        "rescored_decoded": text,
                        "status": "complete",
                    },
                )
                count += 1
        _save(
            run.output / "opt_rescore_progress.json",
            {
                "status": "complete",
                "trials_complete": count,
                "protocol": stage_protocol(run.settings, "rescore"),
                "sessions": [row["session"] for row in sessions],
            },
        )

    @classmethod
    def threegram(cls, data_dir, output_dir, config=None):
        """Compare the released 3-gram and 5-gram recipes on identical emissions."""
        from .wfst import WordDecoder, graph_logits

        run = cls(output_dir, config)
        data = Path(data_dir)
        options = run.settings["word_decoder"]
        recipe = options["threegram"]
        decoder = WordDecoder(
            data / recipe["directory"], recipe["nbest"], recipe["acoustic_scale"], options
        )
        if (run.output / "shared_nbest_progress.json").exists():
            run._nbest_sessions()
        else:
            # Older three-gram evaluations read the published per-trial files directly.
            check_stage_protocol({}, run.settings, "nbest")
        total, sessions = [], []
        for s in run._sessions():
            rows = []
            with np.load(run.output / s["logits"], allow_pickle=False) as inf:
                logits = graph_logits(inf["logits"])
                lengths = inf["logitLengths"]
            for t, length in enumerate(lengths):
                item = _read(run._item("shared_5gram_nbest", s["session"], t))
                hypotheses = decoder.decode(
                    logits[t, : int(length)],
                    blank_penalty=np.log(recipe["blank_penalty_factor"]),
                )
                hypothesis = hypotheses[0][0].strip() if hypotheses else ""
                row = paired(item["reference"], hypothesis, item["reference_decoded"])
                row.update(
                    sample_id=item["sample_id"],
                    session=s["session"],
                    reference=item["reference"],
                    threegram_decoded=hypothesis,
                    fivegram_decoded=item["reference_decoded"],
                )
                _save(run._item("native_3gram", s["session"], t), row)
                rows.append(row)
            total.extend(rows)
            sessions.append({"session": s["session"], **summarize(rows)})
        _save(
            run.output / "native_3gram_comparison.json",
            {
                "status": "complete_secondary_comparison",
                "all_utterances": summarize(total),
                "sessions": sessions,
            },
        )

    @classmethod
    def prior(cls, data_dir, output_dir, config=None):
        """Compare TRAIN frequency with CTC plus frequency on identical utterance support."""
        from omegaconf import OmegaConf

        from .prior import candidates_from_train, prior_metrics, score_ctc

        run = cls(output_dir, config)
        data = Path(data_dir)
        release = run.settings["release_data"]
        checkpoint = OmegaConf.load(data / release["checkpoint_settings"])
        support = candidates_from_train(
            data,
            list(checkpoint.dataset.sessions),
            config=run.settings,
        )
        _save(run.output / "train_utterance_candidates.json", support)
        candidates = support["candidates"]
        prior_index = int(np.argmax([candidate["log_prior"] for candidate in candidates]))
        prior_text = candidates[prior_index]["text"]
        vocabulary = {candidate["text"] for candidate in candidates}
        all_rows, sessions = [], []
        for session in run._sessions():
            name = session["session"]
            rows = []
            with np.load(run.output / session["logits"], allow_pickle=False) as emissions:
                logits = emissions["logits"]
                letters = emissions["transcriptions"]
                for i, length in enumerate(emissions["logitLengths"]):
                    reference = (
                        "".join(chr(int(c)) for c in letters[i])
                        .split("\x00", 1)[0]
                        .strip()
                    )
                    scores = score_ctc(
                        logits[i, : int(length)],
                        candidates,
                        chunk_size=run.settings["ctc_prior"]["candidate_batch_size"],
                    )
                    no_path = not np.isfinite(scores).any()
                    neural_index = prior_index if no_path else int(np.argmax(scores))
                    neural_text = candidates[neural_index]["text"]
                    ref = reference.split(" ")
                    row = dict(
                        sample_id=f"{name}/test/{i}",
                        session=name,
                        reference=reference,
                        prior_only=prior_text,
                        neural_plus_prior=neural_text,
                        prior_candidate_index=prior_index,
                        neural_candidate_index=neural_index,
                        n_reference_words=len(ref),
                        prior_word_errors=align(ref, prior_text.split(" "))["errors"],
                        neural_word_errors=align(ref, neural_text.split(" "))["errors"],
                        target_text_in_training_support=reference in vocabulary,
                        no_finite_ctc_path_prior_fallback=no_path,
                    )
                    _save(run._item("train_prior_rows", name, i), row)
                    rows.append(row)
            all_rows.extend(rows)
            sessions.append({"session": name, **prior_metrics(rows)})
        _save(
            run.output / "train_prior_comparison.json",
            {
                "status": "complete_closed_train_utterance_diagnostic",
                "n_participants": 1,
                "n_candidates": len(candidates),
                "overall": prior_metrics(all_rows),
                "sessions": sessions,
            },
        )

    @classmethod
    def analysis(cls, output_dir, config=None):
        """Score OPT transitions and the within-session, duration-matched donor comparison."""
        run = cls(output_dir, config)
        all_rows, factorial, sessions, exclusions = [], [], [], []
        mismatch_rows = []
        bin_seconds = run.evaluation["duration_bin_seconds"]
        bin_frames = bin_seconds * run.evaluation["logit_frames_per_second"]
        if not math.isfinite(bin_frames) or bin_frames <= 0:
            raise ValueError("Duration bins must cover a positive number of logit frames")
        bin_label = f"duration_bin_{bin_seconds:g}s"
        shared = run._nbest_sessions()
        opt_progress = run.output / "opt_rescore_progress.json"
        opt = _read(opt_progress) if opt_progress.exists() else {}
        check_stage_protocol(opt, run.settings, "rescore")
        if opt and (
            opt["status"] != "complete"
            or opt["trials_complete"] != sum(row["n_trials"] for row in shared)
            or (
                "protocol" in opt
                and opt.get("sessions") != [row["session"] for row in shared]
            )
        ):
            raise ValueError("OPT output does not cover the selected N-best sessions")
        for index, session in zip(run.evaluation["session_indices"], shared):
            name = session["session"]
            rows, bins = [], defaultdict(list)
            for i in range(session["n_trials"]):
                trial = _read(run._item("shared_5gram_nbest", name, i))
                rescored = _read(run._item("opt_rescored", name, i))
                sample = f"{name}/test/{i}"
                if trial["sample_id"] != sample or rescored["sample_id"] != sample:
                    raise ValueError(f"Paired trial identity differs at {sample}")
                idx, after = select_rescored_candidate(
                    trial["candidates"],
                    rescored["candidate_opt_log_scores"],
                    run.settings["rescoring"]["score_weights"],
                )
                if (
                    idx != rescored["rescored_candidate_index"]
                    or after != rescored["rescored_decoded"]
                ):
                    raise ValueError(f"Rescored selection differs at {sample}")
                reference, before = trial["reference"], trial["reference_decoded"]
                row = dict(
                    paired(reference, before, after),
                    sample_id=sample,
                    session=name,
                    reference=reference,
                    before=before,
                    after=after,
                )
                rows.append(row)
                bins[int(trial["n_logit_frames"] // bin_frames)].append(row)
            sessions.append(
                {
                    "session": name,
                    "session_index": index,
                    **summarize(rows),
                }
            )
            all_rows.extend(rows)
            for duration_bin, group in sorted(bins.items()):
                group.sort(key=lambda row: row["sample_id"])
                for i, recipient in enumerate(group):
                    donor = group[(i + 1) % len(group)]
                    if len(group) == 1 or donor["reference"] == recipient["reference"]:
                        reason = (
                            "singleton_duration_bin"
                            if len(group) == 1
                            else "fixed_donor_has_identical_target_text_no_replacement"
                        )
                        exclusions.append(
                            {"sample_id": recipient["sample_id"], "reason": reason}
                        )
                        continue
                    aligned = paired(
                        recipient["reference"], recipient["before"], recipient["after"]
                    )
                    mismatched = paired(
                        recipient["reference"], donor["before"], donor["after"]
                    )
                    mismatch_rows.append(
                        {
                            "sample_id": recipient["sample_id"],
                            "session": name,
                            "donor_sample_id": donor["sample_id"],
                            bin_label: duration_bin,
                            "reference": recipient["reference"],
                            "aligned_decoded": recipient["before"],
                            "mismatched_decoded": donor["before"],
                            "n_reference_words": aligned["reference_words"],
                            "aligned_word_errors": aligned["before_errors"],
                            "mismatched_word_errors": mismatched["before_errors"],
                        }
                    )
                    factorial.append(
                        {
                            "sample_id": recipient["sample_id"],
                            "session": name,
                            "donor_sample_id": donor["sample_id"],
                            bin_label: duration_bin,
                            "aligned": aligned,
                            "donor": mismatched,
                        }
                    )
        expected_trials = (
            len(run.evaluation["session_indices"]) * run.evaluation["trials_per_session"]
        )
        if (
            len(all_rows) != expected_trials
            or len(factorial) != run.evaluation["matched_trials"]
        ):
            raise ValueError("Released trial and donor coverage changed")
        summary = {
            "status": "complete_primary_case_study",
            "protocol": stage_protocol(run.settings, "analysis"),
            "all_utterances": summarize(all_rows),
            "sessions": sessions,
            "unambiguous_alignment_subset": summarize(
                [r for r in all_rows if not r["ambiguous_optimal_alignment"]]
            ),
        }
        _save(run.output / "paired_5gram_opt_summary.json", {"status": "in_progress"})
        _save(
            run.output / "mismatch_paired_rows.json",
            {"rows": mismatch_rows, "exclusions": exclusions},
        )
        _save(
            run.output / "mismatch_comparison.json",
            {
                "status": "complete",
                "n_participants": 1,
                "overall": _mismatch_metrics(mismatch_rows),
                "n_excluded": len(exclusions),
                "exclusions": exclusions,
                "sessions": [
                    {
                        "session": block["session"],
                        **_mismatch_metrics(
                            [r for r in mismatch_rows if r["session"] == block["session"]]
                        ),
                    }
                    for block in sessions
                ],
            },
        )
        with tempfile.NamedTemporaryFile("w", dir=run.output, delete=False) as fp:
            for row in factorial:
                fp.write(json.dumps(row, allow_nan=False) + "\n")
        Path(fp.name).replace(run.output / "paired_rows.jsonl")
        columns = [
            "sample_id",
            "session",
            "reference",
            "before",
            "after",
            "reference_words",
            "before_errors",
            "after_errors",
            "wrong_to_right_words",
            "right_to_wrong_words",
            "before_insertions",
            "after_insertions",
            "ambiguous_optimal_alignment",
        ]
        with tempfile.NamedTemporaryFile(
            "w", dir=run.output, delete=False, newline=""
        ) as fp:
            writer = csv.DictWriter(fp, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        Path(fp.name).replace(run.output / "paired_5gram_opt_trials.csv")
        _save(run.output / "paired_5gram_opt_summary.json", summary)


def _mismatch_metrics(rows):
    words = sum(row["n_reference_words"] for row in rows)
    aligned = sum(row["aligned_word_errors"] for row in rows)
    mismatched = sum(row["mismatched_word_errors"] for row in rows)
    return {
        "n_trials": len(rows),
        "n_reference_words": words,
        "aligned_wer": aligned / words if words else None,
        "mismatched_wer": mismatched / words if words else None,
        "delta_mismatched_minus_aligned_wer": (mismatched - aligned) / words
        if words
        else None,
    }


def main():
    """Run a stage requested through the original positional worker command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("setup", "rnn", "nbest", "opt", "threegram", "prior", "analysis"),
    )
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "repo", type=Path, nargs="?", help=argparse.SUPPRESS
    )  # Legacy positional argument.
    parser.add_argument("output", type=Path)
    parser.add_argument("opt", type=Path)
    parser.add_argument(
        "--config", type=Path, help="Path to the Willett workflow settings."
    )
    args = parser.parse_args()
    if args.stage == "setup":
        ReleasedSpeechDecoder.setup(args.data, config=args.config)
    elif args.stage == "opt":
        ReleasedSpeechDecoder.rescore(args.output, args.opt, config=args.config)
    elif args.stage == "analysis":
        ReleasedSpeechDecoder.analysis(args.output, config=args.config)
    else:
        getattr(ReleasedSpeechDecoder, args.stage)(
            args.data, args.output, config=args.config
        )


if __name__ == "__main__":
    main()
