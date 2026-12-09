"""Compare paired participant errors across LM-on, LM-off and donor conditions."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .. import recording_contribution as study
from .decode import load_settings, select_matched


def _read_journals(directory: Path, condition: str):
    indexed = {}
    for path in sorted(directory.glob("shard-*.jsonl")):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                uid = row["id"]
                if row["condition"] != condition or uid in indexed:
                    raise ValueError(
                        f"Unexpected condition or duplicate {uid} in {path.name}"
                    )
                indexed[uid] = row
    return indexed


def _write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(config: str) -> dict:
    """Compare aligned and permuted predictions with and without LM scoring.

    Parameters
    ----------
    config : str
        Path to the JSON settings. The prior study supplies aligned,
        permuted and prior-only LM-on journals. The LM-off journal supplies
        one prediction per matched sentence. All inputs are held-out scores.

    Returns
    -------
    dict
        Participant-weighted character and word error rates for both released
        targets, paired factorial contrasts, percentile intervals and donor-map
        sensitivities. A unit difference of 1 is 100 percentage points.
        Results use 190 matched sentences for the factorial comparison and
        all 521 sentences for the secondary aligned and prior-only summaries.
        It writes the three CSV tables, JSON summary, figure and Markdown report.
    """
    settings = load_settings(config)
    base = study.load_config(settings["base_config"])
    rows = study.load_ensemble(base)
    matched, source = select_matched(rows)
    ids = [row["id"] for row in matched]
    people = sorted({row["subject"] for row in matched})
    if len(source) != 521:
        raise ValueError(
            "The full secondary analysis requires all 521 exported sentences"
        )
    paths = Path(base["scratch_dir"]) / "decode"
    aligned = _read_journals(paths / "aligned", "aligned")
    permuted = _read_journals(paths / "permuted", "permuted")
    prior = _read_journals(paths / "prior", "prior")
    off = _read_journals(
        Path(settings["scratch_dir"]) / "decode/aligned_lm_off", "aligned_lm_off"
    )
    for arm, results, expected in (
        ("aligned", aligned, source),
        ("prior", prior, source),
        ("permuted", permuted, ids),
        ("aligned_lm_off", off, ids),
    ):
        if set(results) != set(expected):
            raise ValueError(f"Incomplete or unexpected sentence IDs for {arm}")
        for uid, row in results.items():
            if any(
                row[key] != source[uid][key]
                for key in ("subject", "source_record", "n_steps", "target")
            ):
                raise ValueError(f"Mismatched sentence metadata for {arm} / {uid}")
            if len(row["prediction"]) != row["n_steps"]:
                raise ValueError(f"Unexpected decoded length for {arm} / {uid}")
    for uid in ids:
        donor = source[uid]["donor_id"]
        if (
            permuted[uid]["prediction"] != aligned[donor]["prediction"]
            or off[uid]["frozen_donor_id"] != donor
        ):
            raise ValueError(f"Prediction does not match the fixed donor for {uid}")

    predictions = {
        "aligned_on": {uid: aligned[uid]["prediction"] for uid in ids},
        "permuted_on": {uid: permuted[uid]["prediction"] for uid in ids},
        "aligned_off": {uid: off[uid]["prediction"] for uid in ids},
        "permuted_off": {uid: off[source[uid]["donor_id"]]["prediction"] for uid in ids},
        "prior_on": {uid: prior[uid]["prediction"] for uid in ids},
    }

    rng = random.Random(settings["design"]["bootstrap_seed"])
    bootstrap_indices = np.array(
        [
            [rng.randrange(len(people)) for _ in people]
            for _ in range(settings["design"]["bootstrap_replicates"])
        ]
    )

    def effect(per_subject):
        values = np.array([per_subject[p] for p in people])
        samples = np.sort(values[bootstrap_indices].mean(axis=1))
        return {
            "mean_difference": float(values.mean()),
            "per_subject": per_subject,
            "ci95": [
                float(samples[int(0.025 * (len(samples) - 1))]),
                float(samples[int(0.975 * (len(samples) - 1))]),
            ],
            "unit": "error-rate difference; multiply by100 for percentage points",
            "uncertainty": "marginal paired participant bootstrap, conditional on model and specified donor scheme",
        }

    contrasts = {
        "lm_gain_aligned": {"aligned_off": 1, "aligned_on": -1},
        "lm_gain_permuted": {"permuted_off": 1, "permuted_on": -1},
        "alignment_gain_on": {"permuted_on": 1, "aligned_on": -1},
        "alignment_gain_off": {"permuted_off": 1, "aligned_off": -1},
        "interaction": {
            "aligned_off": 1,
            "aligned_on": -1,
            "permuted_off": -1,
            "permuted_on": 1,
        },
    }
    targets, row_table, person_table = {}, [], []
    for target_key in ("target", "typed"):
        arm_rows = {}
        for arm, strings in predictions.items():
            sentence_scores = []
            for uid in ids:
                metrics = study.errors(source[uid][target_key], strings[uid])
                rec = {"id": uid, "subject": source[uid]["subject"], **metrics}
                sentence_scores.append(rec)
                row_table.append(
                    {
                        "target_kind": target_key,
                        "arm": arm,
                        "id": uid,
                        "subject": rec["subject"],
                        "reference": source[uid][target_key],
                        "prediction": strings[uid],
                        **metrics,
                    }
                )
            arm_rows[arm] = sentence_scores
        stats = {
            arm: {
                metric: study.subject_summary(values, metric) for metric in ("CER", "WER")
            }
            for arm, values in arm_rows.items()
        }
        effects = {
            name: {
                metric: effect(
                    {
                        p: sum(
                            w * stats[arm][metric]["per_subject"][p]
                            for arm, w in terms.items()
                        )
                        for p in people
                    }
                )
                for metric in ("CER", "WER")
            }
            for name, terms in contrasts.items()
        }
        secondary = {}
        for arm, strings in [("aligned_on", aligned), ("prior_on", prior)]:
            records = [
                {
                    "subject": source[uid]["subject"],
                    **study.errors(source[uid][target_key], rec["prediction"]),
                }
                for uid, rec in strings.items()
            ]
            secondary[arm] = {
                m: study.subject_summary(records, m) for m in ("CER", "WER")
            }
        targets[target_key] = {
            "primary": stats,
            "effects": effects,
            "full521_secondary": secondary,
        }
        for p in people:
            entry = {
                "target_kind": target_key,
                "subject": p,
                "n": sum(source[u]["subject"] == p for u in ids),
            }
            for arm in stats:
                for metric in ("CER", "WER"):
                    entry[f"{arm}_{metric}"] = stats[arm][metric]["per_subject"][p]
            person_table.append(entry)
    # Target and context audit does not filter, select or alter any predictions.
    target_audit = {}
    for label, selected in [("primary190", ids), ("full521", sorted(source))]:
        selected_rows = [source[u] for u in selected]
        target_audit[label] = {
            "rows": len(selected),
            "subjects": len({r["subject"] for r in selected_rows}),
            "different_target_strings": sum(
                r["target"] != r["typed"] for r in selected_rows
            ),
            "empty_true": sum(not r["target"] for r in selected_rows),
            "empty_typed": sum(not r["typed"] for r in selected_rows),
            "true_length_differs_from_steps": sum(
                len(r["target"]) != r["n_steps"] for r in selected_rows
            ),
            "typed_length_differs_from_steps": sum(
                len(r["typed"]) != r["n_steps"] for r in selected_rows
            ),
            "cue_copy_vs_processed_typed": {
                m: study.subject_summary(
                    [
                        {"subject": r["subject"], **study.errors(r["typed"], r["target"])}
                        for r in selected_rows
                    ],
                    m,
                )
                for m in ("CER", "WER")
            },
            "cue_copy_vs_true": "zero by identity under oracle cue access; not an evaluated cue-withheld baseline",
        }
    # All admissible donor costs are computed once. Per-recipient averaging avoids stratum-size weighting.
    groups = defaultdict(list)
    for uid in ids:
        r = source[uid]
        groups[(r["subject"], r["source_record"], r["n_steps"])].append(uid)
    neighbors = {
        uid: [v for v in group if v != uid] for group in groups.values() for uid in group
    }
    costs = {}
    for target_key in ("target", "typed"):
        for state, decoded in [("on", aligned), ("off", off)]:
            costs[target_key, state] = {
                (uid, donor): study.errors(
                    source[uid][target_key], decoded[donor]["prediction"]
                )
                for uid in ids
                for donor in neighbors[uid]
            }
    exact, sensitivity, map_rows = {}, {}, []
    for target_key in ("target", "typed"):
        state_summaries = {}
        for state in ("on", "off"):
            cache = costs[target_key, state]
            records = [
                {
                    "subject": source[u]["subject"],
                    **{
                        m: sum(cache[u, d][m] for d in neighbors[u]) / len(neighbors[u])
                        for m in ("CER", "WER")
                    },
                }
                for u in ids
            ]
            metric_summaries = {
                m: study.subject_summary(records, m) for m in ("CER", "WER")
            }
            for m in ("CER", "WER"):
                per = {
                    p: metric_summaries[m]["per_subject"][p]
                    - targets[target_key]["primary"][f"aligned_{state}"][m][
                        "per_subject"
                    ][p]
                    for p in people
                }
                metric_summaries[m]["alignment_gain"] = effect(per)
            state_summaries[state] = metric_summaries
        exact[target_key] = state_summaries
    distinct_maps = set()
    seeds = settings["design"]["donor_map_seeds"]
    for seed in range(seeds["first"], seeds["first"] + seeds["count"]):
        mapping, _ = study.permutation_map(rows, seed)
        distinct_maps.add(tuple(mapping[u] for u in ids))
        for target_key in ("target", "typed"):
            for state in ("on", "off"):
                records = [
                    {
                        "subject": source[u]["subject"],
                        **costs[target_key, state][u, mapping[u]],
                    }
                    for u in ids
                ]
                for m in ("CER", "WER"):
                    score = study.subject_summary(records, m)["mean"]
                    map_rows.append(
                        {
                            "seed": seed,
                            "target_kind": target_key,
                            "lm": state,
                            "metric": m,
                            "permuted_error": score,
                            "alignment_gain": score
                            - targets[target_key]["primary"][f"aligned_{state}"][m][
                                "mean"
                            ],
                        }
                    )
    for target_key in ("target", "typed"):
        state_ranges = {}
        for state in ("on", "off"):
            metric_ranges = {}
            for m in ("CER", "WER"):
                selected = [
                    r
                    for r in map_rows
                    if (r["target_kind"], r["lm"], r["metric"]) == (target_key, state, m)
                ]
                metric_ranges[m] = {
                    k: {
                        "minimum": min(r[k] for r in selected),
                        "maximum": max(r[k] for r in selected),
                        "mean": sum(r[k] for r in selected) / len(selected),
                    }
                    for k in ("permuted_error", "alignment_gain")
                }
            state_ranges[state] = metric_ranges
        sensitivity[target_key] = state_ranges
    robustness = {
        "method": settings["design"]["donor_robustness"],
        "matched_strata": len(groups),
        "stratum_sizes": dict(Counter(len(g) for g in groups.values())),
        "ordered_admissible_pairs": sum(map(len, neighbors.values())),
        "forced_single_donor_rows": sum(len(v) == 1 for v in neighbors.values()),
        "evaluated_maps": seeds["count"],
        "unique_maps": len(distinct_maps),
        "exact_donor_expectation": exact,
        "map_sensitivity": sensitivity,
        "range_interpretation": "Observed range of prespecified100 maps; neither confidence interval nor global extrema.",
    }
    result = {
        "status": "complete",
        "design": settings["design"],
        "coverage": {
            "primary_rows": 190,
            "participants": 19,
            "excluded_singletons": 331,
            "full_support_rows": 521,
            "new_aligned_lm_off_rows": len(off),
            "permuted_off_reused_donor_rows": 190,
        },
        "target_audit": target_audit,
        "targets": targets,
        "robustness": robustness,
        "no_training": True,
    }
    out = Path(settings["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "row_metrics.csv", row_table)
    _write_csv(out / "participant_means.csv", person_table)
    _write_csv(out / "donor_map_sensitivity.csv", map_rows)
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    draw(out, result)
    _write_report(out, result)
    return result


def _write_report(out, result):
    primary = result["targets"]["target"]
    rows = [
        "# Alignment and language-model scoring",
        "",
        "Participant-averaged errors on the 190 donor-matched sentences from 19 participants.",
        "",
        "| Condition | Cue CER (%) | Typed-key CER (%) |",
        "| --- | ---: | ---: |",
    ]
    for arm, stats in primary["primary"].items():
        typed = result["targets"]["typed"]["primary"][arm]["CER"]["mean"]
        rows.append(f"| {arm} | {100 * stats['CER']['mean']:.3f} | {100 * typed:.3f} |")
    rows.extend(
        [
            "",
            "| Contrast | CER difference (pp) | Paired 95% CI (pp) |",
            "| --- | ---: | ---: |",
        ]
    )
    for name, effects in primary["effects"].items():
        estimate = effects["CER"]
        low, high = estimate["ci95"]
        rows.append(
            f"| {name} | {100 * estimate['mean_difference']:.3f} | {100 * low:.3f} to {100 * high:.3f} |"
        )
    (out / "final_report.md").write_text("\n".join(rows) + "\n")


def draw(out: Path, r: dict) -> None:
    """Plot the participant-level matched CERs and factorial contrasts.

    Parameters
    ----------
    out : Path
        Results directory for factorial_summary.png.
    r : dict
        Summary produced by the interaction analysis. Its intended-target
        panel contains CER fractions for four arms and paired participant
        bootstrap intervals. The figure expresses effects in percentage points.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = r["targets"]["target"]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, axes = plt.subplots(
            1, 2, figsize=(11.6, 5.4), gridspec_kw={"width_ratios": [1, 1.2]}
        )
        ax = axes[0]
        for alignment, color, label in [
            ("aligned", "#257C81", "Aligned"),
            ("permuted", "#8565A5", "Permuted"),
        ]:
            stats = [
                t["primary"][alignment + "_" + state]["CER"] for state in ("off", "on")
            ]
            for p in stats[0]["per_subject"]:
                ax.plot(
                    [0, 1],
                    [100 * s["per_subject"][p] for s in stats],
                    color=color,
                    alpha=0.22,
                    lw=0.8,
                )
            ax.plot(
                [0, 1],
                [100 * s["mean"] for s in stats],
                "-o",
                color=color,
                lw=2.5,
                label=label,
            )
        ax.set_xticks([0, 1], ["LM score off", "LM score on"])
        ax.set_xlim(-0.15, 1.15)
        ax.set_ylabel("Character error rate (%)")
        ax.set_title("A  Matched factorial comparison", loc="left", fontweight="bold")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.18)
        ax = axes[1]
        labels = [
            ("lm_gain_aligned", "LM gain: aligned"),
            ("lm_gain_permuted", "LM gain: permuted"),
            ("interaction", "Difference in LM gains"),
        ]
        for y, (name, label) in enumerate(labels):
            e = t["effects"][name]["CER"]
            lo, hi = e["ci95"]
            v = e["mean_difference"]
            color = "#257C81" if y != 1 else "#8565A5"
            ax.plot([100 * lo, 100 * hi], [y, y], lw=3, color=color)
            ax.scatter([100 * v], [y], s=50, color=color)
            ax.annotate(
                f"{100 * v:.2f}",
                (100 * v, y),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.set_yticks(range(3), [label for _, label in labels])
        ax.invert_yaxis()
        ax.set_ylim(2.6, -0.6)
        ax.axvline(0, color="#59646B", lw=0.9, ls="--")
        ax.set_xlabel("CER improvement (percentage points)")
        ax.set_title(
            "B  Paired effects and marginal 95% CI", loc="left", fontweight="bold"
        )
        ax.grid(axis="x", alpha=0.18)
        fig.suptitle(
            "Frozen MEG predictions: alignment \u00d7 language-model score",
            fontsize=14,
            fontweight="bold",
        )
        fig.text(
            0.5,
            0.015,
            "190 matched sentences / 19 participants; intended/cue target. Retrospective follow-up.\nCI: paired participant bootstrap; fixed model and donor map. Not a raw-neural causal decomposition.",
            ha="center",
            fontsize=9,
            color="#46535C",
        )
        fig.tight_layout(rect=(0, 0.09, 1, 0.94), w_pad=2)
        fig.savefig(out / "factorial_summary.png", dpi=180, facecolor="white")
        plt.close(fig)
