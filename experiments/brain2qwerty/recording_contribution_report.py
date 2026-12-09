"""Participant-level Farmako error counts, paired effects and report rendering."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .recording_contribution import load_config, load_ensemble, output_file

ARMS = ("aligned", "prior", "permuted")
LABELS = {
    "aligned": "Aligned predictions",
    "prior": "Specified LM prior",
    "permuted": "Permuted predictions",
}


def _gain(report, control, metric="CER"):
    saved = report["paired_effects"][f"aligned_minus_{control}"][metric]
    return {
        "estimate": -100 * saved["mean_difference"],
        "lower": -100 * saved["ci95"][1],
        "upper": -100 * saved["ci95"][0],
    }


def _draw_figure(path, report, participants):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"aligned": "#257C81", "prior": "#C68138", "permuted": "#8565A5"}
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, axes = plt.subplots(
            1, 2, figsize=(11.4, 5.1), gridspec_kw={"width_ratios": [1.15, 1]}
        )
        ax = axes[0]
        order = ("aligned", "permuted", "prior")
        for participant in participants:
            if not participant["primary_sentences"]:
                continue
            values = [participant[f"primary_{arm}_CER_percent"] for arm in order]
            ax.plot(
                range(3), values, color="#A4ADB3", linewidth=0.7, alpha=0.65, zorder=1
            )
            for x, (arm, value) in enumerate(zip(order, values)):
                ax.scatter(x, value, s=22, color=colors[arm], alpha=0.82, zorder=2)
        means = [100 * report["primary_matched"][arm]["CER"]["mean"] for arm in order]
        ax.scatter(
            range(3),
            means,
            s=105,
            marker="D",
            color="white",
            edgecolors="#172B35",
            linewidth=1.4,
            zorder=3,
            label="Equal participant mean",
        )
        ax.set_xticks(range(3), ["Aligned", "Permuted", "Specified LM\nprior"])
        ax.set_ylabel("Character error rate (%) \u2014 lower is better")
        ax.set_title("A  Paired participant means", loc="left", fontweight="bold")
        ax.grid(axis="y", color="#E4E8EB", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="best", fontsize=8)
        ax = axes[1]
        intervals = []
        for y, control in enumerate(("prior", "permuted")):
            value = _gain(report, control)
            intervals.append({"label": f"{LABELS[control]} minus aligned", **value})
            ax.plot(
                [value["lower"], value["upper"]],
                [y, y],
                color=colors[control],
                linewidth=3,
            )
            ax.scatter(value["estimate"], y, s=65, color=colors[control], zorder=3)
            ax.annotate(
                f"{value['estimate']:.2f} [{value['lower']:.2f}, {value['upper']:.2f}]",
                (value["estimate"], y),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.axvline(0, color="#65717A", linestyle="--", linewidth=1)
        ax.set_yticks(
            [0, 1], ["Specified LM prior\nminus aligned", "Permuted\nminus aligned"]
        )
        ax.set_ylim(1.55, -0.6)
        ax.margins(x=0.22)
        ax.set_xlabel(
            "Paired CER gain (percentage points)\nPositive values favor aligned predictions"
        )
        ax.set_title("B  Gain with marginal 95% interval", loc="left", fontweight="bold")
        ax.grid(axis="x", color="#E4E8EB", linewidth=0.6)
        ax.set_axisbelow(True)
        fig.suptitle(
            "Released MEG decoder: dependence on aligned output predictions",
            fontsize=14,
            y=0.98,
        )
        matched = report["primary_matched"]["aligned"]["CER"]
        full = report["full_support_secondary"]["aligned"]["CER"]
        fig.text(
            0.5,
            0.91,
            f"Primary matched subset: {matched['rows']} / {full['rows']} sentences · "
            f"{matched['subjects']} / {full['subjects']} participants · same recording and output length",
            ha="center",
            fontsize=10,
        )
        fig.text(
            0.5,
            0.055,
            "Retrospective legacy benchmark. Intervals resample participants and condition on one frozen donor map.\n"
            "Given output count and grouping; specified character-LM prior. No neural-input or unseen-date claim.",
            ha="center",
            va="center",
            fontsize=9,
            color="#47545D",
        )
        fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.23, wspace=0.62)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)


def _write_report(
    path, report, raw, participants, same_target, figure, csv_path, settings
):
    primary = report["primary_matched"]
    matched = primary["aligned"]["CER"]
    full = report["full_support_secondary"]["aligned"]["CER"]
    excluded = report["unmatched_rows_excluded_from_primary"]
    published_labels = settings["decoder"]["published_max_labels"]
    alphabet = settings["alphabet"]
    admissible_symbols = sum(not char.isdigit() for char in alphabet)
    prior_gain, permutation_gain = _gain(report, "prior"), _gain(report, "permuted")
    lines = [
        "# Farmako frozen prediction audit",
        "",
        f"On the eligible matched sentences, aligned predictions have participant-mean CER "
        f"**{100 * primary['aligned']['CER']['mean']:.3f}%**. The specified LM prior minus aligned CER is "
        f"**{prior_gain['estimate']:.3f} percentage points** (95% interval {prior_gain['lower']:.3f} to {prior_gain['upper']:.3f}); "
        f"permuted minus aligned CER is **{permutation_gain['estimate']:.3f} points** "
        f"({permutation_gain['lower']:.3f} to {permutation_gain['upper']:.3f}). Positive differences favor aligned predictions.",
        "",
        "This is a retrospective audit of a released MEG sentence-decoding ensemble. It compares aligned exported predictions "
        "with a specified character-LM prior and within-recording prediction permutation, without training or neural-input inference.",
        "",
        f"The primary comparison includes **{matched['rows']} of {full['rows']} sentences from "
        f"{matched['subjects']} of {full['subjects']} participants**. Matching requires the same canonical "
        f"participant, source recording and output length. The three primary arms exclude {excluded} singleton sentences.",
        "",
        "| Primary arm | Participant-mean CER (%) | Participant-mean WER (%) |",
        "| --- | ---: | ---: |",
    ]
    for arm in ARMS:
        lines.append(
            f"| {LABELS[arm]} | {100 * primary[arm]['CER']['mean']:.3f} | {100 * primary[arm]['WER']['mean']:.3f} |"
        )
    lines += [
        "",
        "| Paired gain over aligned predictions | CER percentage points | Marginal 95% interval |",
        "| --- | ---: | ---: |",
    ]
    for control in ("prior", "permuted"):
        value = _gain(report, control)
        lines.append(
            f"| {LABELS[control]} minus aligned | {value['estimate']:.3f} | [{value['lower']:.3f}, {value['upper']:.3f}] |"
        )
    lines += [
        "",
        "Positive gains mean lower error for aligned predictions. Each participant receives equal weight after averaging "
        "sentence-level errors within that participant. Each marginal interval uses the saved "
        f"{settings['bootstrap']['replicates']:,}-replicate paired participant percentile bootstrap estimates, "
        "with their signs reversed to report the gain over aligned predictions. Both intervals condition on the frozen donor map. "
        "Participant sampling uncertainty does not cover "
        "alternative donor maps or model-selection history.",
        "",
        f"The fixed map contains **{same_target} / {matched['rows']} recipient\u2013donor pairs with identical target text**. This is a descriptive "
        "check after mapping was frozen; no pair was removed or replaced based on target text or errors.",
        "",
        f"![Paired participant CER and gain]({figure.name})",
        "",
        "## Separate full-support secondary comparison",
        "",
        f"These results include all {full['rows']} sentences from {full['subjects']} participants.",
        "",
        "| Secondary arm | CER (%) | WER (%) |",
        "| --- | ---: | ---: |",
    ]
    for arm in ("aligned", "prior"):
        values = report["full_support_secondary"][arm]
        lines.append(
            f"| {LABELS[arm]} | {100 * values['CER']['mean']:.3f} | {100 * values['WER']['mean']:.3f} |"
        )
    lines += [
        "",
        "## Reproduction and coverage checks",
        "",
        f"The raw ensemble reproduces CER {100 * raw['raw_CER']['mean']:.6f}% and WER {100 * raw['raw_WER']['mean']:.6f}%. "
        f"The published top-{published_labels} decode reproduces CER {100 * report['published_metrics']['CER']['mean']:.6f}% "
        f"and WER {100 * report['published_metrics']['WER']['mean']:.6f}% across {report['published_metrics']['CER']['rows']} sentences. "
        f"The controlled arms each propose {len(alphabet)} classes. The released decoder's digit exclusion leaves "
        f"{admissible_symbols} admissible output symbols. The published decode provides a separate reproduction check.",
        "",
        "| Participant | Primary sentences | All sentences | Excluded singletons | Same-target donors |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in participants:
        lines.append(
            f"| {row['participant']} | {row['primary_sentences']} | {row['all_sentences']} | "
            f"{row['excluded_singletons']} | {row['same_target_donors']} |"
        )
    lines += [
        "",
        "## What this comparison identifies",
        "",
        "The comparison measures dependence of this frozen output-and-decoder pipeline on correctly aligned exported predictions "
        "beyond the specified count-conditioned character LM, on the eligible legacy benchmark sentences. The ensemble, decoder "
        "parameters, target identities and output-symbol support are fixed across the controlled arms. The permutation retains "
        "participant, recording and length while changing sentence-specific alignment.",
        "",
        "The legacy test influenced development of the public release, so this is supplementary retrospective evidence. The original "
        "task presents sentence cues, and known event timing, output count and sentence grouping remain conditions of the pipeline. "
        "Evaluation targets are the release's `True Sentences` (intended/cue text), not `Typed Sentences`. The prior arm receives "
        "the fixed LM and output count, not all legitimate contextual information such as the full cue text. Neither this contrast "
        "nor permutation isolates brain-signal causality or decomposes all signal, prior and noise sources. It does not establish "
        "clean future-date, new-participant, online or spontaneous-decoding performance.",
        "",
        f"The {excluded} exclusions arise from the prespecified matching requirement, so the primary effect pertains to its eligible subset. "
        "Some participant estimates use few sentences; paired lines expose participant variation without treating sentences as "
        "independent participants. An interval spanning zero does not establish equivalence.",
        "",
        f"Participant-level results: [participant_means.csv]({csv_path.name}).",
        "",
    ]
    path.write_text("\n".join(lines))


def summarize(config: str | Path) -> None:
    """Write the participant table, paired CER figure and textual summary.

    Parameters
    ----------
    config : str or Path
        Experiment settings naming the prepared ensemble and completed four-arm report.
        The primary analysis includes only sentences with a same-record, equal-length
        donor. The secondary aligned and prior analysis includes all released sentences.
    """
    settings = load_config(config)
    output = settings["output_dir"]
    rows = load_ensemble(settings)
    report = json.loads((output / "summary.json").read_text())
    raw = json.loads((output / "raw_validation.json").read_text())
    indexed = {row["id"]: row for row in rows}
    counts = Counter(row["subject"] for row in rows)
    matched = Counter(row["subject"] for row in rows if row["donor_id"] is not None)
    same_target = Counter(
        row["subject"]
        for row in rows
        if row["donor_id"] is not None
        and row["target"] == indexed[row["donor_id"]]["target"]
    )
    participants = []
    for participant in sorted(counts, key=lambda s: int(s[1:])):
        entry = {
            "participant": participant,
            "primary_sentences": matched[participant],
            "all_sentences": counts[participant],
            "excluded_singletons": counts[participant] - matched[participant],
            "same_target_donors": same_target[participant],
        }
        for metric in ("CER", "WER"):
            for arm in ARMS:
                entry[f"primary_{arm}_{metric}_percent"] = (
                    100
                    * report["primary_matched"][arm][metric]["per_subject"][participant]
                    if matched[participant]
                    else None
                )
            for arm in ("aligned", "prior"):
                entry[f"secondary_{arm}_{metric}_percent"] = (
                    100
                    * report["full_support_secondary"][arm][metric]["per_subject"][
                        participant
                    ]
                )
        participants.append(entry)
    csv_path = output / "participant_means.csv"
    with output_file(csv_path) as stream:
        writer = csv.DictWriter(stream, fieldnames=participants[0])
        writer.writeheader()
        writer.writerows(participants)
    figure = output / "paired_summary.png"
    _draw_figure(figure, report, participants)
    _write_report(
        output / "final_report.md",
        report,
        raw,
        participants,
        sum(same_target.values()),
        figure,
        csv_path,
        settings,
    )
