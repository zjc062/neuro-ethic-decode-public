"""Layout and plotting conventions for the manuscript comparison panels.

Positions are in millimeters on a 170-mm-wide canvas. Point offsets displace
overlapping observations only along the categorical axis.
"""

import matplotlib.pyplot as plt
import numpy as np

INK, GRAY, PALE = "#233744", "#677985", "#a6b6bf"
TEAL, PURPLE, ORANGE, BLUE = "#087e8b", "#8050a1", "#c56530", "#326480"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#aeb9c0",
            "axes.linewidth": 0.6,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def figure(height):
    style()
    f = plt.figure(figsize=(170 / 25.4, height / 25.4), dpi=180)
    return f


def ax(f, x, y, w, h):
    return f.add_axes(
        [x / 170, y / (f.get_figheight() * 25.4), w / 170, h / (f.get_figheight() * 25.4)]
    )


def text(f, x, y, s, **kw):
    return f.text(x / 170, y / (f.get_figheight() * 25.4), s, **kw)


def title(f, x, y, s):
    return text(f, x, y, s, fontsize=9, weight="bold", va="bottom")


def grid(a, axis="y"):
    a.grid(axis=axis, color="#e5eaed", lw=0.5)
    a.set_axisbelow(True)
    a.tick_params(length=2.5, pad=3)


def jitter(n, width=0.13):
    return np.sin(np.arange(n) * 2.399963229728653) * width


def cloud(a, values, y, mean, color=TEAL):
    a.scatter(
        values, y + jitter(len(values)), s=8, alpha=0.42, c=color, linewidths=0, zorder=3
    )
    a.scatter(
        [mean],
        [y],
        s=28,
        marker="D",
        c=color,
        edgecolors="white",
        linewidths=0.5,
        zorder=4,
    )


def paired(a, rows, means, labels, color=TEAL, fmt=".2f", annotate=True):
    n = len(rows)
    for i, values in enumerate(rows):
        offset = (i - (n - 1) / 2) * min(0.01, 0.12 / max(n, 1))
        a.plot(
            np.arange(len(means)) + offset,
            values,
            color=PALE,
            alpha=0.18 if n > 30 else 0.65,
            lw=0.5,
            marker="o",
            ms=1.6 if n > 30 else 2.5,
        )
    a.plot(range(len(means)), means, c=color, marker="D", lw=1.25, ms=4.2, zorder=4)
    if annotate:
        for x, y in enumerate(means):
            a.annotate(
                format(y, fmt),
                (x, y),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                c=color,
                fontsize=8,
            )
    a.set_xticks(range(len(labels)), labels)
    a.set_xlim(-0.25, len(labels) - 0.75)
    grid(a)


def save_pdf(f, output_pdf):
    try:
        f.savefig(output_pdf, format="pdf", dpi=300)
    finally:
        plt.close(f)
