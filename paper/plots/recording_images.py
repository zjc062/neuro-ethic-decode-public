"""Draw the cross-modality recording comparisons in manuscript Figure 1."""

from pathlib import Path

import matplotlib.pyplot as plt
import pymupdf
from matplotlib.patches import Rectangle

from . import images, recording
from .history import STYLE
from .manuscript_artwork import save_with_manuscript_panels


def render_01(data_dir, output_pdf, assets_dir):
    """Replot the quantitative panels and preserve the manuscript's artwork and legends."""
    artwork = Path(__file__).resolve().parents[2] / "results/figures/figure_1.pdf"
    with (
        pymupdf.open(artwork) as manuscript,
        plt.rc_context({**STYLE, "font.size": 7.8, "axes.labelsize": 7.8}),
    ):
        page = manuscript[0].rect
        fig = plt.figure(figsize=(page.width / 72, page.height / 72))
        try:
            recording.draw_main(fig, data_dir)
            images.draw_main_scores(fig, data_dir)
            # The PNAS compositor clipped the right edges of the left-hand source axes.
            for x0, x1, top, bottom in (
                (280.15, 306, 13, 133),
                (230.28, 289, 281, 423.97),
            ):
                fig.add_artist(
                    Rectangle(
                        (x0 / page.width, 1 - bottom / page.height),
                        (x1 - x0) / page.width,
                        (bottom - top) / page.height,
                        transform=fig.transFigure,
                        fc="white",
                        ec="none",
                        zorder=10,
                    )
                )
            titles = pymupdf.Rect(0, 0, page.width, 13)
            photos_and_legends = pymupdf.Rect(0, 136, page.width, 281)
            save_with_manuscript_panels(
                fig, output_pdf, manuscript, titles, photos_and_legends
            )
        finally:
            plt.close(fig)
