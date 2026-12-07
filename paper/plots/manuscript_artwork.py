"""Reuse the original artwork in figures replotted from saved observations."""

from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image


def embedded_images(figure, xrefs):
    """Read the specified PDF image objects in display order as RGB images."""
    pdf = Path(__file__).resolve().parents[2] / "results/figures" / f"figure_{figure}.pdf"
    with pymupdf.open(pdf) as document:
        images = []
        for xref in xrefs:
            stream = document.extract_image(xref)
            with Image.open(BytesIO(stream["image"])) as image:
                images.append(image.convert("RGB"))
    return images


def save_with_manuscript_panels(fig, output_pdf, manuscript, *panels):
    """Insert each vector clip at its original position in the data plot."""
    with BytesIO() as buffer:
        fig.savefig(buffer, format="pdf")
        with pymupdf.open(stream=buffer, filetype="pdf") as plotted:
            for panel in panels:
                plotted[0].show_pdf_page(panel, manuscript, clip=panel)
            plotted.save(output_pdf, garbage=3, deflate=True)
