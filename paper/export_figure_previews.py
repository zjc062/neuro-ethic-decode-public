"""Export the README's PNG previews from the figure PDFs included in the manuscript."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
from PIL import Image

FIGURES = Path(__file__).resolve().parents[1] / "results" / "figures"


def export_pages(pdf, output_dir):
    with pymupdf.open(pdf) as document, TemporaryDirectory(dir=output_dir) as staging:
        for index, page in enumerate(document, 1):
            scale = 1500 / page.rect.width
            pixels = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            suffix = f"_page_{index}" if len(document) > 1 else ""
            name = f"{pdf.stem}{suffix}.png"
            image = Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples)
            image.save(Path(staging) / name, optimize=True)
        for png in Path(staging).glob("*.png"):
            png.replace(output_dir / png.name)
        return len(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pdfs", type=Path, nargs="*", help="Default: all manuscript figure PDFs."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=FIGURES, help="Destination for PNGs."
    )
    args = parser.parse_args()
    pdfs = args.pdfs or sorted(FIGURES.glob("figure_*.pdf"))
    if not pdfs:
        parser.error(f"No manuscript figure PDFs in {FIGURES}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    count = sum(export_pages(pdf, args.output_dir) for pdf in pdfs)
    print(f"Wrote {count} preview pages to {args.output_dir}")


if __name__ == "__main__":
    main()
