"""Plot the manuscript figures from the saved results in results/figure_data."""

import argparse
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]

# PNAS figure order. Figures sharing an analysis read the same result files.
PLOTS = {
    "1": "recording_images",
    "2": "history",
    "3": "observed_outputs",
    "S1": "recording",
    "S2": "images",
    "S3": "history",
    "S4": "observed_outputs",
    "S5": "resources",
    "S6": "context",
    "S7": "context",
    "S8": "candidates",
    "S9": "candidates",
    "S10": "alignment",
    "S11": "alignment",
    "S12": "reconstructions",
    "S13": "selection",
    "S14": "selection",
    "S15": "pretraining_timing",
    "S16": "pretraining_timing",
    "S17": "calibration",
    "S18": "calibration",
    "S19": "processing",
    "S20": "processing",
    "S21": "depth_clipping",
    "S22": "depth_clipping",
    "S23": "foundation",
    "S24": "foundation",
}


def fetch_assets(selected, data_dir, assets_dir):
    """Cache external example material used by the selected figures."""
    sources = [
        ({"1", "S2"}, "images", "download_images"),
        ({"3", "S4"}, "observed_outputs", "fetch_assets"),
        ({"S1"}, "recording_sources", "prepare_assets"),
        ({"S5"}, "prepare_resource_images", "prepare"),
        ({"S12"}, "reconstructions", "prepare_assets"),
    ]
    for figures, module, function in sources:
        if figures.intersection(selected):
            print(
                f"Preparing example assets for {', '.join(sorted(figures.intersection(selected)))}",
                flush=True,
            )
            getattr(import_module(f"plots.{module}"), function)(data_dir, assets_dir)


def plot_figures(selected, data_dir, output_dir, assets_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        files = []
        for figure in selected:
            prefix = "S" if figure.startswith("S") else ""
            index = int(figure.removeprefix("S"))
            number = f"S{index:02d}" if prefix else figure
            pdf = Path(temporary) / f"figure_{number}.pdf"
            module = import_module(f"plots.{PLOTS[figure]}")
            render = getattr(module, f"render_{prefix.lower()}{index:02d}")

            print(f"Plotting Figure {figure}", flush=True)
            with matplotlib.rc_context():
                matplotlib.rcdefaults()
                render(data_dir, pdf, assets_dir)
            plt.close("all")
            files.append(pdf)
        for pdf in files:
            pdf.replace(output_dir / pdf.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure",
        nargs="+",
        choices=PLOTS,
        type=str.upper,
        metavar="ID",
        help="Select figure IDs (1–3 or S1–S24). Default: all figures.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "results/figure_data",
        help="Directory containing the saved figure results.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/plotted_figures",
        help="Where to write the numbered PDFs (default: results/plotted_figures).",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=ROOT / "data/figure_assets",
        help="Local directory for original example images and text.",
    )
    parser.add_argument(
        "--fetch-assets",
        action="store_true",
        help="Acquire original example assets used by the selected figures.",
    )
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.figure or PLOTS))
    try:
        if args.fetch_assets:
            fetch_assets(selected, args.data_dir, args.assets_dir)
        plot_figures(selected, args.data_dir, args.output_dir, args.assets_dir)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote {len(selected)} figure PDFs to {args.output_dir}")


if __name__ == "__main__":
    main()
