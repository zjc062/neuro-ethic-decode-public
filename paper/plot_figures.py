"""Export the original manuscript PDFs, or redraw measurements with --from-data."""

import argparse
import shutil
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_FIGURES = ROOT / "results/figures"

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
    if output_dir.resolve() == MANUSCRIPT_FIGURES.resolve():
        raise ValueError(
            "Choose an output directory separate from the manuscript originals."
        )
    if data_dir is not None:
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
            if data_dir is None:
                shutil.copyfile(MANUSCRIPT_FIGURES / pdf.name, pdf)
            else:
                module = import_module(f"plots.{PLOTS[figure]}")
                render = getattr(module, f"render_{prefix.lower()}{index:02d}")
                print(f"Plotting Figure {figure} from data", flush=True)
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
        "--from-data",
        action="store_true",
        help="Redraw the underlying measurements. Default: copy the original manuscript PDFs.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Redraw using saved results from this directory (implies --from-data).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Destination (default: results/plotted_figures, or results/data_plots with --from-data).",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        help="Redraw using example images and text from this directory (implies --from-data).",
    )
    parser.add_argument(
        "--fetch-assets",
        action="store_true",
        help="Fetch original example assets for data plots (implies --from-data).",
    )
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.figure or PLOTS))
    from_data = (
        args.from_data
        or args.fetch_assets
        or args.data_dir is not None
        or args.assets_dir is not None
    )
    data_dir = (args.data_dir or ROOT / "results/figure_data") if from_data else None
    assets_dir = args.assets_dir or ROOT / "data/figure_assets"
    output_dir = args.output_dir or ROOT / "results" / (
        "data_plots" if from_data else "plotted_figures"
    )
    try:
        if args.fetch_assets:
            fetch_assets(selected, data_dir, assets_dir)
        plot_figures(selected, data_dir, output_dir, assets_dir)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    kind = "data plot" if from_data else "original manuscript"
    print(
        f"Exported {len(selected)} of {len(PLOTS)} figures to {output_dir} ({kind} PDFs)."
    )


if __name__ == "__main__":
    main()
