"""Draw the cross-modality recording comparisons in manuscript Figure 1."""


def render_01(data_dir, output_pdf, assets_dir):
    """Combine the MEG, fMRI and EEG results displayed in main Figure 1."""
    import matplotlib.pyplot as plt

    from . import images, recording

    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(8.2, 8.7), layout="constrained")
        grid = fig.add_gridspec(3, 2, height_ratios=(1.1, 0.75, 1.15))
        recording.draw_main(fig, [grid[0, 0], grid[0, 1]], data_dir, assets_dir)
        images.draw_main(fig, [grid[1, :], grid[2, 0], grid[2, 1]], data_dir, assets_dir)
        fig.savefig(output_pdf)
        plt.close(fig)
