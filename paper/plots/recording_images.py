"""Draw the cross-modality recording comparisons in manuscript Figure 1."""


def render_01(data_dir, output_pdf, assets_dir):
    """Combine the MEG, fMRI and EEG results displayed in main Figure 1."""
    import matplotlib.pyplot as plt

    from . import images, recording

    gallery = images._gallery(images._load(data_dir, "stimuli.json"), assets_dir)
    # Physical panel sizes (points) from the 180 mm manuscript figure. The
    # per-edit comparison takes less vertical space than five photographs.
    example_height = 104 if gallery else 68
    width = 510.24
    height = 320 + example_height
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(width / 72, height / 72))
        grid = fig.add_gridspec(
            3,
            1,
            left=0.007,
            right=0.995,
            top=0.995,
            bottom=0.01,
            height_ratios=(133, example_height, 174),
            hspace=0.045,
        )
        recordings = grid[0].subgridspec(1, 2, width_ratios=(300, 199), wspace=0.035)
        scores = grid[2].subgridspec(1, 2, width_ratios=(272, 225), wspace=0.05)
        recording.draw_main(fig, [recordings[0], recordings[1]], data_dir, assets_dir)
        images.draw_main(fig, [grid[1], scores[0], scores[1]], data_dir, gallery)
        fig.savefig(output_pdf)
        plt.close(fig)
