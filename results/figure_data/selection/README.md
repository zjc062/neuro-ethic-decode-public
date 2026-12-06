# Image retrieval after applying a confidence cutoff (S13 and S14)

[retention.csv](retention.csv) contains 56 saved operating points for the THINGS-EEG2 retrieval experiment. Each row describes one calibration quantile, one CBraMod initialization and one repeat count across 10 participants. The source is `analyses/paper_evidence/reliability/summary.json`, field `risk_coverage.curve_points`, from the manuscript archive (SHA-256 `72936eb0e0c5a0df0ee73ae18b5c65955ed82039e3504decc9918d0fbf8d37aa`). The CSV retains the counts, denominators and full-precision rates used by the two plots.

- **S13** uses the four rows at calibration quantile 0.95. The filled bars divide correct and incorrect retained counts by all target-present test trials. The outlined bars divide the retained count by all target-absent trials. The four count rows also match `figures.cbramod_retention.conditions` in the archived `analysis/figure_revision_evidence.json` (SHA-256 `28efa8b1f487f6f45f53ac6167cf9266a8e763663df6ffde53894ebcff38a80d`).
- **S14** uses all 14 cutoffs for each combination of repeat count and initialization. The horizontal axis uses the equal-participant mean of the retained fraction (`mean_present_coverage`, archived as `equal_participant_mean.present_coverage`). The vertical axis uses the pooled fraction of retained predictions that were incorrect (`pooled_present_error_given_acceptance`). The diamond marks the preset 95th-percentile cutoff.

Both figures display percentages. The stored rates are fractions. [Plotting code](../../../paper/plots/selection.py)
