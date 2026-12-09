from types import SimpleNamespace

import numpy as np

from .word_history import _Readout


def test_summary_reports_only_the_selected_comparisons():
    split = SimpleNamespace(
        rows=[{}, {}],
        truth=np.array([0, 1]),
        subject=np.array(["p1", "p2"]),
        candidates=["red", "blue"],
        contrasts=[["P", "N"]],
    )
    readout = _Readout(split)
    scores = np.eye(2)
    readout.add([0, 1], {"N": scores, "P": 1 - scores})
    effects = readout.summary((0, 2))["effects"]
    assert list(effects) == ["P-minus-N"]
    assert effects["P-minus-N"]["top1"] == -1
