from pathlib import Path

import pandas as pd
import pytest

from .profiles import _probe_rows


def test_profile_rows_follow_selected_events_and_exclude_held_out_data(tmp_path: Path):
    trials = tmp_path / "trials.csv"
    trials.write_text(
        "subject,session,onset_sample,parity,throughput\n1,2,100,1,0\n1,1,100,1,1\n"
    )
    records = pd.DataFrame(
        {
            "subject": [1, 1, 1],
            "session": [2, 1, 2],
            "onset_sample": [100, 100, 100],
            "split": ["test", "train", "train"],
            "epoch_row": [0, 1, 2],
            "fit_eligible": [False, True, False],
            "used_development": [False, False, True],
        }
    )
    assert _probe_rows(records, False, trials).tolist() == [1, 2]
    assert _probe_rows(records, True, trials).tolist() == [1]
    records.loc[2, "used_development"] = False
    with pytest.raises(ValueError, match="present and eligible"):
        _probe_rows(records, False, trials)
