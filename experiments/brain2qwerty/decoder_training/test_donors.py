"""Mismatched controls use the configured pairings and retain the eligible support."""

import csv

import pytest

from .decoding import donor_map


def test_donors_are_a_permutation_within_recording_and_key_count(tmp_path):
    rows = [
        {"sentence_uid": uid, "participant": "S1", "session": "1", "key_count": count}
        for uid, count in [("first", 4), ("second", 4), ("third", 4), ("singleton", 7)]
    ]
    path = tmp_path / "donors.csv"

    def write(donors):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sentence_uid", "donor_uid"])
            writer.writerows(
                (row["sentence_uid"], donor) for row, donor in zip(rows, donors)
            )

    write(["third", "first", "second", ""])
    assert donor_map(rows, path) == (
        {"first": "third", "second": "first", "third": "second"},
        ["singleton"],
    )
    write(["second", "first", "second", ""])
    with pytest.raises(ValueError, match="used exactly once"):
        donor_map(rows, path)
    write(["singleton", "first", "second", ""])
    with pytest.raises(ValueError, match="stratum"):
        donor_map(rows, path)
