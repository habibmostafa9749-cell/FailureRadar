"""Tests for C-MAPSS FD001 parsing and warning-window labeling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data import (
    CMAPSS_COLUMNS,
    add_warning_labels,
    load_fd001_dataset,
    parse_rul_file,
    parse_trajectory_file,
)


def test_parse_synthetic_trajectory_file(tmp_path: Path) -> None:
    rows = []
    for cycle in range(1, 26):
        vals = [1, cycle, 0.0, 0.0, 100.0] + [float(i + cycle * 0.1) for i in range(1, 22)]
        rows.append(" ".join(str(v) for v in vals))
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    df = parse_trajectory_file(sample_file)
    assert list(df.columns) == CMAPSS_COLUMNS
    assert len(df) == 25
    assert df["engine_id"].nunique() == 1
    assert df["cycle"].tolist() == list(range(1, 26))


def test_add_warning_labels_horizon_and_failure_exclusion() -> None:
    df = pd.DataFrame(
        {
            "engine_id": [1] * 25 + [2] * 30,
            "cycle": list(range(1, 26)) + list(range(1, 31)),
        }
    )
    labeled = add_warning_labels(df, horizon_cycles=20)

    e1 = labeled[labeled["engine_id"] == 1]
    assert int(e1.loc[e1["cycle"] == 25, "is_failure_cycle"].iloc[0]) == 1
    assert int(e1.loc[e1["cycle"] == 25, "label"].iloc[0]) == 0
    assert int(e1.loc[e1["cycle"] == 24, "label"].iloc[0]) == 1
    assert int(e1.loc[e1["cycle"] == 5, "label"].iloc[0]) == 1
    assert int(e1.loc[e1["cycle"] == 4, "label"].iloc[0]) == 0

    non_failure = labeled[~labeled["is_failure_cycle"]]
    assert (non_failure["cycles_to_failure"] >= 1).all()


@pytest.mark.skipif(
    not Path("data/train_FD001.txt").is_file(),
    reason="Local FD001 files not present",
)
def test_verified_fd001_counts() -> None:
    data = load_fd001_dataset("data")
    summary = data["summary"]
    assert summary["train_rows"] == 20631
    assert summary["train_engines"] == 100
    assert summary["test_rows"] == 13096
    assert summary["test_engines"] == 100
    assert summary["rul_rows"] == 100

    rul_df = parse_rul_file("data/RUL_FD001.txt")
    assert len(rul_df) == 100
    assert rul_df["engine_id"].min() == 1
    assert rul_df["engine_id"].max() == 100
