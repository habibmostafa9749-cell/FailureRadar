"""Tests for zero whole-engine split overlap and strict feature causality."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import add_warning_labels, parse_trajectory_file, split_engines
from src.features import (
    FORBIDDEN_INPUT_COLUMNS,
    build_causal_features,
    select_active_sensors,
)


def test_whole_engine_split_has_no_overlap() -> None:
    splits = split_engines(np.arange(1, 101), train_count=60, val_count=20, seed=42)
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    holdout_set = set(splits["holdout"])

    assert len(train_set) == 60
    assert len(val_set) == 20
    assert len(holdout_set) == 20
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(holdout_set)
    assert val_set.isdisjoint(holdout_set)
    assert train_set | val_set | holdout_set == set(range(1, 101))


def test_saved_evaluation_split_has_no_overlap() -> None:
    report_path = Path("artifacts/evaluation_report.json")
    if not report_path.is_file():
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    sp = report["engine_split"]
    tr, va, ho = set(sp["train_engines"]), set(sp["val_engines"]), set(sp["holdout_engines"])
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(ho)
    assert va.isdisjoint(ho)
    assert len(tr) + len(va) + len(ho) == 100


def test_features_exclude_forbidden_columns_and_use_no_future_data() -> None:
    df = parse_trajectory_file("data/train_FD001.txt")
    # Pick one engine and verify prefix-truncation & future-perturbation invariance
    eng_df = df[df["engine_id"] == 42].copy().reset_index(drop=True)
    labeled_full = add_warning_labels(eng_df, horizon_cycles=20)
    active_sensors = select_active_sensors(labeled_full)

    full_feat, feat_cols = build_causal_features(labeled_full, active_sensors)
    assert not any(col in FORBIDDEN_INPUT_COLUMNS for col in feat_cols)
    assert "engine_id" not in feat_cols
    assert "cycle" not in feat_cols
    assert "cycles_to_failure" not in feat_cols
    assert "failure_cycle" not in feat_cols

    for cutoff in (1, 5, 15, 50, 120):
        truncated = eng_df[eng_df["cycle"] <= cutoff].copy()
        trunc_feat, _ = build_causal_features(truncated, active_sensors)
        full_prefix = full_feat[full_feat["cycle"] <= cutoff][feat_cols].to_numpy()
        trunc_vals = trunc_feat[feat_cols].to_numpy()
        np.testing.assert_allclose(full_prefix, trunc_vals, rtol=0.0, atol=0.0)

        # Future perturbation check: alter all cycles > cutoff drastically
        perturbed = eng_df.copy()
        future_mask = perturbed["cycle"] > cutoff
        for sensor in active_sensors:
            perturbed.loc[future_mask, sensor] = perturbed.loc[future_mask, sensor] + 5000.0
        pert_feat, _ = build_causal_features(perturbed, active_sensors)
        pert_prefix = pert_feat[pert_feat["cycle"] <= cutoff][feat_cols].to_numpy()
        np.testing.assert_allclose(full_prefix, pert_prefix, rtol=0.0, atol=0.0)
