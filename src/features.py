"""Strictly causal rolling feature engineering fitted on training engines only."""

from __future__ import annotations

import pandas as pd

SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
ROLLING_WINDOWS = (5, 15)

FORBIDDEN_INPUT_COLUMNS = {
    "engine_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    "failure_cycle",
    "cycles_to_failure",
    "is_failure_cycle",
    "label",
}


def select_active_sensors(
    train_df: pd.DataFrame,
    std_threshold: float = 1e-5,
) -> list[str]:
    """Identify non-constant sensors using training-split rows only."""
    return [
        col
        for col in SENSOR_COLUMNS
        if col in train_df.columns and float(train_df[col].std()) > std_threshold
    ]


def build_causal_features(
    df: pd.DataFrame,
    active_sensors: list[str],
    windows: tuple[int, ...] = ROLLING_WINDOWS,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute current sensor values and strictly causal per-engine rolling statistics.

    Every feature at cycle t depends exclusively on readings from cycles <= t of
    the same engine (`rolling(..., center=False, min_periods=1)`). No engine ID,
    cycle index, remaining life, or final cycle is included in `feature_cols`.
    """
    ordered = df.sort_values(["engine_id", "cycle"], kind="mergesort").reset_index(drop=True)
    grouped = ordered.groupby("engine_id", sort=False, group_keys=False)

    feature_blocks: dict[str, pd.Series] = {}
    feature_cols: list[str] = []

    for sensor in active_sensors:
        feature_blocks[sensor] = ordered[sensor].astype(float)
        feature_cols.append(sensor)

        for window in windows:
            rm_col = f"{sensor}_rm{window}"
            rs_col = f"{sensor}_rs{window}"
            rm = grouped[sensor].transform(
                lambda s, w=window: s.rolling(window=w, min_periods=1, center=False).mean()
            )
            rs = (
                grouped[sensor]
                .transform(
                    lambda s, w=window: s.rolling(window=w, min_periods=1, center=False).std()
                )
                .fillna(0.0)
            )
            feature_blocks[rm_col] = rm.astype(float)
            feature_blocks[rs_col] = rs.astype(float)
            feature_cols.extend([rm_col, rs_col])

        long_window = max(windows)
        delta_col = f"{sensor}_delta{long_window}"
        feature_blocks[delta_col] = (
            feature_blocks[sensor] - feature_blocks[f"{sensor}_rm{long_window}"]
        ).astype(float)
        feature_cols.append(delta_col)

    if any(col in FORBIDDEN_INPUT_COLUMNS for col in feature_cols):
        raise AssertionError("Forbidden column leaked into model features")

    features_df = pd.DataFrame(feature_blocks, index=ordered.index)
    meta_cols = [
        c
        for c in ("engine_id", "cycle", "failure_cycle", "cycles_to_failure", "is_failure_cycle", "label")
        if c in ordered.columns
    ]
    combined = pd.concat([ordered[meta_cols], features_df], axis=1)
    return combined, feature_cols
