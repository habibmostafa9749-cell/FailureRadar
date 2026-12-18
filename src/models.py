"""Baseline, ML models, validation threshold selection, and evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class SingleSensorThresholdBaseline:
    """Simple single-sensor threshold baseline fitted on train data only."""

    sensor_name: str = ""
    direction: float = 1.0
    train_corr: float = 0.0

    def fit(self, x_df: pd.DataFrame, y: pd.Series, sensor_cols: list[str]) -> "SingleSensorThresholdBaseline":
        corrs = {
            col: float(x_df[col].corr(y))
            for col in sensor_cols
        }
        best_sensor = max(corrs, key=lambda c: abs(corrs[c]))
        self.sensor_name = best_sensor
        self.train_corr = corrs[best_sensor]
        self.direction = 1.0 if self.train_corr >= 0.0 else -1.0
        return self

    def decision_score(self, x_df: pd.DataFrame) -> np.ndarray:
        return self.direction * x_df[self.sensor_name].to_numpy(dtype=float)

    def describe_threshold(self, score_threshold: float) -> str:
        if self.direction >= 0:
            return f"{self.sensor_name} >= {score_threshold:.4f}"
        return f"{self.sensor_name} <= {-score_threshold:.4f}"


def build_logistic_regression(alpha: float = 10.0) -> Pipeline:
    """Build CPU-only Logistic Regression pipeline with train-only StandardScaler."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    alpha=alpha,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_hist_gradient_boosting() -> HistGradientBoostingClassifier:
    """Build CPU-only tree model candidate (promoted only if validation improves)."""
    return HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=30,
        random_state=42,
    )


def _count_episodes(binary_flags: np.ndarray) -> int:
    if binary_flags.size == 0:
        return 0
    padded = np.concatenate([[0], binary_flags.astype(int), [0]])
    starts = np.sum((padded[1:-1] == 1) & (padded[:-2] == 0))
    return int(starts)


def compute_warning_metrics(
    eval_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute cycle-level and engine-level early warning metrics."""
    y_true = eval_df["label"].to_numpy(dtype=int)
    y_pred = (np.asarray(scores, dtype=float) >= float(threshold)).astype(int)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    avg_precision = float(average_precision_score(y_true, scores))

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    work = eval_df[["engine_id", "cycle", "cycles_to_failure", "label"]].copy()
    work["pred"] = y_pred
    work = work.sort_values(["engine_id", "cycle"], kind="mergesort")

    n_engines = int(work["engine_id"].nunique())
    missed_engines: list[int] = []
    detected_engines: list[int] = []
    lead_times: list[float] = []
    false_alert_cycles = 0
    false_alert_episodes = 0
    engines_with_false_alert = 0

    for eid, grp in work.groupby("engine_id", sort=True):
        win = grp[grp["label"] == 1]
        pre = grp[grp["label"] == 0]

        win_alerts = win[win["pred"] == 1]
        if win_alerts.empty:
            missed_engines.append(int(eid))
        else:
            detected_engines.append(int(eid))
            # Earliest alert inside the 1-20 cycle warning window
            lead_times.append(float(win_alerts["cycles_to_failure"].iloc[0]))

        pre_flags = pre["pred"].to_numpy(dtype=int)
        n_fp = int(np.sum(pre_flags))
        false_alert_cycles += n_fp
        if n_fp > 0:
            engines_with_false_alert += 1
            false_alert_episodes += _count_episodes(pre_flags)

    median_lead_time = float(np.median(lead_times)) if lead_times else None

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "average_precision": avg_precision,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "engines_total": n_engines,
        "engines_detected": len(detected_engines),
        "engines_missed": len(missed_engines),
        "missed_engine_ids": missed_engines,
        "false_alerts_per_engine": float(false_alert_cycles / n_engines) if n_engines else 0.0,
        "false_alert_episodes_per_engine": (
            float(false_alert_episodes / n_engines) if n_engines else 0.0
        ),
        "engines_with_false_alert": engines_with_false_alert,
        "total_false_alert_cycles": false_alert_cycles,
        "median_first_alert_lead_time": median_lead_time,
    }


def select_threshold_on_validation(
    val_df: pd.DataFrame,
    scores: np.ndarray,
    is_probability: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Choose alert threshold on validation only.

    Rule: evaluate candidate thresholds, prioritize candidates with 0 missed
    validation engines (falling back to all candidates if none achieve 0 missed),
    then select the threshold maximizing cycle-level F1 (breaking ties by fewer
    false alerts per engine, then higher recall).
    """
    if is_probability:
        candidates = np.round(np.arange(0.10, 0.901, 0.025), 4)
    else:
        candidates = np.unique(np.quantile(scores, np.linspace(0.50, 0.98, 40)))

    evaluated = [compute_warning_metrics(val_df, scores, float(th)) for th in candidates]
    zero_miss = [m for m in evaluated if m["engines_missed"] == 0]
    pool = zero_miss if zero_miss else evaluated

    best = max(
        pool,
        key=lambda m: (
            round(m["f1"], 6),
            -round(m["false_alerts_per_engine"], 6),
            round(m["recall"], 6),
        ),
    )
    return float(best["threshold"]), best


def extract_holdout_examples(
    holdout_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Extract concrete detected failure, false-alarm, and missed examples if present."""
    work = holdout_df[["engine_id", "cycle", "failure_cycle", "cycles_to_failure", "label"]].copy()
    work["score"] = np.asarray(scores, dtype=float)
    work["pred"] = (work["score"] >= float(threshold)).astype(int)
    work = work.sort_values(["engine_id", "cycle"], kind="mergesort")

    detected_rows: list[dict[str, Any]] = []
    false_alarm_rows: list[dict[str, Any]] = []
    missed_rows: list[dict[str, Any]] = []

    for eid, grp in work.groupby("engine_id", sort=True):
        failure_cycle = int(grp["failure_cycle"].iloc[0])
        win = grp[grp["label"] == 1]
        pre = grp[grp["label"] == 0]

        win_alerts = win[win["pred"] == 1]
        pre_alerts = pre[pre["pred"] == 1]

        if not win_alerts.empty:
            first_alert = win_alerts.iloc[0]
            detected_rows.append(
                {
                    "engine_id": int(eid),
                    "failure_cycle": failure_cycle,
                    "first_window_alert_cycle": int(first_alert["cycle"]),
                    "lead_time_cycles": int(first_alert["cycles_to_failure"]),
                    "peak_warning_risk": float(win["score"].max()),
                    "pre_window_false_alert_cycles": int(len(pre_alerts)),
                }
            )
        else:
            missed_rows.append(
                {
                    "engine_id": int(eid),
                    "failure_cycle": failure_cycle,
                    "peak_warning_risk": float(win["score"].max()),
                }
            )

        if not pre_alerts.empty:
            first_fp = pre_alerts.iloc[0]
            peak_fp = pre_alerts.loc[pre_alerts["score"].idxmax()]
            false_alarm_rows.append(
                {
                    "engine_id": int(eid),
                    "failure_cycle": failure_cycle,
                    "first_false_alert_cycle": int(first_fp["cycle"]),
                    "cycles_to_failure_at_first_fp": int(first_fp["cycles_to_failure"]),
                    "peak_fp_cycle": int(peak_fp["cycle"]),
                    "peak_fp_risk": float(peak_fp["score"]),
                    "false_alert_cycles": int(len(pre_alerts)),
                }
            )

    # Prefer a clean detected failure example (0 false alarms if available, median-ish lead time)
    clean_detected = [r for r in detected_rows if r["pre_window_false_alert_cycles"] == 0]
    detected_pool = clean_detected if clean_detected else detected_rows
    detected_example = (
        sorted(detected_pool, key=lambda r: abs(r["lead_time_cycles"] - 15))[0]
        if detected_pool
        else None
    )

    false_alarm_example = (
        max(false_alarm_rows, key=lambda r: (r["false_alert_cycles"], r["peak_fp_risk"]))
        if false_alarm_rows
        else None
    )
    missed_example = missed_rows[0] if missed_rows else None

    return {
        "detected_failure_example": detected_example,
        "false_alarm_example": false_alarm_example,
        "missed_engine_example": missed_example,
    }
