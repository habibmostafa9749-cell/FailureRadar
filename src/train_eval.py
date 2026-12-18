"""End-to-end training, validation comparison, threshold freezing, and single holdout evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data import add_warning_labels, load_fd001_dataset, split_engines
from src.features import build_causal_features, select_active_sensors
from src.models import (
    SingleSensorThresholdBaseline,
    build_hist_gradient_boosting,
    build_logistic_regression,
    compute_warning_metrics,
    extract_holdout_examples,
    select_threshold_on_validation,
)


def run_training_pipeline(
    data_dir: Path | str = "data",
    artifacts_dir: Path | str = "artifacts",
    horizon_cycles: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Train models on train split, select threshold on validation, evaluate holdout once."""
    dataset = load_fd001_dataset(data_dir)
    train_raw_all: pd.DataFrame = dataset["train_df"]  # type: ignore[assignment]
    summary: dict[str, int] = dataset["summary"]  # type: ignore[assignment]

    labeled = add_warning_labels(train_raw_all, horizon_cycles=horizon_cycles)
    splits = split_engines(
        labeled["engine_id"].unique(),
        train_count=60,
        val_count=20,
        seed=seed,
    )

    # Fit sensor selection ONLY on non-failure rows of train engines
    train_non_failure = labeled[
        (labeled["engine_id"].isin(splits["train"])) & (~labeled["is_failure_cycle"])
    ]
    active_sensors = select_active_sensors(train_non_failure, std_threshold=1e-5)

    # Build strictly causal features independently per engine
    featured_all, feature_cols = build_causal_features(labeled, active_sensors)
    modeling_df = featured_all[~featured_all["is_failure_cycle"]].reset_index(drop=True)

    train_df = modeling_df[modeling_df["engine_id"].isin(splits["train"])].reset_index(drop=True)
    val_df = modeling_df[modeling_df["engine_id"].isin(splits["val"])].reset_index(drop=True)
    holdout_df = modeling_df[modeling_df["engine_id"].isin(splits["holdout"])].reset_index(drop=True)

    x_train, y_train = train_df[feature_cols], train_df["label"]
    x_val = val_df[feature_cols]
    x_holdout = holdout_df[feature_cols]

    # 1. Simple single-sensor threshold baseline (fit on train only)
    baseline = SingleSensorThresholdBaseline().fit(x_train, y_train, active_sensors)
    val_base_scores = baseline.decision_score(x_val)
    base_threshold, base_val_metrics = select_threshold_on_validation(
        val_df, val_base_scores, is_probability=False
    )
    base_val_metrics["rule"] = baseline.describe_threshold(base_threshold)

    # 2. Logistic Regression (fit preprocessing + classifier on train only)
    lr_model = build_logistic_regression(alpha=10.0)
    lr_model.fit(x_train, y_train)
    val_lr_scores = lr_model.predict_proba(x_val)[:, 1]
    lr_threshold, lr_val_metrics = select_threshold_on_validation(
        val_df, val_lr_scores, is_probability=True
    )

    # 3. Tree model (HistGradientBoosting): evaluate on validation, add ONLY if it improves validation
    hgb_model = build_hist_gradient_boosting()
    hgb_model.fit(x_train, y_train)
    val_hgb_scores = hgb_model.predict_proba(x_val)[:, 1]
    hgb_threshold, hgb_val_metrics = select_threshold_on_validation(
        val_df, val_hgb_scores, is_probability=True
    )

    tree_improves_validation = (
        hgb_val_metrics["average_precision"] > lr_val_metrics["average_precision"]
    )

    if tree_improves_validation:
        selected_name = "HistGradientBoostingClassifier"
        selected_model = hgb_model
        frozen_threshold = hgb_threshold
        selected_val_metrics = hgb_val_metrics
    else:
        selected_name = "LogisticRegression"
        selected_model = lr_model
        frozen_threshold = lr_threshold
        selected_val_metrics = lr_val_metrics

    # Single untouched holdout evaluation using frozen model and frozen threshold
    holdout_scores = selected_model.predict_proba(x_holdout)[:, 1]
    holdout_metrics = compute_warning_metrics(holdout_df, holdout_scores, frozen_threshold)
    holdout_examples = extract_holdout_examples(holdout_df, holdout_scores, frozen_threshold)

    # Also compute baseline and LR on holdout strictly for comparison reporting (without tuning)
    holdout_base_scores = baseline.decision_score(x_holdout)
    holdout_base_metrics = compute_warning_metrics(holdout_df, holdout_base_scores, base_threshold)
    holdout_base_metrics["rule"] = baseline.describe_threshold(base_threshold)

    holdout_lr_scores = lr_model.predict_proba(x_holdout)[:, 1]
    holdout_lr_metrics = compute_warning_metrics(holdout_df, holdout_lr_scores, lr_threshold)

    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)

    bundle = {
        "selected_model_name": selected_name,
        "selected_model": selected_model,
        "logistic_regression": lr_model,
        "baseline": baseline,
        "frozen_threshold": frozen_threshold,
        "active_sensors": active_sensors,
        "feature_cols": feature_cols,
        "horizon_cycles": horizon_cycles,
        "splits": splits,
    }
    joblib.dump(bundle, artifacts_path / "model_bundle.joblib")

    report = {
        "dataset_summary": summary,
        "label_definition": {
            "positive_horizon_cycles": horizon_cycles,
            "failure_cycle_excluded_from_train_and_eval": True,
            "false_alert_definition": (
                "Cycles with cycles_to_failure > 20 where risk_score >= frozen_threshold, "
                "reported as total pre-window alert cycles divided by number of engines in the split."
            ),
            "lead_time_definition": (
                "Among engines with >= 1 alert inside the 1-20 cycle warning window, "
                "median of (failure_cycle - first_window_alert_cycle)."
            ),
        },
        "engine_split": {
            "train_count": len(splits["train"]),
            "val_count": len(splits["val"]),
            "holdout_count": len(splits["holdout"]),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "holdout_rows": int(len(holdout_df)),
            "train_engines": splits["train"],
            "val_engines": splits["val"],
            "holdout_engines": splits["holdout"],
        },
        "active_sensors": active_sensors,
        "n_features": len(feature_cols),
        "tree_added_based_on_validation": tree_improves_validation,
        "validation_comparison": {
            "baseline_single_sensor": base_val_metrics,
            "logistic_regression": lr_val_metrics,
            "hist_gradient_boosting": hgb_val_metrics,
        },
        "selected_model_name": selected_name,
        "frozen_threshold": frozen_threshold,
        "selected_validation_metrics": selected_val_metrics,
        "holdout_evaluation": {
            "selected_model": holdout_metrics,
            "baseline_single_sensor_frozen": holdout_base_metrics,
            "logistic_regression_frozen": holdout_lr_metrics,
            "examples": holdout_examples,
        },
    }

    with (artifacts_path / "evaluation_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report


if __name__ == "__main__":
    result = run_training_pipeline()
    print(json.dumps(result, indent=2))
