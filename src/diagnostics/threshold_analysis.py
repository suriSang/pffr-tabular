"""
Threshold / operating-point analysis.

The paper suites select the balanced-accuracy optimum from development
out-of-fold predictions and evaluate it alongside the fixed 0.50 threshold.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thr: float,
) -> Dict[str, Any]:
    """Compute binary classification metrics at a fixed threshold."""
    y_pred = (y_proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = precision_score(y_true, y_pred, zero_division=0)
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    ba = (
        (sensitivity + specificity) / 2.0
        if not (np.isnan(sensitivity) or np.isnan(specificity))
        else np.nan
    )
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    youden_j = (
        sensitivity + specificity - 1
        if not (np.isnan(sensitivity) or np.isnan(specificity))
        else np.nan
    )

    return {
        "threshold": float(thr),
        "n_positive_pred": int(y_pred.sum()),
        "accuracy": float(acc),
        "balanced_accuracy": float(ba) if not np.isnan(ba) else None,
        "sensitivity": float(sensitivity) if not np.isnan(sensitivity) else None,
        "specificity": float(specificity) if not np.isnan(specificity) else None,
        "ppv": float(ppv),
        "npv": float(npv) if not np.isnan(npv) else None,
        "f1": float(f1),
        "youden_j": float(youden_j) if not np.isnan(youden_j) else None,
    }


def sweep_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Sequence[float],
) -> pd.DataFrame:
    """Evaluate a threshold grid."""
    records = [
        compute_metrics_at_threshold(y_true, y_proba, thr)
        for thr in thresholds
    ]
    return pd.DataFrame.from_records(records)


def find_operating_points(
    df_selection: pd.DataFrame,
    default_threshold: float = 0.5,
) -> Dict[str, Dict[str, Any]]:
    """Return the public operating points: default and BA-optimal."""
    default_idx = (df_selection["threshold"] - default_threshold).abs().idxmin()
    default_row = df_selection.loc[default_idx].to_dict()

    ba_series = df_selection["balanced_accuracy"].fillna(-np.inf)
    ba_idx = ba_series.idxmax()
    ba_row = df_selection.loc[ba_idx].to_dict()

    return {
        "default": default_row,
        "ba_optimal": ba_row,
    }


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _clean_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _to_jsonable(v) for k, v in record.items()}


def generate_threshold_grid(th_cfg: Dict[str, Any]) -> np.ndarray:
    thresholds = th_cfg.get("thresholds", "auto")
    if isinstance(thresholds, (list, tuple)):
        return np.asarray(thresholds, dtype=float)

    grid_cfg = th_cfg.get("auto_grid", {}) or {}
    start = float(grid_cfg.get("min", 0.0))
    stop = float(grid_cfg.get("max", 1.0))
    step = float(grid_cfg.get("step", 0.01))
    return np.round(np.arange(start, stop + step / 2.0, step), 6)


def run_threshold_analysis(
    preds_df_test: pd.DataFrame,
    output_dir: Path,
    th_cfg: Optional[Dict[str, Any]] = None,
    y_true_col: str = "y_true",
    y_proba_col: str = "pf_proba",
    preds_df_oof: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Run threshold analysis using OOF predictions for selection when available.
    """
    th_cfg = th_cfg or {}
    output_dir = Path(output_dir)
    diag_dir = output_dir / "diagnostics" / "threshold_analysis"
    diag_dir.mkdir(parents=True, exist_ok=True)

    for col in (y_true_col, y_proba_col):
        if col not in preds_df_test.columns:
            return {
                "status": "skipped",
                "reason": f"missing required test column: {col}",
                "summary": {},
            }

    valid_oof = (
        preds_df_oof is not None
        and not preds_df_oof.empty
        and {y_true_col, y_proba_col}.issubset(preds_df_oof.columns)
    )
    if th_cfg.get("require_oof", False) and not valid_oof:
        raise ValueError("Development OOF predictions are required for threshold selection.")
    selection_df = preds_df_oof if valid_oof else preds_df_test

    thresholds = generate_threshold_grid(th_cfg)
    default_threshold = float(th_cfg.get("default_threshold", 0.5))

    df_selection = sweep_thresholds(
        selection_df[y_true_col].to_numpy(),
        selection_df[y_proba_col].to_numpy(),
        thresholds,
    )
    df_test = sweep_thresholds(
        preds_df_test[y_true_col].to_numpy(),
        preds_df_test[y_proba_col].to_numpy(),
        thresholds,
    )

    operating_points = find_operating_points(df_selection, default_threshold)
    test_at_operating_points = {
        name: compute_metrics_at_threshold(
            preds_df_test[y_true_col].to_numpy(),
            preds_df_test[y_proba_col].to_numpy(),
            float(row["threshold"]),
        )
        for name, row in operating_points.items()
    }

    df_selection.to_csv(diag_dir / "threshold_sweep_selection.csv", index=False, encoding="utf-8-sig")
    df_test.to_csv(diag_dir / "threshold_sweep_test.csv", index=False, encoding="utf-8-sig")

    summary = {
        "selection_source": "oof" if valid_oof else "test",
        "n_samples_selection": len(selection_df),
        "n_samples_test": len(preds_df_test),
        "operating_points": {
            name: _clean_record(row)
            for name, row in operating_points.items()
        },
        "test_at_operating_points": {
            name: _clean_record(row)
            for name, row in test_at_operating_points.items()
        },
    }

    with open(diag_dir / "threshold_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return {
        "status": "success",
        "summary": summary,
        "files": [
            "threshold_sweep_selection.csv",
            "threshold_sweep_test.csv",
            "threshold_summary.json",
        ],
    }

