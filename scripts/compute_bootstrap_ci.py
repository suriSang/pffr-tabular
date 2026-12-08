"""Report test-set performance, percentile bootstrap CIs, and calibration.

For the paper, supply the development OOF predictions. The script selects the
BA-optimal threshold there and holds it and 0.50 fixed during test resampling.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diagnostics.threshold_analysis import (
    find_operating_points,
    generate_threshold_grid,
    sweep_thresholds,
)


def _safe_metric(fn, *args, **kwargs) -> float:
    """Return metric value as float, or NaN if the metric is undefined for the sample."""
    try:
        return float(fn(*args, **kwargs))
    except Exception:
        return float("nan")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute the standard binary-classification metric set as floats."""
    metrics = {
        "balanced_accuracy": _safe_metric(balanced_accuracy_score, y_true, y_pred),
        "accuracy": _safe_metric(accuracy_score, y_true, y_pred),
        "f1": _safe_metric(f1_score, y_true, y_pred, zero_division=0),
        "precision": _safe_metric(precision_score, y_true, y_pred, zero_division=0),
        "recall": _safe_metric(recall_score, y_true, y_pred, zero_division=0),
    }
    tn, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["specificity"] = float(tn / (tn + fp)) if tn + fp else float("nan")
    metrics["npv"] = float(tn / (tn + fn)) if tn + fn else float("nan")
    if y_proba is not None:
        metrics["roc_auc"] = _safe_metric(roc_auc_score, y_true, y_proba)
        metrics["pr_auc"] = _safe_metric(average_precision_score, y_true, y_proba)
    return metrics


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compute bootstrap percentile confidence intervals for each metric.

    Strategy:
        With-replacement resampling of (y_true, y_pred, y_proba) triplets at
        the sample level, recomputing all metrics on each bootstrap replicate.
        Replicates that produce undefined metric values (e.g., a resample with
        only one class for ROC-AUC) are filtered before quantile computation.

    Args:
        y_true: Ground-truth binary labels, shape (n,).
        y_pred: Hard predicted labels, shape (n,).
        y_proba: Predicted positive-class probabilities, shape (n,) or None.
        n_bootstrap: Number of bootstrap resamples.
        alpha: Two-sided alpha; ``alpha=0.05`` yields a 95% CI.
        random_state: Seed for the bootstrap RNG.

    Returns:
        Long-format DataFrame with columns:
        ``metric, point_estimate, bootstrap_mean, ci_lower, ci_upper,
        ci_level, n_bootstrap, n_finite_replicates``.
    """
    if not 0 < alpha < 1 or n_bootstrap < 1 or not len(y_true):
        raise ValueError("A nonempty sample, positive resample count, and 0 < alpha < 1 are required.")
    rng = np.random.default_rng(random_state)
    n = len(y_true)

    point = compute_metrics(y_true, y_pred, y_proba)

    distributions: Dict[str, List[float]] = {m: [] for m in point}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        ypr = y_proba[idx] if y_proba is not None else None
        replicate = compute_metrics(yt, yp, ypr)
        for m, v in replicate.items():
            distributions[m].append(v)

    lower_q = alpha / 2.0
    upper_q = 1.0 - alpha / 2.0

    rows = []
    for metric, vals in distributions.items():
        arr = np.asarray(vals, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            ci_lower = float("nan")
            ci_upper = float("nan")
            mean = float("nan")
        else:
            ci_lower = float(np.quantile(finite, lower_q))
            ci_upper = float(np.quantile(finite, upper_q))
            mean = float(np.mean(finite))
        rows.append({
            "metric": metric,
            "point_estimate": point[metric],
            "bootstrap_mean": mean,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "ci_level": 1.0 - alpha,
            "n_bootstrap": n_bootstrap,
            "n_finite_replicates": int(finite.size),
        })
    return pd.DataFrame(rows)


_PROBABILITY_COLUMNS = (
    "y_proba", "pf_proba", "y_prob", "pf_proba_stage3", "pf_proba_chain_or",
)
_PREDICTION_COLUMNS = ("y_pred", "pf_pred_stage3", "pf_pred_logic")


def read_labels(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        raise ValueError(f"Label column {column!r} is missing.")
    labels = frame[column].to_numpy(dtype=float)
    if not labels.size or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{column} must contain binary labels (0 and 1).")
    return labels.astype(int)


def read_probabilities(frame: pd.DataFrame, column: Optional[str]) -> Optional[np.ndarray]:
    if column is None:
        column = next((name for name in _PROBABILITY_COLUMNS if name in frame), None)
    if column is None:
        return None
    if column not in frame.columns:
        raise ValueError(f"Probability column {column!r} is missing.")
    probabilities = frame[column].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities must be finite and lie in [0, 1].")
    return probabilities


def calibration_coefficients(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """Fit the intercept and slope jointly on the logit of predicted probability."""
    if len(np.unique(labels)) < 2:
        raise ValueError("Calibration requires both outcome classes.")
    epsilon = np.finfo(float).eps
    probabilities = np.clip(probabilities, epsilon, 1.0 - epsilon)
    logits = np.log(probabilities / (1.0 - probabilities)).reshape(-1, 1)
    if np.ptp(logits) == 0:
        raise ValueError("Calibration slope is undefined for constant predictions.")
    model = LogisticRegression(C=np.inf, max_iter=2000, tol=1e-12)
    model.fit(logits, labels)
    return {
        "n_test": len(labels),
        "calibration_intercept": float(model.intercept_[0]),
        "calibration_slope": float(model.coef_[0, 0]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Held-out predictions CSV.")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV for the bootstrap table.")
    parser.add_argument("--y-true-col", default="y_true")
    parser.add_argument("--y-proba-col", help="Override the test probability column.")
    operating_points = parser.add_mutually_exclusive_group()
    operating_points.add_argument("--oof-predictions", type=Path, help="Development OOF predictions for BA selection.")
    operating_points.add_argument("--threshold", type=float, action="append", help="Fixed cutoff. May be repeated.")
    operating_points.add_argument("--y-pred-col", help="Use the specified stored hard predictions.")
    parser.add_argument("--oof-proba-col", help="Override the OOF probability column.")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-output", type=Path, help="Optional JSON for the calibration coefficients.")
    args = parser.parse_args()

    inputs = {path.resolve() for path in (args.predictions, args.oof_predictions) if path is not None}
    outputs = [path.resolve() for path in (args.output, args.calibration_output) if path is not None]
    if inputs.intersection(outputs) or len(outputs) != len(set(outputs)):
        parser.error("Outputs must be distinct from each other and from prediction inputs.")

    try:
        test = pd.read_csv(args.predictions)
        labels = read_labels(test, args.y_true_col)
        probabilities = read_probabilities(test, args.y_proba_col)
        if args.oof_predictions or args.threshold or args.calibration_output:
            if probabilities is None:
                raise ValueError("Test probabilities are required for cutoffs and calibration.")

        calibration = None
        if args.calibration_output:
            calibration = calibration_coefficients(labels, probabilities)

        if args.oof_predictions:
            if args.oof_predictions.resolve() == args.predictions.resolve():
                raise ValueError("Use separate test and development OOF files.")
            oof = pd.read_csv(args.oof_predictions)
            oof_labels = read_labels(oof, args.y_true_col)
            oof_probabilities = read_probabilities(oof, args.oof_proba_col)
            if oof_probabilities is None or len(np.unique(oof_labels)) < 2:
                raise ValueError("OOF threshold selection requires probabilities and both outcome classes.")
            selection = sweep_thresholds(oof_labels, oof_probabilities, generate_threshold_grid({}))
            cuts = [(name, point["threshold"]) for name, point in find_operating_points(selection).items()]
        elif args.threshold:
            if not all(0.0 <= value <= 1.0 for value in args.threshold):
                raise ValueError("Thresholds must lie in [0, 1].")
            cuts = [("fixed", cutoff) for cutoff in args.threshold]
        elif probabilities is not None and not args.y_pred_col:
            cuts = [("default", 0.5)]
        else:
            name = args.y_pred_col or next((c for c in _PREDICTION_COLUMNS if c in test), "y_pred")
            stored_predictions = read_labels(test, name)
            cuts = [("stored_predictions", None)]

        tables = []
        for name, threshold in cuts:
            predictions = stored_predictions if threshold is None else (probabilities >= threshold).astype(int)
            table = bootstrap_ci(
                labels, predictions, probabilities,
                n_bootstrap=args.n_bootstrap, alpha=args.alpha, random_state=args.seed,
            )
            table.insert(0, "threshold", threshold)
            table.insert(0, "operating_point", name)
            tables.append(table)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    result = pd.concat(tables, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    if args.calibration_output:
        args.calibration_output.parent.mkdir(parents=True, exist_ok=True)
        args.calibration_output.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(result)} metric rows from {len(labels)} test records to {args.output}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
