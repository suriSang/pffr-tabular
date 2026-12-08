"""
Robustness Summary Generator

Suite-level robustness summary for multi-seed experiments.
Aggregates per-experiment metrics across different random seeds.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
from ..utils.logger import get_logger
from .experiment_id_utils import parse_experiment_id, extract_axes_from_base_id


# ============================================================================
# Constants
# ============================================================================

# Core metrics (always present in pf_metrics.csv)
CORE_METRICS = ['balanced_accuracy', 'roc_auc', 'pr_auc', 'f1', 'accuracy']

# Optional metrics (may be present if diagnostics ran)
OPTIONAL_METRICS = ['brier', 'precision', 'recall']


# ============================================================================
# Helper Functions
# ============================================================================

def parse_experiment_metadata(experiment_id: str) -> Dict[str, Optional[str]]:
    """
    Parse experiment_id to extract axes_group, feature_set, target_set, model_set.

    Uses common parser from experiment_id_utils.

    Args:
        experiment_id: Full experiment ID

    Returns:
        Dict with keys: axes_group, feature_set, target_set, model_set
    """
    parts = parse_experiment_id(experiment_id)
    # Use canonical_id (seed removed) for axes extraction
    return extract_axes_from_base_id(parts.canonical_id)


def load_experiment_metrics(exp_dir: Path) -> Optional[Dict[str, Any]]:
    """
    Load metrics from an experiment directory.

    Tries to load from:
    1. pf_metrics.csv (primary)
    2. experiment_summary.json (fallback for additional metrics like brier)

    Args:
        exp_dir: Path to experiment directory

    Returns:
        Dict with metric values, or None if no metrics found
    """
    metrics = {}

    # 1. Load from pf_metrics.csv
    pf_metrics_path = exp_dir / 'pf_metrics.csv'
    if pf_metrics_path.exists():
        try:
            df = pd.read_csv(pf_metrics_path)
            if len(df) > 0:
                row = df.iloc[0]
                for col in df.columns:
                    if col in CORE_METRICS + OPTIONAL_METRICS:
                        val = row[col]
                        if pd.notna(val):
                            metrics[col] = float(val)
        except Exception:
            pass

    # 2. Try to get brier/ece from diagnostics_summary.json if not in pf_metrics
    if 'brier' not in metrics:
        diag_summary_path = exp_dir / 'diagnostics_summary.json'
        if diag_summary_path.exists():
            try:
                import json
                with open(diag_summary_path, 'r', encoding='utf-8') as f:
                    diag_summary = json.load(f)
                cal = diag_summary.get('summary', {}).get('calibration', {})
                if cal:
                    if 'brier' in cal and cal['brier'] is not None:
                        metrics['brier'] = float(cal['brier'])
            except Exception:
                pass

    return metrics if metrics else None


def compute_aggregate_stats(values: List[float]) -> Dict[str, float]:
    """
    Compute mean, std, min, max for a list of values.

    Args:
        values: List of numeric values

    Returns:
        Dict with mean, std, min, max
    """
    arr = np.array(values)
    return {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
    }


# ============================================================================
# Main Function
# ============================================================================

def build_suite_robustness_summary(suite_dir: Path) -> Optional[Path]:
    """
    Build robustness summary CSV from all experiment directories in suite.

    Scans suite_dir for experiment folders, extracts seed from folder names,
    groups by canonical_id (seed-stripped), and computes aggregate statistics.

    Args:
        suite_dir: Path to suite output directory

    Returns:
        Path to generated CSV, or None if no valid experiments found
    """
    logger = get_logger("RobustnessSummary")
    suite_dir = Path(suite_dir)

    logger.info(f"Building robustness summary for: {suite_dir}")

    # ========================================================================
    # 1. Scan experiment directories
    # ========================================================================
    per_seed_rows: List[Dict[str, Any]] = []

    for exp_dir in sorted(suite_dir.iterdir()):
        if not exp_dir.is_dir():
            continue

        # Skip non-experiment directories
        if exp_dir.name.startswith(('.', '_')) or exp_dir.name in ('figures', 'diagnostics'):
            continue

        experiment_id = exp_dir.name
        id_parts = parse_experiment_id(experiment_id)

        # Load metrics
        metrics = load_experiment_metrics(exp_dir)
        if metrics is None:
            logger.warning(f"  No metrics found for: {experiment_id}")
            continue

        # Parse metadata
        metadata = parse_experiment_metadata(experiment_id)

        # Build row
        row = {
            'experiment_id': experiment_id,
            'canonical_id': id_parts.canonical_id,
            'seed': id_parts.seed,
            'axes_group': metadata['axes_group'],
            'feature_set': metadata['feature_set'],
            'target_set': metadata['target_set'],
            'model_set': metadata['model_set'],
        }
        row.update(metrics)
        per_seed_rows.append(row)

    if not per_seed_rows:
        logger.warning("No valid experiments found for robustness summary")
        return None

    df_per_seed = pd.DataFrame(per_seed_rows)
    logger.info(f"  Found {len(df_per_seed)} experiment results")

    # ========================================================================
    # 2. Aggregate by canonical_id
    # ========================================================================
    aggregate_rows: List[Dict[str, Any]] = []

    for canonical_id, group in df_per_seed.groupby('canonical_id'):
        n_seeds = len(group)

        # Get first row for metadata (same for all seeds)
        first = group.iloc[0]

        agg_row = {
            'canonical_id': canonical_id,
            'axes_group': first.get('axes_group'),
            'feature_set': first.get('feature_set'),
            'target_set': first.get('target_set'),
            'model_set': first.get('model_set'),
            'n_seeds': n_seeds,
            'seeds': sorted([s for s in group['seed'].tolist() if s is not None]),
        }

        # Compute aggregate stats for each metric
        for metric in CORE_METRICS + OPTIONAL_METRICS:
            if metric in group.columns:
                values = group[metric].dropna().tolist()
                if values:
                    stats = compute_aggregate_stats(values)
                    # Use short prefix for column names
                    prefix = {
                        'balanced_accuracy': 'ba',
                        'roc_auc': 'roc_auc',
                        'pr_auc': 'pr_auc',
                        'f1': 'f1',
                        'accuracy': 'acc',
                        'brier': 'brier',
                        'precision': 'prec',
                        'recall': 'recall',
                    }.get(metric, metric)

                    agg_row[f'{prefix}_mean'] = stats['mean']
                    agg_row[f'{prefix}_std'] = stats['std']
                    agg_row[f'{prefix}_min'] = stats['min']
                    agg_row[f'{prefix}_max'] = stats['max']

        aggregate_rows.append(agg_row)

    df_agg = pd.DataFrame(aggregate_rows)

    # ========================================================================
    # 3. Save CSV
    # ========================================================================
    output_path = suite_dir / 'suite_robustness_summary.csv'

    # Order columns
    col_order = [
        'canonical_id', 'axes_group', 'feature_set', 'target_set', 'model_set',
        'n_seeds', 'seeds',
    ]
    # Add metric columns in order
    for prefix in ['ba', 'roc_auc', 'pr_auc', 'f1', 'acc', 'brier', 'prec', 'recall']:
        for suffix in ['mean', 'std', 'min', 'max']:
            col = f'{prefix}_{suffix}'
            if col in df_agg.columns:
                col_order.append(col)

    # Only include columns that exist
    col_order = [c for c in col_order if c in df_agg.columns]
    df_agg = df_agg[col_order]

    df_agg.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"  Saved robustness summary: {output_path}")
    logger.info(f"  Configurations: {len(df_agg)}, Total experiments: {len(df_per_seed)}")

    return output_path

