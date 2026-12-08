"""
Ablation Summary Generator

Suite-level ablation summary comparing baseline vs ablation experiments.
Calculates delta metrics between baseline and each ablation variant.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List
from ..utils.logger import get_logger
from .experiment_id_utils import parse_experiment_id, extract_axes_from_base_id


# ============================================================================
# Constants
# ============================================================================

# Core metrics for delta calculation
CORE_METRICS = ['balanced_accuracy', 'roc_auc', 'pr_auc', 'f1', 'accuracy']

# Metric short prefixes for column naming
METRIC_PREFIXES = {
    'balanced_accuracy': 'ba',
    'roc_auc': 'roc_auc',
    'pr_auc': 'pr_auc',
    'f1': 'f1',
    'accuracy': 'acc',
}


# ============================================================================
# Helper Functions
# ============================================================================

def load_experiment_metrics(exp_dir: Path) -> Optional[Dict[str, Any]]:
    """
    Load metrics from an experiment directory.

    Args:
        exp_dir: Path to experiment directory

    Returns:
        Dict with metric values, or None if no metrics found
    """
    metrics = {}

    pf_metrics_path = exp_dir / 'pf_metrics.csv'
    if pf_metrics_path.exists():
        try:
            df = pd.read_csv(pf_metrics_path)
            if len(df) > 0:
                row = df.iloc[0]
                for col in df.columns:
                    if col in CORE_METRICS:
                        val = row[col]
                        if pd.notna(val):
                            metrics[col] = float(val)
        except Exception:
            pass

    return metrics if metrics else None


def compute_aggregate_stats(values: List[float]) -> Dict[str, float]:
    """
    Compute mean, std for a list of values.

    Args:
        values: List of numeric values

    Returns:
        Dict with mean, std
    """
    arr = np.array(values)
    return {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


# ============================================================================
# Main Function
# ============================================================================

def build_suite_ablation_summary(suite_dir: Path) -> Optional[Path]:
    """
    Build ablation summary CSV from all experiment directories in suite.

    Groups experiments by base_id, identifies baseline vs ablation,
    and calculates delta metrics.

    Args:
        suite_dir: Path to suite output directory

    Returns:
        Path to generated CSV, or None if no valid ablation experiments found
    """
    logger = get_logger("AblationSummary")
    suite_dir = Path(suite_dir)

    logger.info(f"Building ablation summary for: {suite_dir}")

    # ========================================================================
    # 1. Scan experiment directories and parse IDs
    # ========================================================================
    per_exp_rows: List[Dict[str, Any]] = []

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

        # Load features used (for ablation experiments)
        features_data = load_features_used_json(exp_dir)
        features_used = []
        ablation_meta = {}
        if features_data and not id_parts.is_baseline:
            features_used = features_data.get('features_used', [])
            ablation_meta = features_data.get('ablation', {}) or {}

        # Parse axes metadata from base_id
        axes = extract_axes_from_base_id(id_parts.base_id)

        # Build row
        row = {
            'experiment_id': experiment_id,
            'base_id': id_parts.base_id,
            'canonical_id': id_parts.canonical_id,
            'seed': id_parts.seed,
            'ablation_mode': id_parts.ablation_mode,
            'ablation_id': id_parts.ablation_id,
            'is_baseline': id_parts.is_baseline,
            'axes_group': axes['axes_group'],
            'feature_set': axes['feature_set'],
            'target_set': axes['target_set'],
            'model_set': axes['model_set'],
            'features_used': features_used,  # Store for later use
            'ablation_meta': ablation_meta,  # Store ablation metadata for k calculation
        }
        row.update(metrics)
        per_exp_rows.append(row)

    if not per_exp_rows:
        logger.warning("No valid experiments found for ablation summary")
        return None

    df_all = pd.DataFrame(per_exp_rows)
    logger.info(f"  Found {len(df_all)} experiment results")

    # Check if there are any ablation experiments
    n_baseline = df_all['is_baseline'].sum()
    n_ablation = len(df_all) - n_baseline

    if n_ablation == 0:
        logger.warning("No ablation experiments found (all are baseline)")
        return None

    logger.info(f"  Baselines: {n_baseline}, Ablation variants: {n_ablation}")

    # ========================================================================
    # 2. Aggregate by (base_id, ablation_id) to handle multi-seed
    # ========================================================================
    # Group key: base_id + ablation_mode + ablation_id
    # For baselines: ablation_mode=None, ablation_id=None

    agg_rows: List[Dict[str, Any]] = []

    # Create group key
    df_all['group_key'] = df_all.apply(
        lambda r: f"{r['base_id']}|{r['ablation_mode'] or 'baseline'}|{r['ablation_id'] or ''}",
        axis=1
    )

    for group_key, group in df_all.groupby('group_key'):
        first = group.iloc[0]
        n_seeds = len(group)

        agg_row = {
            'base_id': first['base_id'],
            'axes_group': first['axes_group'],
            'feature_set': first['feature_set'],
            'target_set': first['target_set'],
            'model_set': first['model_set'],
            'ablation_mode': first['ablation_mode'],
            'ablation_id': first['ablation_id'],
            'is_baseline': first['is_baseline'],
            'n_seeds': n_seeds,
            'features_used': first.get('features_used', []),  # Preserve for delta calculation
            'ablation_meta': first.get('ablation_meta', {}),  # Preserve for k calculation
        }

        # Compute mean/std for each metric
        for metric in CORE_METRICS:
            if metric in group.columns:
                values = group[metric].dropna().tolist()
                if values:
                    stats = compute_aggregate_stats(values)
                    prefix = METRIC_PREFIXES.get(metric, metric)
                    agg_row[f'{prefix}_mean'] = stats['mean']
                    agg_row[f'{prefix}_std'] = stats['std']

        agg_rows.append(agg_row)

    df_agg = pd.DataFrame(agg_rows)

    # ========================================================================
    # 3. Calculate deltas (ablation - baseline)
    # ========================================================================
    # For each base_id, find baseline and compute delta for each ablation

    delta_rows: List[Dict[str, Any]] = []

    for base_id, base_group in df_agg.groupby('base_id'):
        # Find baseline row
        baseline_rows = base_group[base_group['is_baseline'] == True]
        if len(baseline_rows) == 0:
            logger.warning(f"  No baseline found for base_id: {base_id}")
            continue

        baseline = baseline_rows.iloc[0]

        # Process each ablation row
        ablation_rows = base_group[base_group['is_baseline'] == False]
        for _, ablation in ablation_rows.iterrows():
            # Get features used and format as pipe-separated string
            features_used = ablation.get('features_used', [])
            columns_used_str = '|'.join(sorted(features_used)) if features_used else ''
            n_columns_used = len(features_used)

            # Get ablation metadata for k calculation
            ablation_meta = ablation.get('ablation_meta', {})
            n_always_keep = ablation_meta.get('n_always_keep', 0) if ablation_meta else 0

            # k = candidate features only (excluding always_keep)
            k = n_columns_used - n_always_keep

            delta_row = {
                'base_id': base_id,
                'axes_group': ablation['axes_group'],
                'feature_set': ablation['feature_set'],
                'target_set': ablation['target_set'],
                'model_set': ablation['model_set'],
                'ablation_mode': ablation['ablation_mode'],
                'ablation_id': ablation['ablation_id'],
                'n_seeds': ablation['n_seeds'],
                'columns_used': columns_used_str,
                'n_columns_used': n_columns_used,
                'k': k,
                'n_always_keep': n_always_keep,
            }

            # Calculate deltas for each metric
            for metric in CORE_METRICS:
                prefix = METRIC_PREFIXES.get(metric, metric)
                base_col = f'{prefix}_mean'
                std_col = f'{prefix}_std'

                if base_col in baseline and base_col in ablation:
                    base_val = baseline[base_col]
                    abl_val = ablation[base_col]

                    if pd.notna(base_val) and pd.notna(abl_val):
                        # Baseline and ablation means
                        delta_row[f'{prefix}_base_mean'] = base_val
                        delta_row[f'{prefix}_abl_mean'] = abl_val

                        # Absolute delta
                        delta_row[f'{prefix}_delta_abs'] = abl_val - base_val

                        # Relative delta (percentage change)
                        if base_val != 0:
                            delta_row[f'{prefix}_delta_rel'] = (abl_val / base_val) - 1.0
                        else:
                            delta_row[f'{prefix}_delta_rel'] = np.nan

                        # Include std if available
                        if std_col in baseline:
                            delta_row[f'{prefix}_base_std'] = baseline[std_col]
                        if std_col in ablation:
                            delta_row[f'{prefix}_abl_std'] = ablation[std_col]

            delta_rows.append(delta_row)

    if not delta_rows:
        logger.warning("No ablation deltas could be computed")
        return None

    df_delta = pd.DataFrame(delta_rows)

    # ========================================================================
    # 4. Save CSV
    # ========================================================================
    output_path = suite_dir / 'suite_ablation_summary.csv'

    # Order columns
    col_order = [
        'base_id', 'axes_group', 'feature_set', 'target_set', 'model_set',
        'ablation_mode', 'ablation_id', 'n_seeds',
        'k', 'n_columns_used', 'n_always_keep', 'columns_used',
    ]

    # Add metric columns in order
    for prefix in ['ba', 'roc_auc', 'pr_auc', 'f1', 'acc']:
        for suffix in ['base_mean', 'abl_mean', 'delta_abs', 'delta_rel', 'base_std', 'abl_std']:
            col = f'{prefix}_{suffix}'
            if col in df_delta.columns:
                col_order.append(col)

    # Only include columns that exist
    col_order = [c for c in col_order if c in df_delta.columns]
    df_delta = df_delta[col_order]

    df_delta.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"  Saved ablation summary: {output_path}")
    logger.info(f"  Ablation comparisons: {len(df_delta)}")

    return output_path


# ============================================================================
# Selection Split Summary (3-Split Mode)
# ============================================================================

def load_experiment_results_json(exp_dir: Path) -> Optional[Dict[str, Any]]:
    """
    Load experiment_results.json from an experiment directory.

    Args:
        exp_dir: Path to experiment directory

    Returns:
        Dict with experiment results, or None if not found
    """
    results_path = exp_dir / 'experiment_results.json'
    if not results_path.exists():
        return None

    try:
        with open(results_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def build_suite_ablation_selection_summary(suite_dir: Path) -> Optional[Dict[str, Path]]:
    """
    Build ablation selection split summary CSVs from all experiment directories.

    Extracts selection_split evaluation results (per-seed metrics) from
    experiment_results.json and creates two separate summaries:
    1. Per-seed detailed results (suite_ablation_selection_summary.csv)
    2. Aggregated results only (suite_ablation_selection_aggregated.csv)

    Args:
        suite_dir: Path to suite output directory

    Returns:
        Dict with paths to generated CSVs, or None if no selection split results found
    """
    logger = get_logger("AblationSelectionSummary")
    suite_dir = Path(suite_dir)

    logger.info(f"Building ablation selection split summary for: {suite_dir}")

    per_seed_rows: List[Dict[str, Any]] = []
    aggregated_rows: List[Dict[str, Any]] = []

    for exp_dir in sorted(suite_dir.iterdir()):
        if not exp_dir.is_dir():
            continue

        # Skip non-experiment directories
        if exp_dir.name.startswith(('.', '_')) or exp_dir.name in ('figures', 'diagnostics'):
            continue

        experiment_id = exp_dir.name
        id_parts = parse_experiment_id(experiment_id)

        # Skip baselines (only interested in ablation variants)
        if id_parts.is_baseline:
            continue

        # Load experiment results
        results = load_experiment_results_json(exp_dir)
        if results is None:
            continue

        # Check for selection_split results
        selection_split = results.get('selection_split')
        if selection_split is None:
            continue

        # Load features used for this experiment
        features_data = load_features_used_json(exp_dir)
        features_used = []
        ablation_meta = {}
        if features_data:
            features_used = features_data.get('features_used', [])
            ablation_meta = features_data.get('ablation', {}) or {}

        columns_used_str = '|'.join(sorted(features_used)) if features_used else ''
        n_columns_used = len(features_used)

        # Calculate k = candidate features only (excluding always_keep)
        n_always_keep = ablation_meta.get('n_always_keep', 0)
        k = n_columns_used - n_always_keep

        # Parse axes metadata
        axes = extract_axes_from_base_id(id_parts.base_id)

        # Extract per-seed metrics
        per_seed = selection_split.get('per_seed', {})
        val_ratio = selection_split.get('val_ratio', 0.15)

        for seed, seed_metrics in per_seed.items():
            if 'error' in seed_metrics:
                continue

            row = {
                'experiment_id': experiment_id,
                'base_id': id_parts.base_id,
                'axes_group': axes['axes_group'],
                'feature_set': axes['feature_set'],
                'target_set': axes['target_set'],
                'model_set': axes['model_set'],
                'ablation_mode': id_parts.ablation_mode,
                'ablation_id': id_parts.ablation_id,
                'columns_used': columns_used_str,
                'n_columns_used': n_columns_used,
                'k': k,  # k = candidate features only (excluding always_keep)
                'n_always_keep': n_always_keep,
                'seed': int(seed),
                'val_ratio': val_ratio,
                'n_train_prime': seed_metrics.get('n_train_prime'),
                'n_sel_val': seed_metrics.get('n_sel_val'),
                'roc_auc_sel': seed_metrics.get('roc_auc'),
                'ba_sel': seed_metrics.get('balanced_accuracy'),
                'pr_auc_sel': seed_metrics.get('pr_auc'),
            }
            per_seed_rows.append(row)

        # Aggregated metrics (separate CSV)
        aggregated = selection_split.get('aggregated')
        if aggregated:
            agg_row = {
                'experiment_id': experiment_id,
                'base_id': id_parts.base_id,
                'axes_group': axes['axes_group'],
                'feature_set': axes['feature_set'],
                'target_set': axes['target_set'],
                'model_set': axes['model_set'],
                'ablation_mode': id_parts.ablation_mode,
                'ablation_id': id_parts.ablation_id,
                'columns_used': columns_used_str,
                'n_columns_used': n_columns_used,
                'k': k,  # k = candidate features only (excluding always_keep)
                'n_always_keep': n_always_keep,
                'val_ratio': val_ratio,
                'n_valid_seeds': aggregated.get('n_valid_seeds'),
                'roc_auc_mean': aggregated.get('roc_auc_mean'),
                'roc_auc_std': aggregated.get('roc_auc_std'),
                'ba_mean': aggregated.get('ba_mean'),
                'ba_std': aggregated.get('ba_std'),
                'pr_auc_mean': aggregated.get('pr_auc_mean'),
                'pr_auc_std': aggregated.get('pr_auc_std'),
            }
            aggregated_rows.append(agg_row)

    if not per_seed_rows and not aggregated_rows:
        logger.info("  No selection split results found in any experiment")
        return None

    output_paths = {}

    # Save per-seed CSV
    if per_seed_rows:
        df_per_seed = pd.DataFrame(per_seed_rows)

        col_order_per_seed = [
            'base_id', 'axes_group', 'feature_set', 'target_set', 'model_set',
            'ablation_mode', 'ablation_id', 'k', 'n_columns_used', 'n_always_keep', 'columns_used',
            'seed', 'val_ratio', 'n_train_prime', 'n_sel_val',
            'roc_auc_sel', 'ba_sel', 'pr_auc_sel', 'experiment_id'
        ]
        col_order_per_seed = [c for c in col_order_per_seed if c in df_per_seed.columns]
        df_per_seed = df_per_seed[col_order_per_seed]

        per_seed_path = suite_dir / 'suite_ablation_selection_summary.csv'
        df_per_seed.to_csv(per_seed_path, index=False, encoding='utf-8-sig')
        output_paths['per_seed'] = per_seed_path

        n_experiments = df_per_seed['experiment_id'].nunique()
        logger.info(f"  Saved per-seed summary: {per_seed_path}")
        logger.info(f"    Experiments: {n_experiments}, Seed evaluations: {len(df_per_seed)}")

    # Save aggregated CSV (separate file for decision-making)
    if aggregated_rows:
        df_agg = pd.DataFrame(aggregated_rows)

        col_order_agg = [
            'base_id', 'axes_group', 'feature_set', 'target_set', 'model_set',
            'ablation_mode', 'ablation_id', 'k', 'n_columns_used', 'n_always_keep',
            'n_valid_seeds', 'val_ratio',
            'roc_auc_mean', 'roc_auc_std', 'ba_mean', 'ba_std',
            'pr_auc_mean', 'pr_auc_std',
            'columns_used', 'experiment_id'
        ]
        col_order_agg = [c for c in col_order_agg if c in df_agg.columns]
        df_agg = df_agg[col_order_agg]

        # Sort by k (feature count) for easier analysis
        if 'k' in df_agg.columns:
            df_agg = df_agg.sort_values('k', ascending=True)

        agg_path = suite_dir / 'suite_ablation_selection_aggregated.csv'
        df_agg.to_csv(agg_path, index=False, encoding='utf-8-sig')
        output_paths['aggregated'] = agg_path

        logger.info(f"  Saved aggregated summary: {agg_path}")
        logger.info(f"    Ablation variants: {len(df_agg)}")

    return output_paths if output_paths else None


# ============================================================================
# Ablation Features JSON
# ============================================================================

def load_features_used_json(exp_dir: Path) -> Optional[Dict[str, Any]]:
    """
    Load features_used.json from an experiment directory.

    Args:
        exp_dir: Path to experiment directory

    Returns:
        Dict with features_used content, or None if not found
    """
    features_path = exp_dir / 'features_used.json'
    if not features_path.exists():
        return None

    try:
        with open(features_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def build_suite_ablation_features_json(
    suite_dir: Path,
    groups_definition: Optional[Dict[str, List[str]]] = None
) -> Optional[Path]:
    """
    Build suite-level ablation features JSON from all experiment directories.

    Aggregates 'meta' and 'ablation' sections from each experiment's
    features_used.json into a single suite-level file.

    Args:
        suite_dir: Path to suite output directory
        groups_definition: Optional dict mapping group names to column lists.
            If not provided, will attempt to extract from experiment configs.

    Returns:
        Path to generated JSON, or None if no valid ablation experiments found
    """
    logger = get_logger("AblationFeatures")
    suite_dir = Path(suite_dir)

    logger.info(f"Building ablation features JSON for: {suite_dir}")

    # ========================================================================
    # 1. Scan experiment directories and collect features_used.json
    # ========================================================================
    baselines: List[Dict[str, Any]] = []
    ablations: List[Dict[str, Any]] = []
    feature_universe: set = set()

    for exp_dir in sorted(suite_dir.iterdir()):
        if not exp_dir.is_dir():
            continue

        # Skip non-experiment directories
        if exp_dir.name.startswith(('.', '_')) or exp_dir.name in ('figures', 'diagnostics'):
            continue

        features_data = load_features_used_json(exp_dir)
        if features_data is None:
            continue

        meta = features_data.get('meta', {})
        ablation = features_data.get('ablation')
        features_used = features_data.get('features_used', [])
        n_features_used = features_data.get('n_features_used', len(features_used))

        # Collect feature universe from baselines
        is_baseline = ablation is None

        experiment_id = meta.get('experiment_id', exp_dir.name)

        if is_baseline:
            # Update feature universe from baseline experiments
            feature_universe.update(features_used)

            baselines.append({
                'experiment_id': experiment_id,
                'experiment_dir': exp_dir.name,
                'feature_set': meta.get('feature_set'),
                'target_set': meta.get('target_set'),
                'model_set': meta.get('model_set'),
                'seed': meta.get('seed'),
                'n_features': n_features_used,
            })
        else:
            # Parse baseline_id from experiment_id
            id_parts = parse_experiment_id(experiment_id)

            ablations.append({
                'experiment_id': experiment_id,
                'experiment_dir': exp_dir.name,
                'baseline_id': id_parts.base_id,
                'ablation_suffix': id_parts.ablation_id,
                'feature_set': meta.get('feature_set'),
                'target_set': meta.get('target_set'),
                'model_set': meta.get('model_set'),
                'seed': meta.get('seed'),
                'mode': ablation.get('mode'),
                'treat_as': ablation.get('treat_as'),
                'effective': ablation.get('effective'),
                'groups_affected': ablation.get('groups_affected', []),
                'columns_ablated': ablation.get('columns_ablated', []),
                'n_columns_specified': ablation.get('n_columns_specified', 0),
                'n_columns_ablated': ablation.get('n_columns_ablated', 0),
                'n_features_used': n_features_used,
            })

    # ========================================================================
    # 2. Check if we have valid data
    # ========================================================================
    if not baselines and not ablations:
        logger.warning("No valid experiments found for ablation features JSON")
        return None

    if not ablations:
        logger.warning("No ablation experiments found (all are baseline)")
        return None

    logger.info(f"  Found {len(baselines)} baselines, {len(ablations)} ablation variants")

    # ========================================================================
    # 3. Build output structure
    # ========================================================================
    # Extract suite info from directory name
    suite_name = suite_dir.name
    # Try to extract timestamp from directory name (format: suite_YYYYMMDD_HHMMSS_...)
    timestamp = datetime.now().isoformat()

    output = {
        'suite_id': suite_name,
        'timestamp': timestamp,
        'feature_universe': sorted(list(feature_universe)),
        'n_total_features': len(feature_universe),
        'groups_definition': groups_definition or {},
        'baselines': baselines,
        'ablations': ablations,
        'summary': {
            'n_baselines': len(baselines),
            'n_ablations': len(ablations),
            'ablation_modes': list(set(a['mode'] for a in ablations if a.get('mode'))),
            'groups_used': sorted(list(set(
                g for a in ablations for g in (a.get('groups_affected') or [])
            ))),
        }
    }

    # ========================================================================
    # 4. Save JSON
    # ========================================================================
    output_path = suite_dir / 'suite_ablation_features.json'

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info(f"  Saved ablation features JSON: {output_path}")

    return output_path

