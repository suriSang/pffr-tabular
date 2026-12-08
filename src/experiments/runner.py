"""
Experiment Runner
단일 실험 실행 코어 로직
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
from sklearn.model_selection import train_test_split

from ..features import ConfigDataLoader
from ..models import HierarchicalPipeline, PFDirectPipeline
from ..utils.logger import get_logger
from .paths import ExperimentPaths


# ============================================================================
# Column Validation Utilities
# ============================================================================

def validate_columns_against_available(
    specified_columns: List[str],
    available_columns: List[str],
    column_type: str = "column"
) -> Dict[str, Any]:
    """
    Validate specified column names against available columns (exact match).

    Args:
        specified_columns: List of column names specified in config
        available_columns: List of available column names in data
        column_type: Description for logging (e.g., "blacklist", "drop_columns")

    Returns:
        Dict with validation results:
        - matched: List of columns that exist in available_columns
        - unmatched: List of columns that don't exist
        - total_specified: int
        - total_matched: int
    """
    available_set = set(available_columns)

    matched = [col for col in specified_columns if col in available_set]
    unmatched = [col for col in specified_columns if col not in available_set]

    return {
        "matched": matched,
        "unmatched": unmatched,
        "total_specified": len(specified_columns),
        "total_matched": len(matched),
        "column_type": column_type
    }


def print_validation_summary(
    validation_result: Dict[str, Any],
    logger: Any = None
) -> None:
    """Print validation summary."""
    total = validation_result["total_specified"]
    matched_count = validation_result["total_matched"]
    unmatched_count = len(validation_result["unmatched"])
    col_type = validation_result["column_type"]

    status = "[OK]" if unmatched_count == 0 else "[WARN]"

    msg = f"  {col_type}: {total} specified -> {matched_count} found {status}"
    if logger:
        logger.info(msg)
    else:
        print(msg)

    if unmatched_count > 0:
        unmatched_str = ", ".join(validation_result["unmatched"][:5])
        if unmatched_count > 5:
            unmatched_str += f"... (+{unmatched_count - 5} more)"
        warn_msg = f"    Not found: [{unmatched_str}]"
        if logger:
            logger.warning(warn_msg)
        else:
            print(warn_msg)


def ask_continue_confirmation(message: str = "Continue?") -> bool:
    """Ask user for y/n confirmation."""
    try:
        response = input(f"{message} [y/N]: ").strip().lower()
        return response in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def validate_feature_set_columns(
    config: Dict[str, Any],
    available_columns: List[str],
    logger: Any = None
) -> bool:
    """
    Validate feature set blacklist/whitelist column names.

    Args:
        config: Experiment config
        available_columns: List of available column names
        logger: Logger instance

    Returns:
        True if validation passed or user confirmed, False to abort
    """
    features_config = config.get('data', {}).get('features', {})
    blacklist = features_config.get('blacklist', [])
    whitelist = features_config.get('whitelist', [])

    if not blacklist and not whitelist:
        return True  # Nothing to validate

    if logger:
        logger.info("\n[Feature Set Column Validation]")
    else:
        print("\n[Feature Set Column Validation]")

    has_issues = False
    results = []

    if whitelist:
        result = validate_columns_against_available(whitelist, available_columns, "whitelist")
        print_validation_summary(result, logger)
        results.append(result)
        if result["unmatched"]:
            has_issues = True

    if blacklist:
        result = validate_columns_against_available(blacklist, available_columns, "blacklist")
        print_validation_summary(result, logger)
        results.append(result)
        if result["unmatched"]:
            has_issues = True

    if has_issues:
        if logger:
            logger.warning("  Some columns were not found!")
        return ask_continue_confirmation("Continue with missing columns?")

    return True


def validate_ablation_columns(
    config: Dict[str, Any],
    available_columns: List[str],
    logger: Any = None
) -> bool:
    """
    Validate ablation drop/keep column names.

    Args:
        config: Experiment config
        available_columns: List of available column names
        logger: Logger instance

    Returns:
        True if validation passed or user confirmed, False to abort
    """
    ablation_runtime = config.get('ablation_runtime')
    if not ablation_runtime:
        return True

    kind = ablation_runtime.get('kind', 'baseline')
    if kind == 'baseline':
        return True

    if logger:
        logger.info("\n[Ablation Column Validation]")
    else:
        print("\n[Ablation Column Validation]")

    has_issues = False

    # Validate drop_columns
    drop_columns = ablation_runtime.get('drop_columns') or []
    if drop_columns:
        result = validate_columns_against_available(drop_columns, available_columns, "drop_columns")
        print_validation_summary(result, logger)
        if result["unmatched"]:
            has_issues = True

    # Validate keep_columns
    keep_columns = ablation_runtime.get('keep_columns') or []
    if keep_columns:
        result = validate_columns_against_available(keep_columns, available_columns, "keep_columns")
        print_validation_summary(result, logger)
        if result["unmatched"]:
            has_issues = True

    # Validate always_keep_columns
    always_keep = ablation_runtime.get('always_keep_columns') or []
    if always_keep:
        result = validate_columns_against_available(always_keep, available_columns, "always_keep")
        print_validation_summary(result, logger)
        if result["unmatched"]:
            has_issues = True

    if has_issues:
        if logger:
            logger.warning("  Some ablation columns were not found!")
        return ask_continue_confirmation("Continue with missing columns?")

    return True


# ============================================================================
# Ablation Feature Filtering (F vs A Matching)
# ============================================================================

def match_ablation_columns(
    feature_columns: List[str],
    columns_specified: List[str]
) -> Tuple[List[str], int, int, bool]:
    """
    F vs A 매칭 수행: Feature columns (F)와 Ablation target columns (A) 비교.

    Args:
        feature_columns: Feature set columns (F) - X_train.columns
        columns_specified: Ablation target columns (A)

    Returns:
        Tuple of (columns_matched, n_specified, n_matched, effective)
        - columns_matched: F ∩ A (sorted)
        - n_specified: len(A)
        - n_matched: len(F ∩ A)
        - effective: True if n_matched > 0
    """
    F = set(feature_columns)
    A = set(columns_specified)
    matched = sorted(F & A)
    return matched, len(A), len(matched), len(matched) > 0


def apply_ablation_to_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    ablation_runtime: Dict[str, Any],
    experiment_id: str = "",
    logger: Any = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Apply ablation filtering to feature DataFrames with F vs A matching.

    Args:
        X_train: Training features
        X_val: Validation features
        X_test: Test features
        ablation_runtime: Runtime info dict from exp_cfg["ablation_runtime"]
        experiment_id: Experiment ID for logging
        logger: Logger instance (optional)

    Returns:
        Tuple of (X_train, X_val, X_test, ablation_result)
        ablation_result contains:
            - dropped_columns: Actually dropped columns
            - columns_specified: All specified ablation target columns (A)
            - columns_matched: F ∩ A
            - n_columns_specified, n_columns_matched, effective, treat_as
    """
    # Default result for no ablation
    empty_result = {
        'dropped_columns': [],
        'columns_specified': [],
        'columns_matched': [],
        'n_columns_specified': 0,
        'n_columns_matched': 0,
        'effective': False,
        'treat_as': 'drop'
    }

    if not ablation_runtime:
        return X_train, X_val, X_test, empty_result

    kind = ablation_runtime.get("kind", "baseline")
    if kind == "baseline":
        return X_train, X_val, X_test, empty_result

    # Get ablation columns from runtime info
    drop_columns = ablation_runtime.get("drop_columns") or []
    keep_columns = ablation_runtime.get("keep_columns") or []
    always_keep_columns = ablation_runtime.get("always_keep_columns") or []
    treat_as = ablation_runtime.get("treat_as", "drop")

    # Determine columns_specified (A)
    columns_specified = ablation_runtime.get("columns_specified") or []
    if not columns_specified:
        # Fallback: derive from drop_columns or keep_columns
        columns_specified = drop_columns if drop_columns else keep_columns

    # F vs A matching
    feature_columns = list(X_train.columns)
    columns_matched, n_specified, n_matched, effective = match_ablation_columns(
        feature_columns, columns_specified
    )

    # Build result dict
    ablation_result = {
        'dropped_columns': [],
        'columns_specified': columns_specified,
        'columns_matched': columns_matched,
        'n_columns_specified': n_specified,
        'n_columns_matched': n_matched,
        'effective': effective,
        'treat_as': treat_as
    }

    # Log F vs A matching status
    if logger:
        if not effective:
            logger.warning(
                f"[ABLATION] No-op for {experiment_id}: "
                f"{n_specified} columns specified, 0 matched in feature_set"
            )
        elif n_matched < n_specified:
            logger.info(
                f"[ABLATION] Partial for {experiment_id}: "
                f"{n_specified} specified, {n_matched} matched "
                f"({n_specified - n_matched} outside feature_set)"
            )
        else:
            logger.info(
                f"[ABLATION] Full for {experiment_id}: "
                f"{n_matched} columns will be applied"
            )

    # If no columns matched, return without modification
    if not effective:
        return X_train, X_val, X_test, ablation_result

    # Apply ablation based on treat_as mode
    dropped_cols = []

    if treat_as == "keep":
        # Keep mode: only keep matched columns + always_keep_columns
        keep_set = set(columns_matched) | set(always_keep_columns)
        keep_cols = [c for c in X_train.columns if c in keep_set]

        if not keep_cols:
            if logger:
                logger.warning(
                    "[ABLATION] keep mode resulted in empty feature set. "
                    "Skipping ablation for this run."
                )
            ablation_result['effective'] = False
            return X_train, X_val, X_test, ablation_result

        dropped_cols = [c for c in X_train.columns if c not in keep_set]

    else:  # treat_as == "drop"
        # Drop mode: remove matched columns only (F ∩ A)
        dropped_cols = columns_matched

    # Apply filtering
    if dropped_cols:
        if logger:
            preview = dropped_cols[:10]
            suffix = f"... (+{len(dropped_cols) - 10} more)" if len(dropped_cols) > 10 else ""
            logger.info(f"[ABLATION] Dropping {len(dropped_cols)} columns: {preview}{suffix}")

        X_train = X_train.drop(columns=dropped_cols)
        X_val = X_val.drop(columns=dropped_cols)
        X_test = X_test.drop(columns=dropped_cols)

        if logger:
            logger.info(f"[ABLATION] Remaining features: {X_train.shape[1]}")

    ablation_result['dropped_columns'] = dropped_cols

    # Include selection_split config in ablation_result
    selection_split = ablation_runtime.get("selection_split")
    if selection_split and selection_split.get("enabled"):
        ablation_result['selection_split'] = selection_split

    return X_train, X_val, X_test, ablation_result


def evaluate_selection_split(
    config: Dict[str, Any],
    X_dev: pd.DataFrame,
    y_continuous_dev: Dict[str, pd.Series],
    y_middle_dev: Dict[str, pd.Series],
    y_final_dev: pd.Series,
    selection_split_cfg: Dict[str, Any],
    target_type: str,
    logger
) -> Dict[str, Any]:
    """
    Evaluate ablation on selection splits using Full HierarchicalPipeline.

    For each seed, split dev into train' and sel-val, train full 3-stage
    pipeline on train', and evaluate on sel-val. This provides accurate
    unbiased estimates for feature selection decisions.

    Args:
        config: Experiment configuration dict
        X_dev: Dev features (train + val combined, with original index)
        y_continuous_dev: Stage 1 targets (dict of Series)
        y_middle_dev: Stage 2 targets (dict of Series)
        y_final_dev: Final PF target (Series)
        selection_split_cfg: Selection split configuration
            - seeds: List[int]
            - val_ratio: float
        target_type: Pipeline type ('hierarchical' or 'direct')
        logger: Logger instance

    Returns:
        Dict with per-seed evaluation results
    """
    from sklearn.model_selection import train_test_split

    seeds = selection_split_cfg.get("seeds", [41, 42, 43, 44, 45])
    val_ratio = selection_split_cfg.get("val_ratio", 0.15)

    logger.info(f"\n[Selection Split] Full Pipeline Evaluation: {len(seeds)} seeds, val_ratio={val_ratio}")

    results = {
        "seeds": seeds,
        "val_ratio": val_ratio,
        "per_seed": {}
    }

    for seed in seeds:
        logger.info(f"\n  [Seed {seed}] Training full pipeline...")

        try:
            # 1. Index-based split: dev -> train' + sel_val
            dev_idx = X_dev.index.tolist()
            train_prime_idx, sel_val_idx = train_test_split(
                dev_idx,
                test_size=val_ratio,
                random_state=seed,
                stratify=y_final_dev.values
            )

            X_sel_val = X_dev.loc[sel_val_idx]

            # 2. Split train' further for internal validation (to avoid data leakage)
            # train' -> train'' (80%) + internal_val (20%)
            # sel_val is ONLY used for final evaluation
            y_final_train_prime = y_final_dev.loc[train_prime_idx]
            train_idx, internal_val_idx = train_test_split(
                train_prime_idx,
                test_size=0.2,
                random_state=seed,
                stratify=y_final_train_prime.values
            )

            X_train = X_dev.loc[train_idx]
            X_internal_val = X_dev.loc[internal_val_idx]

            logger.info(f"    Split: train''={len(X_train)}, internal_val={len(X_internal_val)}, sel-val={len(X_sel_val)}")

            if target_type == 'hierarchical':
                # 3. Split all targets for train'' and internal_val
                y_cont_train = {k: v.loc[train_idx] for k, v in y_continuous_dev.items()}
                y_cont_internal_val = {k: v.loc[internal_val_idx] for k, v in y_continuous_dev.items()}
                y_middle_train = {k: v.loc[train_idx] for k, v in y_middle_dev.items()}
                y_middle_internal_val = {k: v.loc[internal_val_idx] for k, v in y_middle_dev.items()}

                # sel_val targets (for final evaluation only)
                y_cont_sel_val = {k: v.loc[sel_val_idx] for k, v in y_continuous_dev.items()}
                y_middle_sel_val = {k: v.loc[sel_val_idx] for k, v in y_middle_dev.items()}
                y_final_sel_val = y_final_dev.loc[sel_val_idx]

                # 4. Create HierarchicalPipeline (no saving)
                from ..models.hierarchical_pipeline import HierarchicalPipeline
                temp_pipeline = HierarchicalPipeline(
                    config=config,
                    output_dir=None,
                    mode="summary"
                )

                # 5. Stage 1 training (using internal_val for early stopping, NOT sel_val)
                logger.info(f"    Training Stage 1...")
                temp_pipeline.train_stage1(
                    X_train, y_cont_train,
                    X_internal_val, y_cont_internal_val
                )

                # 6. Stage 2 training (using internal_val for early stopping, NOT sel_val)
                logger.info(f"    Training Stage 2...")
                temp_pipeline.train_stage2(
                    X_train, y_middle_train,
                    X_internal_val, y_middle_internal_val
                )

                # 7. Stage 3 training (if config has Stage 3 XGBoost combiner)
                # Check if Stage 3 backend is 'xgboost'
                final_cfg = config.get('models', {}).get('final', {})
                pf_cfg = final_cfg.get('PF', {})
                stage3_backend = pf_cfg.get('backend', 'or')

                if stage3_backend == 'xgboost':
                    logger.info(f"    Training Stage 3 XGBoost combiner...")

                    # Collect Stage 2 OOF predictions
                    stage2_oof = {}
                    for label_name, model in temp_pipeline.stage2_models.items():
                        if hasattr(model, 'oof_predictions') and model.oof_predictions is not None:
                            stage2_oof[label_name] = model.oof_predictions

                    # Collect Stage 1 OOF predictions (optional)
                    stage1_oof = {}
                    for target_name, model in temp_pipeline.stage1_models.items():
                        if hasattr(model, 'oof_predictions') and model.oof_predictions is not None:
                            stage1_oof[target_name] = model.oof_predictions

                    # Prepare train' data (train'' + internal_val)
                    X_train_prime = pd.concat([X_train, X_internal_val])
                    y_final_train_prime = pd.concat([
                        y_final_dev.loc[train_idx],
                        y_final_dev.loc[internal_val_idx]
                    ])

                    # Train Stage 3
                    temp_pipeline.train_stage3(
                        X_dev=X_train_prime,
                        y_final_dev=y_final_train_prime,
                        stage2_oof=stage2_oof,
                        stage1_oof=stage1_oof if len(stage1_oof) > 0 else None
                    )

                # 8. Evaluate on sel-val (truly unseen data)
                logger.info(f"    Evaluating on sel-val...")
                test_results = temp_pipeline.evaluate(
                    X_sel_val, y_cont_sel_val, y_middle_sel_val, y_final_sel_val
                )

                # 9. Extract metrics
                # HierarchicalPipeline.evaluate() returns stage3 as:
                # {'logic': {...}, 'xgboost': {...}, 'primary_metrics': {...}}
                stage3 = test_results.get('stage3', {})
                primary_metrics = stage3.get('primary_metrics', {})
                seed_metrics = {
                    "n_train_prime": len(X_train) + len(X_internal_val),  # total train' size
                    "n_sel_val": len(X_sel_val),
                    "roc_auc": primary_metrics.get('roc_auc'),
                    "balanced_accuracy": primary_metrics.get('balanced_accuracy'),
                    "pr_auc": primary_metrics.get('pr_auc'),
                }

            else:
                # Direct 실험: PFDirectPipeline 사용 (config의 model_set 적용)
                from ..models.pf_direct_pipeline import PFDirectPipeline

                # Use train'' and internal_val (NOT sel_val) for training
                y_final_train = y_final_dev.loc[train_idx]
                y_final_internal_val = y_final_dev.loc[internal_val_idx]
                y_final_sel_val = y_final_dev.loc[sel_val_idx]

                logger.info(f"    Training PFDirectPipeline...")
                temp_pipeline = PFDirectPipeline(
                    config=config,
                    output_dir=None,
                    mode="summary"
                )

                # Train with internal_val for early stopping (NOT sel_val)
                temp_pipeline.train(
                    X_train, y_final_train,
                    X_internal_val, y_final_internal_val
                )

                # Evaluate on sel-val (truly unseen data)
                logger.info(f"    Evaluating on sel-val...")
                test_results = temp_pipeline.evaluate(X_sel_val, y_final_sel_val)

                # PFDirectPipeline.evaluate() returns {model_name: metrics}
                # Extract metrics from the first (usually "PF") model
                pf_metrics = {}
                if test_results:
                    first_model = list(test_results.keys())[0]
                    pf_metrics = test_results.get(first_model, {})

                seed_metrics = {
                    "n_train_prime": len(X_train) + len(X_internal_val),  # total train' size
                    "n_sel_val": len(X_sel_val),
                    "roc_auc": pf_metrics.get('roc_auc'),
                    "balanced_accuracy": pf_metrics.get('balanced_accuracy'),
                    "pr_auc": pf_metrics.get('pr_auc'),
                }

            results["per_seed"][seed] = seed_metrics
            roc = seed_metrics.get('roc_auc')
            ba = seed_metrics.get('balanced_accuracy')
            roc_str = f"{roc:.4f}" if roc is not None else "N/A"
            ba_str = f"{ba:.4f}" if ba is not None else "N/A"
            logger.info(f"    Result: ROC-AUC={roc_str}, BA={ba_str}")

        except Exception as e:
            logger.warning(f"    Seed {seed} failed: {e}")
            import traceback
            logger.warning(traceback.format_exc())
            results["per_seed"][seed] = {"error": str(e)}

    # Aggregate across seeds
    valid_seeds = [s for s in seeds if "error" not in results["per_seed"].get(s, {"error": True})]
    if valid_seeds:
        def safe_mean(values):
            valid = [v for v in values if v is not None]
            return float(np.mean(valid)) if valid else None

        def safe_std(values):
            valid = [v for v in values if v is not None]
            return float(np.std(valid)) if len(valid) > 1 else 0.0

        roc_values = [results["per_seed"][s].get("roc_auc") for s in valid_seeds]
        ba_values = [results["per_seed"][s].get("balanced_accuracy") for s in valid_seeds]
        pr_values = [results["per_seed"][s].get("pr_auc") for s in valid_seeds]

        results["aggregated"] = {
            "roc_auc_mean": safe_mean(roc_values),
            "roc_auc_std": safe_std(roc_values),
            "ba_mean": safe_mean(ba_values),
            "ba_std": safe_std(ba_values),
            "pr_auc_mean": safe_mean(pr_values),
            "pr_auc_std": safe_std(pr_values),
            "n_valid_seeds": len(valid_seeds)
        }
        agg = results["aggregated"]
        roc_mean_str = f"{agg['roc_auc_mean']:.4f}" if agg['roc_auc_mean'] is not None else "N/A"
        roc_std_str = f"{agg['roc_auc_std']:.4f}" if agg['roc_auc_std'] is not None else "N/A"
        logger.info(f"\n  Aggregated ({len(valid_seeds)} seeds): ROC-AUC={roc_mean_str}+/-{roc_std_str}")

    return results


def run_experiment(
    config: Dict[str, Any],
    output_dir: Optional[Path] = None,
    logger_name: str = "ExperimentRunner",
    mode: str = "experiment",
    run_context: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    단일 실험 실행 코어 함수

    Args:
        config: 완전히 resolved된 실험 설정 딕셔너리
        output_dir: 결과 저장 디렉토리 (None이면 자동 생성)
        logger_name: Logger 이름
        mode: 실행 모드 (experiment/diagnose/summary)
        run_context: Run context (run_scope, suite_id, run_id, config_path)

    Returns:
        실험 결과 딕셔너리
    """
    if run_context is None:
        run_context = {}
    logger = get_logger(logger_name)

    experiment_name = config['experiment']['name']

    # New schema: pipeline.type, fallback to old schema
    target_type = config.get('pipeline', {}).get('type') or \
                  config['data']['targets'].get('type', 'hierarchical')

    logger.section(f"Experiment: {experiment_name}")
    logger.info(f"Type: {target_type}")
    logger.info(f"Description: {config['experiment'].get('description', 'N/A')}")
    logger.info(f"Seed: {config['experiment']['seed']}")

    # 출력 디렉토리 설정
    if output_dir is None:
        # Default base directory: 'experiments'
        base_dir = Path('experiments')
        experiment_id = f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_dir = base_dir / experiment_id

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    # Initialize paths manager
    paths = ExperimentPaths(output_dir)
    paths.ensure_dirs()

    # ======================
    # 1. 데이터 로드
    # ======================
    logger.section("Step 1: Loading Data")

    loader = ConfigDataLoader(config)
    features, continuous_targets, middle_labels, final_label = loader.load_all()

    # 데이터 정렬
    features, continuous_targets, middle_labels, final_label = loader.align_data(
        features, continuous_targets, middle_labels, final_label
    )

    # NaN 제거 (continuous targets 및 middle labels에서)
    nan_mask = pd.Series(False, index=features.index)

    # Continuous targets의 NaN 확인
    if continuous_targets:
        all_targets = pd.concat(list(continuous_targets.values()), axis=1)
        nan_mask |= all_targets.isna().any(axis=1)

    # Middle labels의 NaN 확인
    if middle_labels:
        all_labels = pd.concat(list(middle_labels.values()), axis=1)
        nan_mask |= all_labels.isna().any(axis=1)

    nan_count = nan_mask.sum()
    if nan_count > 0:
        logger.warning(f"Removing {nan_count} samples with NaN in targets/labels")
        valid_idx = ~nan_mask
        features = features[valid_idx]
        continuous_targets = {k: v[valid_idx] for k, v in continuous_targets.items()}
        middle_labels = {k: v[valid_idx] for k, v in middle_labels.items()}
        if final_label is not None:
            final_label = final_label[valid_idx]

    logger.info(f"Aligned data:")
    logger.info(f"  Features: {features.shape}")
    logger.info(f"  Samples: {len(features)}")

    # ======================
    # 1.5 Column Validation (Feature Set + Ablation)
    # ======================
    available_columns = features.columns.tolist()

    # Validate feature set columns (blacklist/whitelist)
    if not validate_feature_set_columns(config, available_columns, logger):
        raise SystemExit("Aborted: Feature set column validation failed")

    # Validate ablation columns (if ablation is enabled)
    if not validate_ablation_columns(config, available_columns, logger):
        raise SystemExit("Aborted: Ablation column validation failed")

    # ======================
    # 2. 데이터 분할
    # ======================
    logger.section("Step 2: Data Splitting")

    # New schema: data.split, fallback to old schema split
    split_config = config.get('data', {}).get('split') or config.get('split')

    # New schema: stratify_on (final_pf / direct_pf / null), fallback to old schema stratify (boolean)
    stratify_on = split_config.get('stratify_on')
    old_stratify = split_config.get('stratify', False)

    # Stratify 기준 결정
    if stratify_on in ['final_pf', 'direct_pf']:
        # New schema: 명시적으로 final_label 사용
        stratify_target = final_label if final_label is not None else None
    elif old_stratify:
        # Old schema: stratify=True일 때 final_label 사용
        stratify_target = final_label if final_label is not None else None
    else:
        stratify_target = None

    # Train/Val/Test 분할
    indices = features.index

    # Random state: new schema uses experiment.seed, old schema uses split.random_state
    random_state = config['experiment'].get('seed') or split_config.get('random_state', 42)

    # 먼저 Train+Val vs Test 분할
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=split_config['test_size'],
        random_state=random_state,
        stratify=stratify_target if stratify_target is not None else None
    )

    # Train vs Val 분할
    val_ratio = split_config['val_size'] / (split_config['train_size'] + split_config['val_size'])
    stratify_trainval = stratify_target.loc[train_val_idx] if stratify_target is not None else None

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_ratio,
        random_state=random_state,
        stratify=stratify_trainval if stratify_trainval is not None else None
    )

    # 분할
    X_train, X_val, X_test = features.loc[train_idx], features.loc[val_idx], features.loc[test_idx]

    # ======================
    # 2.5 Ablation Feature Filtering (if enabled)
    # ======================
    # Store original columns before ablation (for features_used.json)
    original_feature_columns = list(X_train.columns)

    ablation_runtime = config.get("ablation_runtime")
    ablation_result = None

    if ablation_runtime and ablation_runtime.get("kind") != "baseline":
        logger.info("\n[Ablation] Applying feature filtering...")
        X_train, X_val, X_test, ablation_result = apply_ablation_to_features(
            X_train, X_val, X_test,
            ablation_runtime,
            experiment_id=experiment_name,
            logger=logger
        )
        # Store dropped columns count in config for result tracking
        config["_ablation_dropped_features"] = len(ablation_result.get('dropped_columns', []))

    # Final feature columns after ablation
    final_feature_columns = list(X_train.columns)

    # ======================
    # 2.6 Save features_used.json
    # ======================
    try:
        from .experiment_artifacts import save_features_used_json
        save_features_used_json(
            out_dir=output_dir,
            config=config,
            features_used=final_feature_columns,
            original_columns=original_feature_columns,
            ablation_result=ablation_result
        )
        logger.info(f"  [OK] Saved features_used.json ({len(final_feature_columns)} features)")
    except Exception as e:
        logger.warning(f"  [WARN] Failed to save features_used.json: {e}")

    y_cont_train = {k: v.loc[train_idx] for k, v in continuous_targets.items()}
    y_cont_val = {k: v.loc[val_idx] for k, v in continuous_targets.items()}
    y_cont_test = {k: v.loc[test_idx] for k, v in continuous_targets.items()}

    y_middle_train = {k: v.loc[train_idx] for k, v in middle_labels.items()}
    y_middle_val = {k: v.loc[val_idx] for k, v in middle_labels.items()}
    y_middle_test = {k: v.loc[test_idx] for k, v in middle_labels.items()}

    if final_label is not None:
        y_final_train = final_label.loc[train_idx]
        y_final_val = final_label.loc[val_idx]
        y_final_test = final_label.loc[test_idx]
    else:
        y_final_train = y_final_val = y_final_test = None

    logger.info(f"Split sizes:")
    logger.info(f"  Train: {len(X_train)} ({len(X_train)/len(features)*100:.1f}%)")
    logger.info(f"  Val: {len(X_val)} ({len(X_val)/len(features)*100:.1f}%)")
    logger.info(f"  Test: {len(X_test)} ({len(X_test)/len(features)*100:.1f}%)")

    # Save feature matrices for diagnostics (diagnose mode only)
    if mode == "diagnose":
        logger.info("\nSaving feature matrices for diagnostics...")
        try:
            X_train.to_parquet(paths.x_train, index=True)
            X_val.to_parquet(paths.x_val, index=True)  # For selection_split
            X_test.to_parquet(paths.x_test, index=True)

            # Save labels too (for y_randomization, learning_curve in Phase 3)
            if y_final_train is not None:
                pd.DataFrame({"target": y_final_train}).to_parquet(
                    paths.y_train, index=True
                )
            if y_final_val is not None:
                pd.DataFrame({"target": y_final_val}).to_parquet(
                    paths.y_val, index=True
                )  # For selection_split
            if y_final_test is not None:
                pd.DataFrame({"target": y_final_test}).to_parquet(
                    paths.y_test, index=True
                )

            logger.info(f"  [OK] Saved to {paths.data_dir.relative_to(output_dir)}/")
        except Exception as e:
            logger.warning(f"  [WARN] Failed to save feature matrices: {e}")

    # ======================
    # 3. 파이프라인 선택 및 학습
    # ======================
    logger.section("Step 3: Training Pipeline")

    if target_type == 'hierarchical':
        # Hierarchical: Stage1 -> Stage2 -> Stage3
        pipeline = HierarchicalPipeline(config=config, output_dir=output_dir, mode=mode)

        # Stage 1: Continuous 회귀
        stage1_results = pipeline.train_stage1(
            X_train, y_cont_train,
            X_val, y_cont_val
        )

        # Stage 2: Middle 분류
        stage2_results = pipeline.train_stage2(
            X_train, y_middle_train,
            X_val, y_middle_val
        )

        # Extract Stage 2 OOF predictions and compute Stage 3 OOF probability
        # OOF predictions are used for threshold selection without data leakage
        dev_index = pd.concat([X_train, X_val], axis=0).index
        stage2_oof = {}
        has_oof = True
        for label_name, model in pipeline.stage2_models.items():
            if hasattr(model, 'oof_predictions') and model.oof_predictions is not None:
                oof = model.oof_predictions
                train_index_values = getattr(model, "_train_index_values", None)
                if train_index_values is not None and len(train_index_values) == len(oof):
                    oof_series = pd.Series(oof, index=train_index_values).reindex(dev_index)
                    if oof_series.isna().any():
                        logger.warning(
                            f"  OOF index alignment failed for Stage 2 '{label_name}' "
                            f"({int(oof_series.isna().sum())} missing after reindex)"
                        )
                        has_oof = False
                        continue
                    stage2_oof[label_name] = oof_series.to_numpy()
                else:
                    if len(oof) != len(dev_index):
                        logger.warning(
                            f"  OOF length mismatch for Stage 2 '{label_name}': "
                            f"expected={len(dev_index)}, got={len(oof)}"
                        )
                        has_oof = False
                        continue
                    stage2_oof[label_name] = oof
            else:
                logger.warning(f"  OOF predictions not available for Stage 2 model '{label_name}'")
                has_oof = False

        if has_oof and len(stage2_oof) > 0:
            # Compute PF OOF probability using OR logic (chain rule)
            pf_oof_proba = pipeline.compute_pf_oof_proba(stage2_oof)
            if pf_oof_proba is not None:
                logger.info(f"  [OK] Computed Stage 3 OOF predictions (chain OR): {len(pf_oof_proba)} samples")
        else:
            pf_oof_proba = None
            logger.info("  [INFO] OOF predictions not available (non-OOF trainer or simple model)")

        # ======================
        # Stage 3 Combiner Training
        # ======================
        # Check if final.PF.backend: xgboost is configured
        final_cfg = config.get('models', {}).get('final', {})
        stage3_backend = final_cfg.get('PF', {}).get('backend', 'or')
        stage3_results = None

        if stage3_backend == 'xgboost' and has_oof and len(stage2_oof) > 0:
            logger.info("\n  Stage 3 combiner training (XGBoost)...")

            # Prepare X_dev (train + val 전체, 원본 피처!)
            X_dev = pd.concat([X_train, X_val], axis=0)
            y_final_dev = pd.concat([y_final_train, y_final_val], axis=0)

            # Extract Stage 1 OOF predictions (optional)
            stage1_oof = {}
            for target_name, model in pipeline.stage1_models.items():
                if hasattr(model, 'oof_predictions') and model.oof_predictions is not None:
                    oof = model.oof_predictions
                    train_index_values = getattr(model, "_train_index_values", None)
                    if train_index_values is not None and len(train_index_values) == len(oof):
                        oof_series = pd.Series(oof, index=train_index_values).reindex(X_dev.index)
                        if oof_series.isna().any():
                            logger.warning(
                                f"  OOF index alignment failed for Stage 1 '{target_name}' "
                                f"({int(oof_series.isna().sum())} missing after reindex)"
                            )
                            continue
                        stage1_oof[target_name] = oof_series.to_numpy()
                    else:
                        if len(oof) != len(X_dev):
                            logger.warning(
                                f"  OOF length mismatch for Stage 1 '{target_name}': "
                                f"expected={len(X_dev)}, got={len(oof)}"
                            )
                            continue
                        stage1_oof[target_name] = oof

            # Train Stage 3 combiner
            stage3_results = pipeline.train_stage3(
                X_dev=X_dev,
                y_final_dev=y_final_dev,
                stage2_oof=stage2_oof,
                stage1_oof=stage1_oof if len(stage1_oof) > 0 else None
            )

            logger.info(f"  Stage 3 backend: {stage3_results.get('backend')}, mode: {stage3_results.get('mode')}")
        else:
            logger.info(f"  Stage 3 backend: {stage3_backend} (default OR logic)")

        # Stage 3: Test 평가 (idx_test 전달 for diagnostics)
        test_results = pipeline.evaluate(
            X_test,
            y_cont_test,
            y_middle_test,
            y_final_test,
            idx_test=test_idx
        )

    elif target_type in ['pf_direct', 'direct']:
        # PF Direct: 직접 이진 분류 (new schema: 'direct', old schema: 'pf_direct')
        if y_final_train is None:
            # 더 자세한 에러 메시지
            target_config = config['data']['targets']
            final_config = target_config.get('final_label', {})
            raise ValueError(
                f"{target_type} pipeline requires final_label, but it's None.\n"
                f"  Check your target_set configuration:\n"
                f"    1. final_label.enabled must be True\n"
                f"    2. Either provide final_label.path + column,\n"
                f"       OR enable final_label.fallback with valid inputs\n"
                f"  Current: enabled={final_config.get('enabled')}, "
                f"path={final_config.get('path')}, "
                f"fallback.enabled={final_config.get('fallback', {}).get('enabled')}"
            )

        pipeline = PFDirectPipeline(config=config, output_dir=output_dir, mode=mode)

        # PF 직접 학습
        train_val_results = pipeline.train(
            X_train, y_final_train,
            X_val, y_final_val
        )

        # Test 평가 (idx_test 전달 for diagnostics)
        test_results = pipeline.evaluate(X_test, y_final_test, idx_test=test_idx)

        # Hierarchical과 호환되도록 결과 구조 조정
        stage1_results = {}
        stage2_results = {}

    else:
        raise ValueError(f"Unknown target_type: {target_type}")

    # ======================
    # 3.5 Selection Split Evaluation (Ablation only)
    # ======================
    selection_split_results = None
    if ablation_result and ablation_result.get("selection_split"):
        selection_split_cfg = ablation_result["selection_split"]
        if selection_split_cfg.get("enabled"):
            logger.section("Step 3.5: Selection Split Evaluation")

            # Dev 데이터 준비 (인덱스 유지 - .loc 인덱싱을 위해 ignore_index 제거!)
            X_dev = pd.concat([X_train, X_val])

            # 모든 타깃 합치기 (hierarchical은 dict, direct는 빈 dict)
            y_continuous_dev = {k: pd.concat([y_cont_train[k], y_cont_val[k]])
                                for k in y_cont_train.keys()} if y_cont_train else {}
            y_middle_dev = {k: pd.concat([y_middle_train[k], y_middle_val[k]])
                            for k in y_middle_train.keys()} if y_middle_train else {}
            y_final_dev = pd.concat([y_final_train, y_final_val])

            selection_split_results = evaluate_selection_split(
                config=config,
                X_dev=X_dev,
                y_continuous_dev=y_continuous_dev,
                y_middle_dev=y_middle_dev,
                y_final_dev=y_final_dev,
                selection_split_cfg=selection_split_cfg,
                target_type=target_type,
                logger=logger
            )

    # ======================
    # 4. 결과 저장
    # ======================
    logger.section("Step 4: Saving Results")

    # 전체 결과 통합
    all_results = {
        'experiment': {
            'name': experiment_name,
            'type': target_type,
            'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'),
        },
        'data': {
            'n_samples': len(features),
            'n_features': features.shape[1],
            'n_train': len(X_train),
            'n_val': len(X_val),
            'n_test': len(X_test)
        },
        'test': test_results
    }

    # 제외된 환자 정보 추가
    excluded_info = loader.get_config().get('_excluded_patients', None)
    if excluded_info:
        all_results['data']['excluded_patients'] = excluded_info
    else:
        all_results['data']['excluded_patients'] = {'count': 0, 'list': []}

    # 피처 순서 메타데이터 추가
    config_metadata = loader.get_config().get('metadata', {})
    if config_metadata:
        all_results['metadata'] = {
            'feature_order_hash': config_metadata.get('feature_order_hash', 'unknown'),
            'feature_order_applied': config_metadata.get('feature_order_applied', 'unknown'),
            'n_features': config_metadata.get('n_features', features.shape[1])
        }

    # _predictions 필드 제거 (numpy 배열이 포함되어 JSON 직렬화 불가)
    # 이 필드는 CSV 저장에만 사용되고 JSON 결과에는 불필요
    def filter_predictions(results_dict):
        """Remove _predictions field from results dict"""
        if results_dict is None:
            return None
        return {k: v for k, v in results_dict.items() if k != '_predictions'}

    if target_type == 'hierarchical':
        all_results['stage1_train_val'] = filter_predictions(stage1_results)
        all_results['stage2_train_val'] = filter_predictions(stage2_results)

    all_results['test'] = filter_predictions(test_results)

    # Add selection split results if available (ablation only)
    if selection_split_results:
        all_results['selection_split'] = selection_split_results

    pipeline.save_results(all_results, "experiment_results.json")

    # Stage별 CSV 저장 (metrics/)
    if target_type == 'hierarchical':
        # Stage 1
        if 'stage1' in test_results:
            stage1_df = pd.DataFrame(test_results['stage1']).T
            stage1_df.to_csv(paths.stage_metrics(1), encoding='utf-8-sig')

        # Stage 2
        if 'stage2' in test_results:
            stage2_df = pd.DataFrame(test_results['stage2']).T
            stage2_df.to_csv(paths.stage_metrics(2), encoding='utf-8-sig')

        # Stage 3
        if 'stage3' in test_results:
            stage3_df = pd.DataFrame([test_results['stage3']])
            stage3_df.to_csv(paths.stage_metrics(3), encoding='utf-8-sig', index=False)

    elif target_type in ['pf_direct', 'direct']:
        # Direct pipeline results
        pf_df = pd.DataFrame(test_results).T
        pf_df.to_csv(paths.direct_metrics, encoding='utf-8-sig')

    # ======================
    # 5. 예측값 저장
    # ======================
    # New schema: diagnostics.options.save_test_preds, fallback to old schema output.save_predictions
    save_predictions = config.get('diagnostics', {}).get('options', {}).get('save_test_preds') or \
                      config.get('output', {}).get('save_predictions', True)

    if save_predictions:
        logger.info("Saving predictions...")

        if target_type == 'hierarchical':
            # 평가 결과에서 예측값 재사용 (중복 계산 방지)
            preds = test_results.get('_predictions', {})

            if preds.get('stage1') is not None:
                # Stage 1 예측 저장
                stage1_preds_df = pd.DataFrame(preds['stage1'], index=X_test.index)
                stage1_preds_df.to_csv(paths.stage_predictions(1), encoding='utf-8-sig')

            if preds.get('stage2') is not None:
                # Stage 2 예측 (binary + probabilities) 저장
                stage2_data = {}
                for label_name in preds['stage2'].keys():
                    stage2_data[label_name] = preds['stage2'][label_name]
                    if preds['stage2_proba'] and preds['stage2_proba'].get(label_name) is not None:
                        stage2_data[f"{label_name}_proba"] = preds['stage2_proba'][label_name]

                stage2_preds_df = pd.DataFrame(stage2_data, index=X_test.index)
                stage2_preds_df.to_csv(paths.stage_predictions(2), encoding='utf-8-sig')

            # Stage 3 예측 저장
            if y_final_test is not None:
                final_preds_df = pd.DataFrame({
                    'y_true': y_final_test,
                }, index=X_test.index)

                # 논리식 예측 저장 (항상)
                if preds.get('stage3_pred_logic') is not None:
                    final_preds_df['pf_pred_logic'] = preds['stage3_pred_logic']
                if preds.get('stage3_proba_chain_or') is not None:
                    final_preds_df['pf_proba_chain_or'] = preds['stage3_proba_chain_or']

                # XGBoost 예측 저장 (있으면)
                if preds.get('stage3_pred_stage3') is not None:
                    final_preds_df['pf_pred_stage3'] = preds['stage3_pred_stage3']
                if preds.get('stage3_proba_stage3') is not None:
                    final_preds_df['pf_proba_stage3'] = preds['stage3_proba_stage3']

                # Primary 예측 저장 (diagnostics에서 사용)
                if preds.get('stage3') is not None:
                    final_preds_df['y_pred'] = preds['stage3']
                if preds.get('stage3_proba') is not None:
                    final_preds_df['y_proba'] = preds['stage3_proba']

                # Primary source 표시
                primary_source = 'xgboost' if preds.get('stage3_proba_stage3') is not None else 'chain_or'
                logger.info(f"  Primary TEST score: {primary_source}")

                final_preds_df.to_csv(paths.stage_predictions(3), encoding='utf-8-sig')

            # OOF 예측 저장
            # OOF predictions cover train+val data (each predicted by model that didn't see it)
            train_val_idx = train_idx.append(val_idx)

            # Stage 1 OOF 예측 저장 (regression)
            stage1_oof_data = {}
            stage1_has_oof = True
            for target_name, model in pipeline.stage1_models.items():
                if hasattr(model, 'oof_predictions') and model.oof_predictions is not None:
                    stage1_oof_data[f"{target_name}_pred"] = model.oof_predictions
                    # y_true도 저장 (train+val 순서)
                    y_true_trainval = pd.concat([y_cont_train[target_name], y_cont_val[target_name]])
                    stage1_oof_data[f"{target_name}_true"] = y_true_trainval.values
                else:
                    stage1_has_oof = False

            if stage1_has_oof and len(stage1_oof_data) > 0:
                stage1_oof_df = pd.DataFrame(stage1_oof_data, index=train_val_idx)
                stage1_oof_df.to_csv(paths.stage_oof_predictions(1), encoding='utf-8-sig')
                logger.info(f"  [OK] Stage 1 OOF predictions saved ({len(stage1_oof_df)} samples)")

            # Stage 2 OOF 예측 저장 (classification)
            if has_oof and len(stage2_oof) > 0:
                stage2_oof_data = {}
                for label_name, oof_proba in stage2_oof.items():
                    stage2_oof_data[f"{label_name}_proba"] = oof_proba
                    # y_true도 저장 (train+val 순서)
                    y_true_trainval = pd.concat([y_middle_train[label_name], y_middle_val[label_name]])
                    stage2_oof_data[f"{label_name}_true"] = y_true_trainval.values

                stage2_oof_df = pd.DataFrame(stage2_oof_data, index=train_val_idx)
                stage2_oof_df.to_csv(paths.stage_oof_predictions(2), encoding='utf-8-sig')
                logger.info(f"  [OK] Stage 2 OOF predictions saved ({len(stage2_oof_df)} samples)")

            # Stage 3 OOF 예측 저장 (threshold selection용)
            # CRITICAL: OOF는 X_dev.index 사용! (train_val_idx는 deprecated)
            if y_final_train is not None and y_final_val is not None:
                # X_dev를 다시 생성 (이미 Stage 3에서 사용했지만 scope 밖)
                X_dev = pd.concat([X_train, X_val], axis=0)
                y_final_trainval = pd.concat([y_final_train, y_final_val])

                # Primary OOF score 결정 (backend에 따라)
                if pipeline.stage3_model is not None and pipeline.stage3_backend == 'xgboost':
                    # XGBoost: Stage3 OOF가 primary
                    stage3_oof_proba = pipeline.stage3_model.oof_predictions
                    if stage3_oof_proba is not None:
                        # OOF가 probability인지 확인
                        if np.min(stage3_oof_proba) >= 0 and np.max(stage3_oof_proba) <= 1:
                            primary_oof = stage3_oof_proba
                            primary_source = 'stage3_xgboost'
                        else:
                            logger.warning(f"  Stage 3 OOF not in [0,1], using chain_or")
                            primary_oof = pf_oof_proba
                            primary_source = 'chain_or'
                    else:
                        primary_oof = pf_oof_proba
                        primary_source = 'chain_or'
                else:
                    # OR: chain rule OOF가 primary
                    primary_oof = pf_oof_proba
                    primary_source = 'chain_or'

                if primary_oof is not None:
                    oof_preds_df = pd.DataFrame({
                        'y_true': y_final_trainval.values,
                        'pf_proba': primary_oof  # threshold selection용 primary!
                    }, index=X_dev.index)  # X_dev.index 사용!

                    # chain_or도 별도로 저장 (비교용)
                    if pf_oof_proba is not None:
                        oof_preds_df['pf_proba_chain_or'] = pf_oof_proba

                    # XGBoost OOF도 별도로 저장 (비교용)
                    if pipeline.stage3_model is not None and pipeline.stage3_backend == 'xgboost':
                        s3_oof = pipeline.stage3_model.oof_predictions
                        if s3_oof is not None:
                            oof_preds_df['pf_proba_stage3'] = s3_oof

                    oof_preds_df.to_csv(paths.stage_oof_predictions(3), encoding='utf-8-sig')
                    logger.info(f"  [OK] Stage 3 OOF predictions saved ({len(oof_preds_df)} samples)")
                    logger.info(f"    Primary OOF score: {primary_source}")

        elif target_type in ['pf_direct', 'direct']:
            # PF Direct 예측
            pf_preds = pipeline.predict(X_test)
            pf_probs = pipeline.predict_proba(X_test)[:, 1]
            pf_preds_df = pd.DataFrame({
                'y_true': y_final_test,
                'y_pred': pf_preds,
                'y_prob': pf_probs
            }, index=X_test.index)
            pf_preds_df.to_csv(paths.pf_predictions, encoding='utf-8-sig')

        logger.info(f"  Predictions saved to {paths.predictions_dir.relative_to(output_dir)}/")

    # ======================
    # 6. 시각화
    # ======================
    # New schema: diagnostics.options.save_feature_importance, fallback to old schema output.save_feature_importance
    save_feature_importance = config.get('diagnostics', {}).get('options', {}).get('save_feature_importance') or \
                              config.get('output', {}).get('save_feature_importance', True)

    if save_feature_importance:
        logger.info("Saving feature importance (CSV only)...")

        if target_type == 'hierarchical':
            # Stage 1 피처 중요도
            for target_name, model in pipeline.stage1_models.items():
                try:
                    importance = model.get_feature_importance()
                    importance.to_csv(
                        paths.stage1_importance(target_name),
                        index=False,
                        encoding='utf-8-sig'
                    )
                except Exception as e:
                    logger.warning(f"  Could not save importance for {target_name}: {e}")

            # Stage 2 피처 중요도
            for label_name, model in pipeline.stage2_models.items():
                try:
                    importance = model.get_feature_importance()
                    importance.to_csv(
                        paths.stage2_importance(label_name),
                        index=False,
                        encoding='utf-8-sig'
                    )
                except Exception as e:
                    logger.warning(f"  Could not save importance for {label_name}: {e}")

            # Stage 3 피처 중요도 (XGBoost combiner)
            if pipeline.stage3_model is not None and pipeline.stage3_backend == 'xgboost':
                try:
                    importance = pipeline.stage3_model.get_feature_importance()
                    importance.to_csv(
                        paths.stage3_importance("PF"),
                        index=False,
                        encoding='utf-8-sig'
                    )
                    logger.info(f"  [OK] Stage 3 feature importance saved")
                except Exception as e:
                    logger.warning(f"  Could not save Stage 3 importance: {e}")

        elif target_type in ['pf_direct', 'direct']:
            # PF Direct 피처 중요도
            for model_name, model in pipeline.pf_models.items():
                try:
                    importance = model.get_feature_importance()
                    importance.to_csv(
                        paths.direct_importance(model_name),
                        index=False,
                        encoding='utf-8-sig'
                    )
                except Exception as e:
                    logger.warning(f"  Could not save importance for {model_name}: {e}")

        logger.info(f"  Feature importance saved to {paths.importance_dir.relative_to(output_dir)}/")

    # Generate core artifacts AFTER all files are saved
    # (Skip in diagnose mode - will be called by diagnostic_mode.py)
    # This ensures experiment_summary.json can collect all generated files
    if mode != "diagnose":
        from src.experiments.experiment_artifacts import generate_all_artifacts

        try:
            # Add mode to run_context
            run_context_with_mode = run_context.copy()
            run_context_with_mode['pipeline_mode'] = mode

            generate_all_artifacts(output_dir, config, all_results, run_context_with_mode)
            logger.info("[OK] Generated experiment artifacts: experiment_summary.json, pf_metrics.csv, pf_importance.csv")
        except Exception as e:
            logger.warning(f"[WARN] Failed to generate experiment artifacts: {e}")
            import traceback
            logger.warning(traceback.format_exc())

    logger.section(f"Experiment '{experiment_name}' Complete!")
    logger.info(f"Results saved to: {output_dir}")

    return {
        'name': experiment_name,
        'type': target_type,
        'status': 'SUCCESS',
        'output_dir': str(output_dir),
        'test_results': test_results,
        'data': all_results.get('data', {}),  # Include data section for diagnostics
        'experiment': all_results.get('experiment', {})  # Include experiment metadata (timestamp, etc.)
    }


