"""
Experiment Artifacts Generator
실험모드에서 생성하는 핵심 아티팩트 (텍스트만)

Generates 3 core artifacts for each experiment:
1. experiment_summary.json - Metadata + PF metrics
2. pf_metrics.csv - PF-level performance metrics
3. pf_importance.csv - PF-level feature importance (common format for hier/direct)
"""

import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional


def write_experiment_summary(
    exp_dir: Path,
    exp_cfg: Dict[str, Any],
    results: Dict[str, Any],
    run_context: Dict[str, Any] = None
) -> None:
    """
    Generate experiment_summary.json (Enhanced v2.0)

    Args:
        exp_dir: Experiment output directory
        exp_cfg: Experiment configuration
        results: Results dict from runner
        run_context: Run context (run_scope, suite_id, run_id, mode, config_path)
    """
    if run_context is None:
        run_context = {}

    # Extract config provenance
    provenance = extract_config_provenance(exp_cfg)

    # Extract architecture (needed for collection functions)
    architecture = results.get("experiment", {}).get("type", "hierarchical")

    # Base experiment metadata
    exp_meta = {
        "experiment_name": exp_cfg["experiment"]["name"],
        "timestamp": results.get("experiment", {}).get("timestamp", ""),
        "architecture": architecture,
        "seed": exp_cfg["experiment"].get("seed"),

        # NEW: Config provenance
        "feature_set": provenance["feature_set"],
        "target_set": provenance["target_set"],
        "model_set": provenance["model_set"],
        "description": provenance["description"],

        # NEW: Run context
        "yaml_type": run_context.get("yaml_type", "experiment"),
        "pipeline_mode": run_context.get("pipeline_mode", "experiment"),
        "pipeline_submode": run_context.get("pipeline_submode"),
        "suite_id": run_context.get("suite_id"),
        "run_id": run_context.get("run_id"),
        "config_path": run_context.get("config_path")
    }

    # Get PF metrics from results (check both 'test' and 'test_results')
    test_results = results.get("test_results", results.get("test", {}))

    # Hierarchical: stage3, Direct: first model key or "pf"
    if "stage3" in test_results:
        pf_metrics = test_results["stage3"]
    else:
        # Direct pipeline: get first model's metrics or "pf" key
        model_keys = [k for k in test_results.keys() if k not in ["stage1", "stage2", "stage3"]]
        if model_keys:
            pf_metrics = test_results[model_keys[0]]
        else:
            pf_metrics = test_results.get("pf", {})

    # Build metrics section
    metrics = {
        "pf_test": pf_metrics
    }

    # NEW: Add train/val metrics if available
    train_val_metrics = extract_train_val_metrics(results)
    if train_val_metrics:
        metrics.update(train_val_metrics)

    # NEW: Extract importance top-N (after pf_importance.csv is generated)
    # Collect importance file paths (structured by stage)
    importance = {}
    try:
        importance = collect_importance_files(exp_dir, architecture)
    except Exception:
        # Importance files may not exist yet, skip
        pass

    # Collect model file paths (structured by stage)
    models = {}
    try:
        models = collect_model_files(exp_dir, architecture)
    except Exception:
        # Model files may not exist yet, skip
        pass

    # Collect all artifacts (complete catalog)
    artifacts = {}
    try:
        artifacts = collect_all_artifacts(exp_dir, architecture)
    except Exception:
        # Fallback to minimal set (search for pf_importance dynamically)
        artifacts = {
            "pf_metrics": "pf_metrics.csv",
            "experiment_results": "experiment_results.json"
        }
        # Find pf_importance file
        for candidate in ["hierarchical_PF_importance.csv", "importance/PF.csv",
                          "direct_PF_importance.csv", "pf_importance.csv"]:
            if (exp_dir / candidate).exists():
                artifacts["pf_importance"] = candidate
                break

    # Diagnostics section populated by diagnostic_mode when diagnostics are run.
    diagnostics = {
        "profile": "none",
        "enabled_modules": [],
        "module_status": {},
        "summary": {
            "calibration": None,
            "subgroup": None,
            "domain_shift": None,
            "signal_strength": None,
            "label_quality": None,
            "error_analysis": None,
            "y_randomization": None,
            "learning_curve": None
        }
    }

    # NEW: Ablation metadata (if ablation is enabled)
    ablation = extract_ablation_metadata(exp_cfg)

    # Assemble final summary
    summary = {
        "experiment": exp_meta,
        "data": results.get("data", {}),
        "ablation": ablation,  # NEW: Ablation metadata
        "metrics": metrics,
        "importance": importance,
        "models": models,
        "diagnostics": diagnostics,
        "artifacts": artifacts,
        "errors": None  # Success (would be populated on failure)
    }

    summary_path = exp_dir / "experiment_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding='utf-8'
    )


def write_pf_metrics(
    exp_dir: Path,
    results: Dict[str, Any]
) -> pd.Series:
    """
    Generate pf_metrics.csv with PF-level performance metrics

    Args:
        exp_dir: Experiment output directory
        results: Results dict from runner

    Returns:
        pd.Series with PF metrics (for suite aggregation)
    """
    # Check both 'test' and 'test_results' keys (runner returns 'test_results')
    test_results = results.get("test_results", results.get("test", {}))

    # Get PF metrics (same logic as write_experiment_summary)
    if "stage3" in test_results:
        pf = test_results["stage3"]
        # nested structure with primary_metrics
        if isinstance(pf, dict) and 'primary_metrics' in pf:
            pf = pf['primary_metrics']
    else:
        model_keys = [k for k in test_results.keys() if k not in ["stage1", "stage2", "stage3"]]
        if model_keys:
            pf = test_results[model_keys[0]]
        else:
            pf = test_results.get("pf", {})

    # Extract key metrics
    row = {
        "balanced_accuracy": pf.get("balanced_accuracy", np.nan),
        "accuracy": pf.get("accuracy", np.nan),
        "f1": pf.get("f1", np.nan),
        "roc_auc": pf.get("roc_auc", np.nan),
        "pr_auc": pf.get("pr_auc", np.nan),
        "precision": pf.get("precision", np.nan),
        "recall": pf.get("recall", np.nan),
    }

    df = pd.DataFrame([row])
    df.to_csv(exp_dir / "pf_metrics.csv", index=False, encoding='utf-8-sig')

    return pd.Series(row)


def compute_alpha_swi(exp_dir: Path) -> Tuple[float, float, float]:
    """
    Compute S/W/I contribution ratios (α_S, α_W, α_I) for hierarchical pipeline

    Formula:
        For each PFFR-positive sample i (PF=1), let A_i = {k ∈ {S,W,I} | k_pred_i = 1}
        Contribution: c_k(i) = 1/|A_i| if k ∈ A_i, else 0
        Total contribution: C_k = Σ_i c_k(i)
        Ratio: α_k = C_k / (C_S + C_W + C_I)

    Args:
        exp_dir: Experiment output directory with predictions CSVs

    Returns:
        (alpha_S, alpha_W, alpha_I) tuple
    """
    stage2_path = exp_dir / "stage2_predictions.csv"
    stage3_path = exp_dir / "stage3_predictions.csv"

    if not stage2_path.exists() or not stage3_path.exists():
        # Fallback to equal weights if files don't exist
        return (1/3, 1/3, 1/3)

    # Read CSVs - first column is index (id)
    stage2 = pd.read_csv(stage2_path, index_col=0)
    stage3 = pd.read_csv(stage3_path, index_col=0)

    # Reset index to get 'id' column
    stage2 = stage2.reset_index().rename(columns={"index": "id"})
    stage3 = stage3.reset_index().rename(columns={"index": "id"})

    # Normalize column names: S/W/I or S_pred/W_pred/I_pred
    col_map = {}
    for col in stage2.columns:
        if col == "S":
            col_map[col] = "S_pred"
        elif col == "W":
            col_map[col] = "W_pred"
        elif col == "I":
            col_map[col] = "I_pred"
    if col_map:
        stage2 = stage2.rename(columns=col_map)

    # Filter PF=1 samples
    pf_positive = stage3[stage3["y_pred"] == 1]

    if len(pf_positive) == 0:
        # No PF=1 samples, return equal weights
        return (1/3, 1/3, 1/3)

    # Merge with stage2 predictions
    df = pf_positive.merge(
        stage2[["id", "S_pred", "W_pred", "I_pred"]],
        on="id",
        how="left"
    )

    C_S = C_W = C_I = 0.0

    for _, row in df.iterrows():
        active = []
        if pd.notna(row.get("S_pred")) and row["S_pred"] == 1:
            active.append("S")
        if pd.notna(row.get("W_pred")) and row["W_pred"] == 1:
            active.append("W")
        if pd.notna(row.get("I_pred")) and row["I_pred"] == 1:
            active.append("I")

        if len(active) == 0:
            continue

        weight = 1.0 / len(active)
        if "S" in active:
            C_S += weight
        if "W" in active:
            C_W += weight
        if "I" in active:
            C_I += weight

    total_C = C_S + C_W + C_I

    if total_C == 0:
        # No valid contributions, return equal weights
        return (1/3, 1/3, 1/3)

    alpha_S = C_S / total_C
    alpha_W = C_W / total_C
    alpha_I = C_I / total_C

    return (alpha_S, alpha_W, alpha_I)


def load_stage2_importance(exp_dir: Path) -> pd.DataFrame:
    """
    Load and merge S/W/I importance CSVs for hierarchical pipeline

    Args:
        exp_dir: Experiment output directory

    Returns:
        DataFrame with columns: feature, imp_S, imp_W, imp_I
    """
    importance_dir = exp_dir / "importance"

    # Check importance/ folder first (new structure)
    s_path = importance_dir / "stage2_S.csv"
    w_path = importance_dir / "stage2_W.csv"
    i_path = importance_dir / "stage2_I.csv"

    # Fallback to old structure (root level)
    if not s_path.exists():
        s_path = exp_dir / "stage2_S_importance.csv"
    if not w_path.exists():
        w_path = exp_dir / "stage2_W_importance.csv"
    if not i_path.exists():
        i_path = exp_dir / "stage2_I_importance.csv"

    s_imp = pd.read_csv(s_path)[["feature", "importance"]].rename(columns={"importance": "imp_S"})
    w_imp = pd.read_csv(w_path)[["feature", "importance"]].rename(columns={"importance": "imp_W"})
    i_imp = pd.read_csv(i_path)[["feature", "importance"]].rename(columns={"importance": "imp_I"})

    imp = (
        s_imp.merge(w_imp, on="feature", how="outer")
        .merge(i_imp, on="feature", how="outer")
        .fillna(0.0)
    )

    return imp


def build_pf_importance_hierarchical(exp_dir: Path) -> None:
    """
    Generate pf_importance.csv for hierarchical pipeline

    Formula: PF_importance(j) = α_S·imp_S(j) + α_W·imp_W(j) + α_I·imp_I(j)

    Args:
        exp_dir: Experiment output directory
    """
    # Load stage2 importance
    imp = load_stage2_importance(exp_dir)

    # Compute alpha weights
    alpha_S, alpha_W, alpha_I = compute_alpha_swi(exp_dir)

    # Weighted combination
    imp["importance"] = (
        alpha_S * imp["imp_S"] +
        alpha_W * imp["imp_W"] +
        alpha_I * imp["imp_I"]
    )

    # Normalize
    total = imp["importance"].abs().sum()
    if total == 0:
        imp["importance_norm"] = 0.0
    else:
        imp["importance_norm"] = imp["importance"].abs() / total

    # Sort and rank
    imp = imp.sort_values("importance_norm", ascending=False).reset_index(drop=True)
    imp["rank"] = np.arange(1, len(imp) + 1)
    imp["source"] = "PF"

    # Select output columns
    out = imp[["feature", "importance", "importance_norm", "rank", "source"]]

    # Save to hierarchical_PF_importance.csv (main file at root for summary)
    out.to_csv(exp_dir / "hierarchical_PF_importance.csv", index=False, encoding='utf-8-sig')

    # Also save to importance/PF.csv for consistency with direct pipeline
    importance_dir = exp_dir / "importance"
    importance_dir.mkdir(exist_ok=True, parents=True)
    out.to_csv(importance_dir / "PF.csv", index=False, encoding='utf-8-sig')


def build_pf_importance_direct(exp_dir: Path) -> None:
    """
    Ensure importance/PF.csv exists for direct pipeline.

    Reads from importance/direct_*.csv and creates importance/PF.csv
    with normalized importance values.

    Args:
        exp_dir: Experiment output directory
    """
    # Check if importance/PF.csv already exists
    importance_dir = exp_dir / "importance"
    pf_csv_path = importance_dir / "PF.csv"

    if pf_csv_path.exists():
        # Already exists, nothing to do
        return

    # Try to find source file in importance/ folder
    possible_paths = [
        importance_dir / "direct_PF.csv",
        importance_dir / "direct_pf.csv",
    ]

    src_path = None
    for path in possible_paths:
        if path.exists():
            src_path = path
            break

    if src_path is None:
        # Try glob pattern for any direct_*.csv in importance/
        matches = list(importance_dir.glob("direct_*.csv"))
        if matches:
            src_path = matches[0]

    if src_path is None or not src_path.exists():
        raise FileNotFoundError(
            f"Could not find direct pipeline importance file in {importance_dir}. "
            f"Tried: {[str(p) for p in possible_paths]}"
        )

    df = pd.read_csv(src_path)

    # Ensure required columns exist
    if "feature" not in df.columns or "importance" not in df.columns:
        raise ValueError(
            f"Importance file {src_path} must have 'feature' and 'importance' columns. "
            f"Found: {df.columns.tolist()}"
        )

    # Normalize
    total = df["importance"].abs().sum()
    if total == 0:
        df["importance_norm"] = 0.0
    else:
        df["importance_norm"] = df["importance"].abs() / total

    # Sort and rank
    df = df.sort_values("importance_norm", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["source"] = "PF"

    # Select output columns and save to importance/PF.csv
    out = df[["feature", "importance", "importance_norm", "rank", "source"]]
    importance_dir.mkdir(exist_ok=True, parents=True)
    out.to_csv(pf_csv_path, index=False, encoding='utf-8-sig')


def build_pf_importance(
    exp_dir: Path,
    exp_cfg: Dict[str, Any],
    results: Dict[str, Any]
) -> None:
    """
    Generate pf_importance.csv (wrapper that dispatches to hier/direct)

    Args:
        exp_dir: Experiment output directory
        exp_cfg: Experiment configuration
        results: Results dict from runner
    """
    # Determine architecture
    arch = results.get("experiment", {}).get("type", "hierarchical")

    if arch == "direct" or arch == "pf_direct":
        build_pf_importance_direct(exp_dir)
    else:
        build_pf_importance_hierarchical(exp_dir)


def generate_all_artifacts(
    exp_dir: Path,
    exp_cfg: Dict[str, Any],
    results: Dict[str, Any],
    run_context: Dict[str, Any] = None
) -> pd.Series:
    """
    Generate all 3 core artifacts for an experiment

    Args:
        exp_dir: Experiment output directory
        exp_cfg: Experiment configuration
        results: Results dict from runner
        run_context: Run context (run_scope, suite_id, run_id, mode, config_path)

    Returns:
        pd.Series with PF metrics (for suite aggregation)
    """
    if run_context is None:
        run_context = {}

    pf_row = None

    # 1. pf_metrics.csv (CRITICAL - must succeed for suite summary)
    try:
        pf_row = write_pf_metrics(exp_dir, results)
    except Exception as e:
        print(f"Warning: Failed to generate pf_metrics.csv: {e}")
        # Create empty row as fallback
        pf_row = pd.Series({
            "balanced_accuracy": np.nan,
            "accuracy": np.nan,
            "f1": np.nan,
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "precision": np.nan,
            "recall": np.nan,
        })

    # 2. pf_importance.csv (non-critical - can fail)
    try:
        build_pf_importance(exp_dir, exp_cfg, results)
    except Exception as e:
        print(f"Warning: Failed to generate pf_importance.csv: {e}")

    # 3. experiment_summary.json (MUST be last to collect all files)
    try:
        write_experiment_summary(exp_dir, exp_cfg, results, run_context)
    except Exception as e:
        print(f"Warning: Failed to generate experiment_summary.json: {e}")

    return pf_row


# ============================================================================
# Helper Functions for Enhanced Metadata (Refactoring 2.0)
# ============================================================================

def extract_ablation_metadata(exp_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract ablation metadata from experiment config.

    Args:
        exp_cfg: Experiment configuration

    Returns:
        Dict with ablation metadata, or None if ablation not enabled
    """
    ablation_runtime = exp_cfg.get("ablation_runtime")

    if not ablation_runtime:
        return None

    kind = ablation_runtime.get("kind", "baseline")

    # Baseline experiments don't need detailed ablation metadata
    if kind == "baseline":
        return {
            "enabled": True,
            "kind": "baseline",
            "is_baseline": True
        }

    # Build ablation metadata for non-baseline experiments
    metadata = {
        "enabled": True,
        "kind": kind,
        "is_baseline": False,
        "mode": ablation_runtime.get("mode"),
        "suffix": ablation_runtime.get("suffix"),
    }

    # Add mode-specific fields
    if kind == "scenario":
        metadata["scenario_id"] = ablation_runtime.get("scenario_id")
        metadata["groups_dropped"] = ablation_runtime.get("groups_selected", [])
        metadata["drop_columns"] = ablation_runtime.get("drop_columns", [])

    elif kind == "powerset":
        metadata["combo_index"] = ablation_runtime.get("combo_index")
        metadata["keep_columns"] = ablation_runtime.get("keep_columns", [])
        metadata["drop_columns"] = ablation_runtime.get("drop_columns", [])
        metadata["always_keep_columns"] = ablation_runtime.get("always_keep_columns", [])

    elif kind == "group_powerset":
        metadata["combo_index"] = ablation_runtime.get("combo_index")
        metadata["groups_selected"] = ablation_runtime.get("groups_selected", [])
        metadata["keep_columns"] = ablation_runtime.get("keep_columns", [])
        metadata["drop_columns"] = ablation_runtime.get("drop_columns", [])

    # Add dropped features count if available
    n_dropped = exp_cfg.get("_ablation_dropped_features")
    if n_dropped is not None:
        metadata["n_features_dropped"] = n_dropped

    return metadata


def extract_config_provenance(exp_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract config provenance: feature_set, target_set, model_set names

    Args:
        exp_cfg: Experiment configuration

    Returns:
        Dict with feature_set, target_set, model_set, description
    """
    provenance = {
        "feature_set": None,
        "target_set": None,
        "model_set": None,
        "description": exp_cfg.get("experiment", {}).get("description", "N/A")
    }

    # Try to extract from experiment name (suite-generated names have format)
    # Example: "suite_4__hierarchical_pf__f-limitied_specified_1__t-hierarchical_S_awgs_IW_fried_PF_computed__m-hier_models_1_xgb_2_xgb"
    exp_name = exp_cfg.get("experiment", {}).get("name", "")

    if "__f-" in exp_name and "__t-" in exp_name and "__m-" in exp_name:
        # Parse from name
        parts = exp_name.split("__")
        for part in parts:
            if part.startswith("f-"):
                provenance["feature_set"] = part[2:]  # Remove "f-" prefix
            elif part.startswith("t-"):
                provenance["target_set"] = part[2:]  # Remove "t-" prefix
            elif part.startswith("m-"):
                provenance["model_set"] = part[2:]  # Remove "m-" prefix

    # Fallback: try to infer from config structure
    if provenance["feature_set"] is None:
        # Try data.features metadata if available
        provenance["feature_set"] = exp_cfg.get("data", {}).get("features", {}).get("_set_name", "unknown")

    if provenance["target_set"] is None:
        # Try data.targets metadata
        provenance["target_set"] = exp_cfg.get("data", {}).get("targets", {}).get("_set_name", "unknown")

    if provenance["model_set"] is None:
        # Try models metadata
        provenance["model_set"] = exp_cfg.get("models", {}).get("_set_name", "unknown")

    return provenance


def extract_model_configs(exp_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract model hyperparameters from config

    Args:
        exp_cfg: Experiment configuration

    Returns:
        Dict with model configs organized by stage/type
    """
    models_cfg = {}

    # Get models list from config
    models_list = exp_cfg.get("models", {})
    if isinstance(models_list, list):
        # Old format: list of model dicts
        for model in models_list:
            stage = model.get("stage", "unknown")
            target = model.get("target", "unknown")

            if stage not in models_cfg:
                models_cfg[stage] = {}

            models_cfg[stage][target] = {
                "backend": model.get("type", "unknown"),
                "trainer": model.get("trainer", "simple"),
                "hyperparameters": model.get("params", {})
            }

    elif isinstance(models_list, dict):
        # New format: dict with models structure
        if "models" in models_list:
            # Nested models structure
            for stage, stage_models in models_list["models"].items():
                models_cfg[stage] = {}
                for target, model_cfg in stage_models.items():
                    models_cfg[stage][target] = {
                        "backend": model_cfg.get("backend", "unknown"),
                        "trainer": model_cfg.get("trainer", "simple"),
                        "hyperparameters": model_cfg.get("model_params", {})
                    }

    return models_cfg


def aggregate_importance_top_n(exp_dir: Path, n: int = 10) -> Dict[str, Any]:
    """
    Read importance CSVs and extract top-N features

    Args:
        exp_dir: Experiment output directory
        n: Number of top features to include

    Returns:
        Dict with top-N importance for PF and (optionally) stages
    """
    importance = {}

    # PF importance (always present)
    pf_imp_path = exp_dir / "pf_importance.csv"
    if pf_imp_path.exists():
        df = pd.read_csv(pf_imp_path)
        top_n_rows = df.head(n)
        importance["pf"] = {
            "top_n": [
                {
                    "feature": row["feature"],
                    "importance": float(row["importance_norm"]),
                    "rank": int(row["rank"])
                }
                for _, row in top_n_rows.iterrows()
            ]
        }

    # Stage1 importance (hierarchical only)
    stage1_files = list(exp_dir.glob("stage1_*_importance.csv"))
    if stage1_files:
        importance["stage1"] = {}
        for file_path in stage1_files:
            # Extract target name from filename
            # Format: stage1_<target>_importance.csv
            target = file_path.stem.replace("stage1_", "").replace("_importance", "")
            df = pd.read_csv(file_path)
            if "importance" in df.columns:
                df = df.sort_values("importance", ascending=False).head(n)
                importance["stage1"][target] = {
                    "top_n": [
                        {
                            "feature": row["feature"],
                            "importance": float(row["importance"]),
                            "rank": idx + 1
                        }
                        for idx, (_, row) in enumerate(df.iterrows())
                    ]
                }

    # Stage2 importance (hierarchical only)
    stage2_files = list(exp_dir.glob("stage2_*_importance.csv"))
    if stage2_files:
        importance["stage2"] = {}
        for file_path in stage2_files:
            # Extract label name from filename
            # Format: stage2_<label>_importance.csv
            label = file_path.stem.replace("stage2_", "").replace("_importance", "")
            df = pd.read_csv(file_path)
            if "importance" in df.columns:
                df = df.sort_values("importance", ascending=False).head(n)
                importance["stage2"][label] = {
                    "top_n": [
                        {
                            "feature": row["feature"],
                            "importance": float(row["importance"]),
                            "rank": idx + 1
                        }
                        for idx, (_, row) in enumerate(df.iterrows())
                    ]
                }

    return importance


def extract_train_val_metrics(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract train/val metrics from results

    Args:
        results: Results dict from runner

    Returns:
        Dict with train/val metrics organized by stage
    """
    metrics = {}

    # For hierarchical: stage1_train_val, stage2_train_val in results
    if "stage1_train_val" in results:
        # Stage1 train/val metrics
        stage1 = results["stage1_train_val"]
        metrics["stage1_train"] = {}
        metrics["stage1_val"] = {}

        for target, target_metrics in stage1.items():
            if "train" in target_metrics:
                metrics["stage1_train"][target] = target_metrics["train"]
            if "val" in target_metrics:
                metrics["stage1_val"][target] = target_metrics["val"]

    if "stage2_train_val" in results:
        # Stage2 train/val metrics
        stage2 = results["stage2_train_val"]
        metrics["stage2_train"] = {}
        metrics["stage2_val"] = {}

        for label, label_metrics in stage2.items():
            if "train" in label_metrics:
                metrics["stage2_train"][label] = label_metrics["train"]
            if "val" in label_metrics:
                metrics["stage2_val"][label] = label_metrics["val"]

    # For direct: might have train/val in results directly
    # (This depends on runner implementation - might not be available yet)

    return metrics


def collect_importance_files(exp_dir: Path, architecture: str) -> Dict[str, Any]:
    """
    Collect importance file paths and structure them by stage

    Args:
        exp_dir: Experiment directory path
        architecture: 'hierarchical' or 'direct'

    Returns:
        Dict with importance file paths organized by stage
    """
    importance = {}
    importance_dir = exp_dir / "importance"

    # PF-level importance (in importance/ folder)
    pf_importance_path = importance_dir / "PF.csv"
    if pf_importance_path.exists():
        importance["pf"] = "importance/PF.csv"

    if architecture == "hierarchical":
        # Stage1 importance files (importance/stage1_*.csv)
        stage1_files = list(importance_dir.glob("stage1_*.csv"))
        if stage1_files:
            importance["stage1"] = {}
            for file_path in stage1_files:
                # Extract target name: stage1_<target>.csv
                target = file_path.stem.replace("stage1_", "")
                importance["stage1"][target] = f"importance/{file_path.name}"

        # Stage2 importance files (importance/stage2_*.csv)
        stage2_files = list(importance_dir.glob("stage2_*.csv"))
        if stage2_files:
            importance["stage2"] = {}
            for file_path in stage2_files:
                # Extract label name: stage2_<label>.csv
                label = file_path.stem.replace("stage2_", "")
                importance["stage2"][label] = f"importance/{file_path.name}"

    elif architecture == "direct":
        # Direct importance files (importance/direct_*.csv)
        direct_files = list(importance_dir.glob("direct_*.csv"))
        if direct_files:
            importance["direct"] = {}
            for file_path in direct_files:
                model_name = file_path.stem.replace("direct_", "")
                importance["direct"][model_name] = f"importance/{file_path.name}"

    return importance


def collect_model_files(exp_dir: Path, architecture: str) -> Dict[str, Any]:
    """
    Collect model file paths and structure them by stage

    Args:
        exp_dir: Experiment directory path
        architecture: 'hierarchical' or 'direct'

    Returns:
        Dict with model file paths organized by stage
    """
    models = {}
    models_dir = exp_dir / "models"

    if architecture == "hierarchical":
        # Stage1 models (models/stage1/)
        stage1_models_dir = models_dir / "stage1"
        if stage1_models_dir.exists():
            models["stage1"] = {}
            for pkl_file in stage1_models_dir.glob("*.pkl"):
                target = pkl_file.stem  # e.g., speed_pws_mps
                json_file = pkl_file.with_suffix(".json")
                models["stage1"][target] = {
                    "model": f"models/stage1/{pkl_file.name}",
                    "metadata": f"models/stage1/{json_file.name}" if json_file.exists() else None
                }

        # Stage2 models (models/stage2/)
        stage2_models_dir = models_dir / "stage2"
        if stage2_models_dir.exists():
            models["stage2"] = {}
            for pkl_file in stage2_models_dir.glob("*.pkl"):
                label = pkl_file.stem  # e.g., S, W, I
                json_file = pkl_file.with_suffix(".json")
                models["stage2"][label] = {
                    "model": f"models/stage2/{pkl_file.name}",
                    "metadata": f"models/stage2/{json_file.name}" if json_file.exists() else None
                }

    elif architecture == "direct":
        # Direct PFFR model (models/pf_direct/)
        pf_models_dir = models_dir / "pf_direct"
        if pf_models_dir.exists():
            pkl_files = list(pf_models_dir.glob("*.pkl"))
            if pkl_files:
                pkl_file = pkl_files[0]  # Usually just one PFFR model
                json_file = pkl_file.with_suffix(".json")
                models["pf"] = {
                    "model": f"models/pf_direct/{pkl_file.name}",
                    "metadata": f"models/pf_direct/{json_file.name}" if json_file.exists() else None
                }

    return models


def collect_all_artifacts(exp_dir: Path, architecture: str) -> Dict[str, str]:
    """
    Collect all artifact file paths in experiment directory

    Args:
        exp_dir: Experiment directory path
        architecture: 'hierarchical' or 'direct'

    Returns:
        Dict mapping artifact name to relative file path
    """
    artifacts = {}

    # Core artifacts (always present)
    core_files = {
        "pf_metrics": "pf_metrics.csv",
        "experiment_results": "experiment_results.json"
    }

    for name, filename in core_files.items():
        if (exp_dir / filename).exists():
            artifacts[name] = filename

    # PF importance file (architecture-specific)
    if architecture == "hierarchical":
        pf_imp_candidates = [
            "hierarchical_PF_importance.csv",
            "importance/PF.csv",
            "pf_importance.csv",
        ]
    else:
        pf_imp_candidates = [
            "importance/PF.csv",
            "direct_PF_importance.csv",
            "pf_importance.csv",
        ]

    for candidate in pf_imp_candidates:
        if (exp_dir / candidate).exists():
            artifacts["pf_importance"] = candidate
            break

    if architecture == "hierarchical":
        # Predictions
        predictions_files = {
            "stage1_predictions": "stage1_predictions.csv",
            "stage2_predictions": "stage2_predictions.csv",
            "stage3_predictions": "stage3_predictions.csv",
            "pf_predictions": "pf_predictions.csv"
        }

        for name, filename in predictions_files.items():
            if (exp_dir / filename).exists():
                artifacts[name] = filename

        # Importance files
        for imp_file in exp_dir.glob("stage1_*_importance.csv"):
            artifacts[imp_file.stem] = imp_file.name

        for imp_file in exp_dir.glob("stage2_*_importance.csv"):
            artifacts[imp_file.stem] = imp_file.name

    elif architecture == "direct":
        # Direct PFFR predictions
        pf_pred_file = exp_dir / "pf_predictions.csv"
        if pf_pred_file.exists():
            artifacts["pf_predictions"] = "pf_predictions.csv"

    return artifacts


def update_experiment_summary_with_diagnostics(
    exp_dir: Path,
    diag_cfg: Dict[str, Any],
    diag_summary: Dict[str, Any]
) -> None:
    """
    Update experiment_summary.json with diagnostics results

    Args:
        exp_dir: Experiment output directory
        diag_cfg: Diagnostics configuration (from resolve_diagnostics_config)
        diag_summary: Diagnostics summary (from run_all_diagnostics)
    """
    summary_path = exp_dir / "experiment_summary.json"

    if not summary_path.exists():
        raise FileNotFoundError(
            f"experiment_summary.json not found in {exp_dir}. "
            "Must call write_experiment_summary() before updating diagnostics."
        )

    # Load existing summary
    with open(summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)

    # Update diagnostics section
    enabled_modules = [m for m, enabled in diag_cfg['modules'].items() if enabled]

    summary['diagnostics'] = {
        "profile": diag_cfg['profile'],
        "enabled_modules": enabled_modules,
        "module_status": diag_summary.get('module_status', {}),
        "summary": diag_summary.get('summary', {})
    }

    # Save updated summary
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


# ============================================================================
# Features Used JSON
# ============================================================================

def extract_set_name_from_experiment_name(exp_name: str, set_type: str) -> Optional[str]:
    """
    Extract feature_set/target_set/model_set name from experiment name.

    Experiment name format: ...__f-{feature_set}__t-{target_set}__m-{model_set}__...

    Args:
        exp_name: Full experiment name
        set_type: 'f' for feature_set, 't' for target_set, 'm' for model_set

    Returns:
        Extracted set name or None if not found
    """
    # Pattern: __f-xxx__ or __t-xxx__ or __m-xxx__
    pattern = rf"__{set_type}-([^_]+(?:_[^_]+)*)__"
    match = re.search(pattern, exp_name)
    if match:
        return match.group(1)

    # Fallback: try simpler pattern at end of string
    pattern_end = rf"__{set_type}-([^_]+(?:_[^_]+)*)$"
    match = re.search(pattern_end, exp_name)
    if match:
        return match.group(1)

    return None


def extract_set_name(config: Dict[str, Any], set_type: str) -> Optional[str]:
    """
    Extract feature_set/target_set/model_set name from config.

    Args:
        config: Experiment configuration
        set_type: 'feature', 'target', or 'model'

    Returns:
        Extracted set name or None
    """
    # 1. Try _provenance first
    provenance = config.get('_provenance', {})
    if provenance.get(f'{set_type}_set'):
        return provenance[f'{set_type}_set']

    # 2. Try to parse from experiment name
    exp_name = config.get('experiment', {}).get('name', '')
    prefix_map = {'feature': 'f', 'target': 't', 'model': 'm'}
    prefix = prefix_map.get(set_type)
    if prefix:
        name = extract_set_name_from_experiment_name(exp_name, prefix)
        if name:
            return name

    # 3. Try metadata in data config
    if set_type == 'feature':
        return config.get('data', {}).get('features', {}).get('_set_name')
    elif set_type == 'target':
        return config.get('data', {}).get('targets', {}).get('_set_name')
    elif set_type == 'model':
        return config.get('models', {}).get('_set_name')

    return None


def save_features_used_json(
    out_dir: Path,
    config: Dict[str, Any],
    features_used: List[str],
    original_columns: List[str],
    ablation_result: Optional[Dict[str, Any]] = None
) -> Path:
    """
    Generate features_used.json for an experiment.

    Records:
    - Final feature list after all filtering (feature_set + ablation)
    - Ablation metadata including F vs A matching results

    Args:
        out_dir: Experiment output directory
        config: Experiment configuration
        features_used: Final feature list (after ablation)
        original_columns: Original feature list (before ablation)
        ablation_result: Result from apply_ablation_to_features() or None

    Returns:
        Path to generated JSON file
    """
    out_dir = Path(out_dir)

    # 1. Build meta section
    meta = {
        "experiment_id": config.get('experiment', {}).get('name', 'unknown'),
        "feature_set": extract_set_name(config, 'feature'),
        "target_set": extract_set_name(config, 'target'),
        "model_set": extract_set_name(config, 'model'),
        "seed": config.get('experiment', {}).get('seed')
    }

    # 2. Build ablation section
    ablation = None
    ablation_runtime = config.get('ablation_runtime')

    if ablation_runtime and ablation_runtime.get('kind') != 'baseline':
        # Get ablation groups from config for groups_affected calculation
        ablation_groups = config.get('advanced', {}).get('ablation', {}).get('groups', {})

        # Get groups requested
        groups_requested = ablation_runtime.get('groups_selected', [])

        # Get columns matched (from ablation_result or ablation_runtime)
        columns_matched = []
        columns_specified = []
        n_columns_specified = 0
        n_columns_matched = 0
        effective = False
        treat_as = ablation_runtime.get('treat_as', 'drop')

        if ablation_result:
            columns_matched = ablation_result.get('columns_matched', [])
            columns_specified = ablation_result.get('columns_specified', [])
            n_columns_specified = ablation_result.get('n_columns_specified', 0)
            n_columns_matched = ablation_result.get('n_columns_matched', 0)
            effective = ablation_result.get('effective', False)
            treat_as = ablation_result.get('treat_as', treat_as)
        else:
            # Fallback: get from ablation_runtime
            columns_specified = ablation_runtime.get('columns_specified', [])
            if not columns_specified:
                columns_specified = (
                    ablation_runtime.get('drop_columns') or
                    ablation_runtime.get('keep_columns') or
                    []
                )
            n_columns_specified = len(columns_specified)

            # Calculate columns_matched from original_columns
            original_set = set(original_columns)
            columns_matched = [c for c in columns_specified if c in original_set]
            n_columns_matched = len(columns_matched)
            effective = n_columns_matched > 0

        # Calculate groups_affected: groups that have at least one matched column
        matched_set = set(columns_matched)
        groups_affected = []
        for group_name in groups_requested:
            group_cols = ablation_groups.get(group_name, [])
            if any(c in matched_set for c in group_cols):
                groups_affected.append(group_name)

        # Get actual dropped columns (unambiguous regardless of treat_as)
        columns_ablated = []
        if ablation_result:
            columns_ablated = ablation_result.get('dropped_columns', [])
        else:
            # Fallback: calculate from treat_as mode
            if treat_as == 'drop':
                columns_ablated = columns_matched
            elif treat_as == 'keep':
                # Would need original_columns to calculate, but we have it
                original_set = set(original_columns)
                keep_set = set(columns_matched)
                columns_ablated = [c for c in original_columns if c in original_set - keep_set]

        # Get always_keep_columns from ablation_runtime
        always_keep_columns = ablation_runtime.get('always_keep_columns', [])

        ablation = {
            "enabled": True,
            "mode": ablation_runtime.get('mode'),
            "treat_as": treat_as,
            "effective": effective,
            "groups_requested": groups_requested,
            "groups_affected": groups_affected,
            "columns_specified": columns_specified,
            "columns_matched": columns_matched,
            "columns_ablated": columns_ablated,
            "always_keep_columns": always_keep_columns,
            "n_columns_specified": n_columns_specified,
            "n_columns_matched": n_columns_matched,
            "n_columns_ablated": len(columns_ablated),
            "n_always_keep": len(always_keep_columns)
        }

    # 3. Build final JSON structure
    result = {
        "meta": meta,
        "features_used": features_used,
        "n_features_used": len(features_used),
        "ablation": ablation
    }

    # 4. Save JSON
    output_path = out_dir / "features_used.json"
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding='utf-8'
    )

    return output_path

