"""
Diagnostics orchestrator for the public suite.

Only threshold operating-point analysis and SHAP diagnostics are exposed.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ..utils.logger import get_logger
from .config import DIAGNOSTIC_MODULES
from .threshold_analysis import run_threshold_analysis
from .shap_analysis import run_shap_diagnostics


def _is_module_enabled(module_cfg: Any) -> bool:
    """Return whether a diagnostics module config is enabled."""
    if isinstance(module_cfg, dict):
        return bool(module_cfg.get("enabled", False))
    return bool(module_cfg)


def run_all_diagnostics(
    exp_dir: Path,
    exp_cfg: Dict[str, Any],
    results: Dict[str, Any],
    preds: Dict[str, pd.DataFrame],
    demographics_df: Optional[pd.DataFrame] = None,
    X_train: Optional[pd.DataFrame] = None,
    X_test: Optional[pd.DataFrame] = None,
    y_train: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    diag_cfg: Optional[Dict[str, Any]] = None,
    X_dev: Optional[pd.DataFrame] = None,
    y_dev: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Run the enabled experiment diagnostics and write diagnostics_summary.json locally.
    """
    logger = get_logger("DiagnosticsOrchestrator")
    exp_dir = Path(exp_dir)

    if diag_cfg is None:
        diag_cfg = {"profile": "none", "modules": {m: False for m in DIAGNOSTIC_MODULES}}

    modules = diag_cfg.get("modules", {})
    profile = diag_cfg.get("profile", "none")
    enabled_modules = [m for m, cfg in modules.items() if _is_module_enabled(cfg)]

    logger.info("=" * 80)
    logger.info(f"Running Diagnostics (Profile: {profile})")
    logger.info("=" * 80)
    logger.info(f"Enabled modules: {enabled_modules}")

    module_status: Dict[str, str] = {}
    summary: Dict[str, Any] = {m: None for m in DIAGNOSTIC_MODULES}

    diag_dir = exp_dir / "diagnostics"
    diag_dir.mkdir(exist_ok=True, parents=True)

    th_cfg = modules.get("threshold_analysis", {})
    if _is_module_enabled(th_cfg):
        logger.info("\n[1/2] Threshold / Operating Point Analysis")
        try:
            pf_test = preds.get("pf_test")
            if pf_test is not None and len(pf_test) > 0:
                missing_cols = [c for c in ("y_true", "pf_proba") if c not in pf_test.columns]
                if missing_cols:
                    module_status["threshold_analysis"] = (
                        f"skipped: missing required prediction columns {missing_cols}"
                    )
                    logger.warning(
                        "  Skipped: missing required prediction columns "
                        f"{missing_cols}"
                    )
                else:
                    th_result = run_threshold_analysis(
                        preds_df_test=pf_test,
                        preds_df_oof=preds.get("pf_oof"),
                        output_dir=exp_dir,
                        th_cfg=th_cfg if isinstance(th_cfg, dict) else {},
                        y_true_col="y_true",
                        y_proba_col="pf_proba",
                    )
                    summary["threshold_analysis"] = th_result.get("summary", {})
                    module_status["threshold_analysis"] = th_result.get("status", "success")
            else:
                module_status["threshold_analysis"] = "skipped: no test predictions available"
                logger.warning("  Skipped: No test predictions")
        except Exception as exc:
            summary["threshold_analysis"] = {}
            module_status["threshold_analysis"] = f"error: {exc}"
            logger.warning(f"  Threshold analysis failed: {exc}")

    shap_cfg = modules.get("shap", {})
    if _is_module_enabled(shap_cfg):
        logger.info("\n[2/2] SHAP Analysis")
        try:
            pf_test = preds.get("pf_test")
            if X_test is not None and pf_test is not None and len(pf_test) > 0:
                target_type = exp_cfg.get("data", {}).get("targets", {}).get("type", "hierarchical")
                pf_proba = pf_test.get("pf_proba")
                y_test_pf = y_test
                if y_test_pf is None and "y_true" in pf_test.columns:
                    y_test_pf = pf_test["y_true"].values

                shap_result = run_shap_diagnostics(
                    exp_dir=exp_dir,
                    X_test=X_test,
                    y_test=y_test_pf,
                    pf_proba=pf_proba,
                    target_type=target_type,
                    config=shap_cfg if isinstance(shap_cfg, dict) else {},
                    X_dev=X_dev,
                    y_dev=y_dev,
                    exp_cfg=exp_cfg,
                )

                summary["shap"] = shap_result
                status = shap_result.get("status")
                module_status["shap"] = status if status else (
                    "success" if shap_result.get("enabled") else "disabled"
                )

                selection = shap_result.get("selection_split", {})
                if selection.get("status") == "success":
                    logger.info(
                        f"  Selection split SHAP complete: {selection.get('n_seeds', 0)} seeds"
                    )
            else:
                module_status["shap"] = "skipped: no test features or predictions available"
                logger.warning("  Skipped: No test features or predictions")
        except Exception as exc:
            summary["shap"] = {}
            module_status["shap"] = f"error: {exc}"
            logger.warning(f"  SHAP analysis failed: {exc}")

    diagnostics_summary = {
        "profile": profile,
        "modules": modules,
        "module_status": module_status,
        "summary": summary,
    }

    summary_path = exp_dir / "diagnostics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(diagnostics_summary, f, indent=2, ensure_ascii=False)

    logger.info(f"\n[OK] Diagnostics summary saved: {summary_path}")
    logger.info("=" * 80)

    return diagnostics_summary

