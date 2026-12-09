"""
Diagnostic Mode Runner

`--mode diagnose` 실행 시 사용되는 진단 모드 러너

Experiment 모드와 동일한 방식으로 학습/평가를 수행하되,
추가로 comprehensive diagnostics를 실행하고 결과를 diagnose/ 디렉토리에 저장합니다.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Union

from .runner import run_experiment
from ..experiments.experiment_artifacts import (
    generate_all_artifacts,
    write_pf_metrics,
    update_experiment_summary_with_diagnostics
)
from ..diagnostics.diagnostics_orchestrator import run_all_diagnostics
from ..diagnostics.config import resolve_diagnostics_config
from ..utils.logger import get_logger

# Suite-level summary 생성용 imports (run_diagnose_suite에서 사용)
from .suite_runner import generate_run_summary, generate_enhanced_suite_summary
from .robustness_summary import build_suite_robustness_summary
from .ablation_summary import (
    build_suite_ablation_summary,
    build_suite_ablation_features_json,
    build_suite_ablation_selection_summary
)


def run_diagnose_experiment(
    exp_cfg: Dict[str, Any],
    exp_dir: Path,
    run_context: Dict[str, Any] = None
) -> pd.Series:
    """
    단일 experiment의 진단 실행

    Args:
        exp_cfg: Experiment configuration (fully resolved)
        exp_dir: 실험 출력 디렉토리
        run_context: Run context (run_scope, suite_id, run_id, mode, config_path)

    Returns:
        Suite-level summary row (pd.Series)
    """
    logger = get_logger("DiagnoseExperiment")

    exp_name = exp_cfg['experiment']['name']
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 100)
    logger.info(f"Diagnose Mode: {exp_name}")
    logger.info("=" * 100)

    # Build run_context if not provided
    if run_context is None:
        run_context = {
            'yaml_type': 'experiment',
            'pipeline_mode': 'diagnose',
            'pipeline_submode': None
        }

    # ========================================
    # 1. Run experiment (학습/평가)
    # ========================================
    logger.info("\n[Step 1] Training and Evaluation")

    results = run_experiment(
        config=exp_cfg,
        output_dir=exp_dir,
        logger_name=f"Diagnose_{exp_name}",
        mode="diagnose",  # Enable diagnostics
        run_context=run_context
    )

    # ========================================
    # 2. Generate basic artifacts (재사용)
    # ========================================
    logger.info("\n[Step 2] Generating Basic Artifacts")

    # Get pf_row directly from generate_all_artifacts()
    pf_row_from_artifacts = None
    try:
        # experiment_summary.json, pf_metrics.csv, pf_importance.csv 생성
        pf_row_from_artifacts = generate_all_artifacts(exp_dir, exp_cfg, results, run_context)
        logger.info("  [OK] Generated: experiment_summary.json, pf_metrics.csv, pf_importance.csv")
    except Exception as e:
        logger.warning(f"  [WARN] Failed to generate basic artifacts: {e}")

    # ========================================
    # 3. Collect predictions for diagnostics
    # ========================================
    logger.info("\n[Step 3] Collecting Predictions")

    # Experiment diagnostics use the prediction files written by runner.py.

    try:
        # Test predictions 로드 (new structure: predictions/)
        target_type = exp_cfg['data']['targets'].get('type', 'hierarchical')
        predictions_dir = exp_dir / "predictions"

        if target_type == 'hierarchical':
            # Hierarchical: stage3_predictions.csv에서 PFFR 예측 로드
            pf_test_path = predictions_dir / "stage3_predictions.csv"
        else:
            # Direct: pf_predictions.csv에서 로드
            pf_test_path = predictions_dir / "pf_predictions.csv"

        if pf_test_path.exists():
            # Load predictions with index as patient ID
            pf_test = pd.read_csv(pf_test_path, index_col=0)
            # Reset index to create 'no' column for merging with demographics
            pf_test = pf_test.reset_index()
            pf_test = pf_test.rename(columns={'index': 'no'})

            # Hierarchical의 경우 pf_proba 처리
            if target_type == 'hierarchical':
                # Stage 3 CSV에 y_proba 컬럼이 있으면 그대로 사용 (최적화!)
                if 'y_proba' in pf_test.columns:
                    pf_test['pf_proba'] = pf_test['y_proba']
                    logger.info("  [OK] Using y_proba from stage3_predictions.csv")
                else:
                    # 없으면 Stage 2에서 재계산 (fallback)
                    logger.info("  [INFO] y_proba not in stage3_predictions.csv, calculating from Stage 2...")
                    stage2_path = predictions_dir / "stage2_predictions.csv"
                    if stage2_path.exists():
                        stage2_df = pd.read_csv(stage2_path)

                        # 확률 컬럼 우선 사용, 없으면 binary 예측값을 float 변환
                        p_s = stage2_df.get('S_proba')
                        p_w = stage2_df.get('W_proba')
                        p_i = stage2_df.get('I_proba')

                        proba_missing = False
                        if p_s is None:
                            p_s = stage2_df.get('S', 0.5).astype(float)
                            proba_missing = True
                        if p_w is None:
                            p_w = stage2_df.get('W', 0.5).astype(float)
                            proba_missing = True
                        if p_i is None:
                            p_i = stage2_df.get('I', 0.5).astype(float)
                            proba_missing = True

                        # PF_prob = 1 - (1-p_S)(1-p_W)(1-p_I)
                        pf_test['pf_proba'] = 1 - (1 - p_s) * (1 - p_w) * (1 - p_i)
                        pf_test['_proba_missing'] = proba_missing  # 메타데이터
                    else:
                        logger.warning(
                            "  [WARN] Stage 2 predictions not found; "
                            "threshold analysis will be skipped"
                        )

            else:
                # Direct: y_prob -> pf_proba로 rename
                if 'y_prob' in pf_test.columns:
                    pf_test['pf_proba'] = pf_test['y_prob']
                else:
                    logger.warning(
                        "  [WARN] y_prob column not found; "
                        "threshold analysis will be skipped"
                    )

            preds = {'pf_test': pf_test}
            logger.info(f"  [OK] Loaded test predictions: {len(pf_test)} samples")

            # ========================================
            # 3.1 Load OOF predictions for threshold selection
            # ========================================
            try:
                if target_type == 'hierarchical':
                    oof_path = predictions_dir / "stage3_oof_predictions.csv"
                else:
                    oof_path = predictions_dir / "pf_oof_predictions.csv"

                if oof_path.exists():
                    pf_oof = pd.read_csv(oof_path, index_col=0)
                    pf_oof = pf_oof.reset_index()
                    pf_oof = pf_oof.rename(columns={'index': 'no'})
                    # OOF uses 'y_proba' column, map to 'pf_proba' for threshold_analysis
                    if 'y_proba' in pf_oof.columns and 'pf_proba' not in pf_oof.columns:
                        pf_oof['pf_proba'] = pf_oof['y_proba']
                    preds['pf_oof'] = pf_oof
                    logger.info(f"  [OK] Loaded OOF predictions: {len(pf_oof)} samples (for threshold selection)")
                else:
                    logger.info("  [INFO] OOF predictions not found - threshold selection will use TEST")
            except Exception as e:
                logger.warning(f"  [WARN] Failed to load OOF predictions: {e}")

        else:
            preds = {}
            logger.warning(f"  [WARN] Predictions file not found: {pf_test_path}")

    except Exception as e:
        logger.warning(f"  [WARN] Failed to load predictions: {e}")
        preds = {}

    # ========================================
    # 4. Load demographics for subgroup analysis
    # ========================================
    logger.info("\n[Step 4] Loading Demographics")

    try:
        # Demographics 파일 경로는 config에서 추출
        demographics_df = None

        # Feature sources에서 demographics.parquet 찾기
        feature_sources = exp_cfg['data']['features'].get('sources', [])
        for source in feature_sources:
            path = Path(source['path'])
            if 'demographics' in path.name:
                demographics_df = pd.read_parquet(path)
                logger.info(f"  [OK] Loaded demographics: {len(demographics_df)} samples, {len(demographics_df.columns)} columns")
                break

        if demographics_df is None:
            logger.warning("  [WARN] Demographics not found in feature sources")

    except Exception as e:
        logger.warning(f"  [WARN] Failed to load demographics: {e}")
        demographics_df = None

    # ========================================
    # 5. Resolve diagnostics configuration
    # ========================================
    logger.info("\n[Step 5] Resolving Diagnostics Configuration")

    try:
        diag_cfg = resolve_diagnostics_config(exp_cfg)
        logger.info(f"  [OK] Profile: {diag_cfg['profile']}")
        enabled_modules = [m for m, enabled in diag_cfg['modules'].items() if enabled]
        logger.info(f"  [OK] Enabled modules: {enabled_modules}")
    except Exception as e:
        logger.error(f"  [FAIL] Failed to resolve diagnostics config: {e}")
        diag_cfg = {"profile": "none", "modules": {}}

    # ========================================
    # 6. Load feature matrices for diagnostics
    # ========================================
    logger.info("\n[Step 6] Loading Feature Matrices")

    X_train = None
    X_val = None
    X_test = None
    y_train = None
    y_val = None
    y_test = None
    X_dev = None  # train + val for selection_split
    y_dev = None

    try:
        # Load X_train, X_val, X_test (saved as Parquet in runner.py - new structure: data/)
        data_dir = exp_dir / "data"
        X_train_path = data_dir / "X_train.parquet"
        X_val_path = data_dir / "X_val.parquet"
        X_test_path = data_dir / "X_test.parquet"
        y_train_path = data_dir / "y_train.parquet"
        y_val_path = data_dir / "y_val.parquet"
        y_test_path = data_dir / "y_test.parquet"

        if X_train_path.exists():
            X_train = pd.read_parquet(X_train_path)
            logger.info(f"  [OK] Loaded X_train: {X_train.shape}")

        if X_val_path.exists():
            X_val = pd.read_parquet(X_val_path)
            logger.info(f"  [OK] Loaded X_val: {X_val.shape}")

        if X_test_path.exists():
            X_test = pd.read_parquet(X_test_path)
            logger.info(f"  [OK] Loaded X_test: {X_test.shape}")

        if y_train_path.exists():
            y_train_df = pd.read_parquet(y_train_path)
            y_train = y_train_df['target'].values
            logger.info(f"  [OK] Loaded y_train: {len(y_train)} samples")

        if y_val_path.exists():
            y_val_df = pd.read_parquet(y_val_path)
            y_val = y_val_df['target'].values
            logger.info(f"  [OK] Loaded y_val: {len(y_val)} samples")

        if y_test_path.exists():
            y_test_df = pd.read_parquet(y_test_path)
            y_test = y_test_df['target'].values
            logger.info(f"  [OK] Loaded y_test: {len(y_test)} samples")

        # Create X_dev, y_dev (train + val) for selection_split SHAP
        # Preserve original indices for proper alignment with targets
        if X_train is not None and X_val is not None:
            X_dev = pd.concat([X_train, X_val])  # Keep original indices
            logger.info(f"  [OK] Created X_dev (train+val): {X_dev.shape}")
        if y_train is not None and y_val is not None:
            import numpy as np
            y_dev = np.concatenate([y_train, y_val])
            logger.info(f"  [OK] Created y_dev (train+val): {len(y_dev)} samples")

        if X_train is None and X_test is None:
            logger.warning("  [WARN] Feature matrices not found in data/ (domain_shift will be skipped)")

    except Exception as e:
        logger.warning(f"  [WARN] Failed to load feature matrices: {e}")

    # ========================================
    # 7. Run comprehensive diagnostics
    # ========================================
    logger.info("\n[Step 7] Running Comprehensive Diagnostics")

    try:
        diag_summary = run_all_diagnostics(
            exp_dir=exp_dir,
            exp_cfg=exp_cfg,
            results=results,
            preds=preds,
            demographics_df=demographics_df,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            diag_cfg=diag_cfg,
            X_dev=X_dev,  # train + val for selection_split SHAP
            y_dev=y_dev
        )

        # proba_missing 플래그 추가 (hierarchical only)
        if target_type == 'hierarchical' and 'pf_test' in preds:
            # Check if _proba_missing column exists in the dataframe
            proba_missing = False
            if '_proba_missing' in preds['pf_test'].columns and len(preds['pf_test']) > 0:
                proba_missing = bool(preds['pf_test']['_proba_missing'].iloc[0])

            if proba_missing:
                if 'calibration' in diag_summary.get('summary', {}) and diag_summary['summary']['calibration'] is not None:
                    diag_summary['summary']['calibration']['proba_missing'] = True
                    diag_summary['summary']['calibration']['note'] = "Binary predictions used instead of probabilities"

        logger.info("  [OK] Diagnostics complete")

        # ========================================
        # 8. Update experiment_summary.json with diagnostics
        # ========================================
        logger.info("\n[Step 8] Updating experiment_summary.json")

        try:
            update_experiment_summary_with_diagnostics(exp_dir, diag_cfg, diag_summary)
            logger.info("  [OK] experiment_summary.json updated")
        except Exception as e:
            logger.warning(f"  [WARN] Failed to update experiment_summary.json: {e}")

    except Exception as e:
        logger.error(f"  [FAIL] Diagnostics failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        diag_summary = {'error': str(e)}

    # ========================================
    # 9. Create suite-level summary row
    # ========================================
    logger.info("\n[Step 9] Creating Suite Summary")

    try:
        # Use pf_row from artifacts (preferred) or fallback to CSV file
        if pf_row_from_artifacts is not None:
            pf_row = pf_row_from_artifacts
            logger.info("  Using PFFR metrics from artifacts")
        else:
            # Fallback: load from CSV file
            pf_metrics_path = exp_dir / "pf_metrics.csv"
            if pf_metrics_path.exists():
                pf_df = pd.read_csv(pf_metrics_path)
                pf_row = pf_df.iloc[0] if len(pf_df) > 0 else pd.Series()
                logger.info("  Loaded PFFR metrics from CSV file")
            else:
                pf_row = pd.Series()
                logger.warning("  [WARN] No PFFR metrics available")

        # Suite summary row 구성
        summary = diag_summary.get('summary', {})
        row = {
            'experiment': exp_name,
            'accuracy': pf_row.get('accuracy', None),
            'balanced_accuracy': pf_row.get('balanced_accuracy', None),
            'f1': pf_row.get('f1', None),
            'precision': pf_row.get('precision', None),
            'recall': pf_row.get('recall', None),
            'roc_auc': summary.get('calibration', {}).get('roc_auc', None) if summary.get('calibration') else None,
            'pr_auc': summary.get('calibration', {}).get('pr_auc', None) if summary.get('calibration') else None,
            'brier': summary.get('calibration', {}).get('brier', None) if summary.get('calibration') else None,
            'ece_uniform': summary.get('calibration', {}).get('ece_uniform', None) if summary.get('calibration') else None,
            'ece_quantile': summary.get('calibration', {}).get('ece_quantile', None) if summary.get('calibration') else None,
            'psi_max': summary.get('domain_shift', {}).get('psi_max', None) if summary.get('domain_shift') else None,
            'domain_auc': summary.get('domain_shift', {}).get('domain_auc', None) if summary.get('domain_shift') else None,
            'n_subgroups': summary.get('subgroup', {}).get('n_subgroups', 0) if summary.get('subgroup') else 0,
            'ba_disparity': summary.get('subgroup', {}).get('ba_disparity', None) if summary.get('subgroup') else None
        }

        logger.info("  [OK] Suite summary row created")

    except Exception as e:
        logger.warning(f"  [WARN] Failed to create suite summary: {e}")
        row = {'experiment': exp_name}

    return pd.Series(row)


def run_diagnose_suite(
    suite_cfg: Dict[str, Any],
    out_root: str = "diagnose",
    presets_dir: str = "catalog/presets",
    config_path: str = None
) -> List[Dict[str, Any]]:
    """
    Suite의 진단 실행

    Args:
        suite_cfg: Suite configuration (from suite YAML file)
        out_root: 출력 root 디렉토리 (default: "diagnose")
        presets_dir: Preset blocks 디렉토리
        config_path: Suite YAML 파일 경로

    Returns:
        실험 결과 리스트
    """
    from .suite_runner import load_blocks, expand_manual_experiments, expand_axes_grid, expand_axes_groups
    from .suite_expander import expand_with_advanced_options
    from copy import deepcopy

    logger = get_logger("DiagnoseSuite")
    start_time = datetime.now()  # Suite 시작 시간 기록

    suite_name = suite_cfg['suite']['name']
    logger.section(f"Diagnose Suite: {suite_name}")

    # ========================================
    # 1. Load preset blocks
    # ========================================
    logger.info("Loading preset blocks...")
    feature_sets, target_sets, model_sets = load_blocks(presets_dir)

    # ========================================
    # 2. Expand experiments
    # ========================================
    mode = suite_cfg['suite'].get('mode', 'manual')

    experiments = []

    if mode in ('manual', 'both'):
        logger.info("Expanding manual experiments...")
        manual_exps = expand_manual_experiments(suite_cfg, feature_sets, target_sets, model_sets)
        experiments.extend(manual_exps)
        logger.info(f"  Manual experiments: {len(manual_exps)}")

    if mode in ('grid', 'both'):
        logger.info("Expanding grid experiments...")
        grid_exps = expand_axes_grid(suite_cfg, feature_sets, target_sets, model_sets)
        experiments.extend(grid_exps)
        logger.info(f"  Grid experiments: {len(grid_exps)}")

    if mode in ('axes_groups', 'both'):
        logger.info("Expanding axes_groups (multiple independent grids)...")
        axes_groups_exps = expand_axes_groups(suite_cfg, feature_sets, target_sets, model_sets)
        experiments.extend(axes_groups_exps)
        logger.info(f"  Axes groups experiments: {len(axes_groups_exps)}")
        # Show breakdown by group
        if axes_groups_exps:
            groups = suite_cfg['suite'].get('axes_groups', [])
            for idx, group in enumerate(groups):
                group_name = group.get('name', f'group{idx+1}')
                axes = group.get('axes', {})
                feat_count = len(axes.get('feature_set', []))
                targ_count = len(axes.get('target_set', []))
                model_count = len(axes.get('model_set', []))
                total = feat_count * targ_count * model_count
                logger.info(f"    {group_name}: {feat_count}x{targ_count}x{model_count} = {total} experiments")

    logger.info(f"\nTotal base experiments: {len(experiments)}")

    # ========================================
    # 2.5. Advanced Expansion: Ablation + Robustness (공통 모듈 사용)
    # ========================================
    experiments, adv_meta = expand_with_advanced_options(
        experiments=experiments,
        suite_cfg=suite_cfg,
        logger=logger,
    )
    ablation_enabled = adv_meta['ablation_enabled']
    robustness_enabled = adv_meta['robustness_enabled']

    logger.info(
        f"\nTotal experiments after advanced expansion: {len(experiments)} "
        f"(ablation={ablation_enabled}, robustness={robustness_enabled})"
    )

    # ========================================
    # 3. Create output directory
    # ========================================
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
    out_root = Path(out_root) / f"suite_{timestamp}"
    out_root.mkdir(parents=True, exist_ok=True)

    logger.info(f"Output directory: {out_root}")

    # Build run_context for suite
    run_context = {
        'yaml_type': 'suite',
        'pipeline_mode': 'diagnose',
        'pipeline_submode': mode,  # manual / grid / axes_groups / both
        'suite_id': out_root.name,
        'run_id': out_root.name,
        'config_path': config_path
    }

    # ========================================
    # 4. Run each experiment
    # ========================================
    all_results = []
    suite_summary_rows = []

    for i, exp_cfg in enumerate(experiments, 1):
        exp_name = exp_cfg['experiment']['name']

        logger.info("\n" + "=" * 100)
        logger.info(f"Experiment {i}/{len(experiments)}: {exp_name}")
        logger.info("=" * 100)

        exp_dir = out_root / exp_name

        try:
            # Run diagnose experiment
            summary_row = run_diagnose_experiment(exp_cfg, exp_dir, run_context)
            suite_summary_rows.append(summary_row)

            all_results.append({
                'name': exp_name,
                'status': 'SUCCESS',
                'output_dir': str(exp_dir)
            })

            logger.info(f"[OK] Experiment '{exp_name}' completed")

        except Exception as e:
            logger.error(f"[FAIL] Experiment '{exp_name}' failed: {e}")
            import traceback
            logger.error(traceback.format_exc())

            all_results.append({
                'name': exp_name,
                'status': 'FAILED',
                'error': str(e)
            })

            # Fail-fast
            if suite_cfg['suite'].get('fail_fast', False):
                logger.error("Stopping suite due to failure (fail_fast=True)")
                break

    # ========================================
    # 5. Generate suite-level summary
    # ========================================
    logger.info("\n" + "=" * 100)
    logger.info("Generating Suite-Level Summary")
    logger.info("=" * 100)

    if suite_summary_rows:
        suite_df = pd.DataFrame(suite_summary_rows)
        suite_summary_path = out_root / "suite_diagnostics_summary.csv"
        suite_df.to_csv(suite_summary_path, index=False, encoding='utf-8-sig')

        logger.info(f"[OK] Suite diagnostics summary saved: {suite_summary_path}")
    else:
        logger.warning("[WARN] No successful experiments, suite diagnostics summary not generated")

    # ========================================
    # 5.5. Generate generic suite-level summaries (공용)
    # ========================================
    end_time = datetime.now()
    logger.info("\n" + "=" * 100)
    logger.info("Generating Generic Suite-Level Summaries")
    logger.info("=" * 100)

    # 5.5.1 PFFR metrics summary (suite_pf_metrics_summary.csv)
    try:
        pf_rows = []
        for result in all_results:
            if result.get('status') == 'SUCCESS':
                exp_dir = Path(result['output_dir'])
                pf_metrics_path = exp_dir / "pf_metrics.csv"

                if pf_metrics_path.exists():
                    pf_df = pd.read_csv(pf_metrics_path)
                    pf_df['experiment'] = result['name']
                    pf_rows.append(pf_df)
                else:
                    logger.warning(f"  Missing pf_metrics.csv for {result['name']}")

        if pf_rows:
            suite_pf = pd.concat(pf_rows, axis=0, ignore_index=True)
            cols = ['experiment'] + [c for c in suite_pf.columns if c != 'experiment']
            suite_pf = suite_pf[cols]

            suite_pf_path = out_root / "suite_pf_metrics_summary.csv"
            suite_pf.to_csv(suite_pf_path, index=False, encoding='utf-8-sig')
            logger.info(f"[OK] PFFR metrics summary saved: {suite_pf_path}")
        else:
            logger.warning("  No successful experiments with pf_metrics.csv found")
    except Exception as e:
        logger.warning(f"[WARN] Failed to generate PFFR metrics summary: {e}")
        import traceback
        logger.warning(traceback.format_exc())

    # 5.5.2 run_summary.json
    try:
        generate_run_summary(
            suite_cfg=suite_cfg,
            out_root=out_root,
            all_results=all_results,
            start_time=start_time,
            end_time=end_time,
            config_path=config_path,
        )
        logger.info(f"[OK] Run summary saved: {out_root / 'run_summary.json'}")
    except Exception as e:
        logger.warning(f"[WARN] Failed to generate run_summary.json: {e}")
        import traceback
        logger.warning(traceback.format_exc())

    # 5.5.3 suite_summary.csv
    try:
        generate_enhanced_suite_summary(
            out_root=out_root,
            all_results=all_results,
            logger=logger,
        )
        logger.info(f"[OK] Suite summary saved: {out_root / 'suite_summary.csv'}")
    except Exception as e:
        logger.warning(f"[WARN] Failed to generate suite_summary.csv: {e}")
        import traceback
        logger.warning(traceback.format_exc())

    # 5.5.4 Robustness summary (multi-seed 실험 시)
    if robustness_enabled:
        logger.info("\nGenerating robustness summary...")
        try:
            robustness_path = build_suite_robustness_summary(out_root)
            if robustness_path:
                logger.info(f"[OK] Robustness summary saved: {robustness_path}")
            else:
                logger.warning("  No valid experiments for robustness summary")
        except Exception as e:
            logger.warning(f"[WARN] Failed to generate robustness summary: {e}")
            import traceback
            logger.warning(traceback.format_exc())

    # 5.5.5 Ablation summary (ablation 실험 시)
    if ablation_enabled:
        logger.info("\nGenerating ablation summary...")
        try:
            ablation_path = build_suite_ablation_summary(out_root)
            if ablation_path:
                logger.info(f"[OK] Ablation summary saved: {ablation_path}")
            else:
                logger.warning("  No valid ablation experiments for summary")
        except Exception as e:
            logger.warning(f"[WARN] Failed to generate ablation summary: {e}")
            import traceback
            logger.warning(traceback.format_exc())

        # Ablation features JSON (groups/columns detail)
        try:
            base_exp = suite_cfg.get("suite", {}).get("base_experiment", {})
            groups_def = base_exp.get("advanced", {}).get("ablation", {}).get("groups", {})
            features_json_path = build_suite_ablation_features_json(out_root, groups_def)
            if features_json_path:
                logger.info(f"[OK] Ablation features JSON saved: {features_json_path}")
        except Exception as e:
            logger.warning(f"[WARN] Failed to generate ablation features JSON: {e}")
            import traceback
            logger.warning(traceback.format_exc())

        # Selection split summary (3-split mode, if enabled)
        try:
            selection_paths = build_suite_ablation_selection_summary(out_root)
            if selection_paths:
                if 'per_seed' in selection_paths:
                    logger.info(f"[OK] Selection per-seed summary: {selection_paths['per_seed'].name}")
                if 'aggregated' in selection_paths:
                    logger.info(f"[OK] Selection aggregated summary: {selection_paths['aggregated'].name}")
        except Exception as e:
            logger.warning(f"[WARN] Failed to generate selection split summary: {e}")
            import traceback
            logger.warning(traceback.format_exc())

    # ========================================
    # 6. Final summary
    # ========================================
    success_count = sum(1 for r in all_results if r['status'] == 'SUCCESS')
    failed_count = sum(1 for r in all_results if r['status'] == 'FAILED')

    logger.section("Diagnose Suite Complete!")
    logger.info(f"Total experiments: {len(all_results)}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {failed_count}")
    logger.info(f"\nAll results saved to: {out_root}")

    return all_results


