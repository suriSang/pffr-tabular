"""
Suite Runner
Experiment suite/grid 실행 시스템
Manual 리스트 + Axes 기반 데카르트 곱(grid) 조합 지원
"""

import itertools
import json
import yaml
import numpy as np
import pandas as pd
from copy import deepcopy
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Union

from ..utils.dict_merge import deep_update
from ..utils.logger import get_logger
from .runner import run_experiment
from .robustness_summary import build_suite_robustness_summary
from .ablation_summary import (
    build_suite_ablation_summary,
    build_suite_ablation_features_json,
    build_suite_ablation_selection_summary
)
from .suite_expander import expand_with_advanced_options


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """YAML 파일 로드"""
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_blocks(
    presets_dir: Union[str, Path] = "catalog/presets"
) -> tuple[Dict, Dict, Dict]:
    """
    Preset blocks 로드 (features, targets, models)

    Args:
        presets_dir: Preset 디렉토리 경로

    Returns:
        (feature_sets, target_sets, model_sets) 튜플
    """
    presets_dir = Path(presets_dir)

    feature_sets = load_yaml(presets_dir / "feature_sets.yaml")["feature_sets"]
    target_sets = load_yaml(presets_dir / "target_sets.yaml")["target_sets"]
    model_sets = load_yaml(presets_dir / "model_sets.yaml")["model_sets"]

    return feature_sets, target_sets, model_sets


def detect_pipeline_type(target_block: Dict[str, Any]) -> str:
    """
    Target block에서 pipeline type 자동 감지

    Args:
        target_block: Target configuration block

    Returns:
        'hierarchical' or 'direct'
    """
    # type 필드가 명시되어 있으면 그대로 사용
    if 'type' in target_block:
        return target_block['type']

    # continuous + middle_labels + final_label이 있으면 hierarchical
    if 'continuous' in target_block and 'middle_labels' in target_block:
        return 'hierarchical'

    # 기본값
    return 'hierarchical'


def build_experiment_config(
    suite_name: str,
    base_experiment: Dict[str, Any],
    feature_block: Dict[str, Any],
    target_block: Dict[str, Any],
    model_block: Dict[str, Any],
    exp_name: str,
    suite_seed: Union[int, None] = None,
    feature_set_name: str = None,
    target_set_name: str = None,
    model_set_name: str = None,
) -> Dict[str, Any]:
    """
    base_experiment + blocks 3개를 합쳐 단일 experiment config 생성

    Args:
        suite_name: Suite 이름
        base_experiment: Suite의 base_experiment 설정
        feature_block: Feature set block
        target_block: Target set block
        model_block: Model set block (new schema dict format)
        exp_name: 실험 이름 suffix
        suite_seed: Suite 공통 seed (optional)
        feature_set_name: Feature set 이름 (for provenance)
        target_set_name: Target set 이름 (for provenance)
        model_set_name: Model set 이름 (for provenance)

    Returns:
        완전한 experiment config 딕셔너리
    """
    # base_experiment 복사
    cfg: Dict[str, Any] = deepcopy(base_experiment)

    # experiment 섹션 설정
    if 'experiment' not in cfg:
        cfg['experiment'] = {}

    cfg['experiment']['name'] = f"{suite_name}__{exp_name}"

    # suite seed 덮어쓰기 (suite에서 공통 seed를 강제하고 싶을 때)
    if suite_seed is not None:
        cfg['experiment']['seed'] = suite_seed

    # id 섹션 설정 (ConfigDataLoader 필수)
    if 'id' not in cfg:
        cfg['id'] = {'key': 'no'}

    # data 섹션 병합
    if 'data' not in cfg:
        cfg['data'] = {}

    # features 병합
    cfg['data']['features'] = deepcopy(feature_block)

    # targets 병합
    cfg['data']['targets'] = deepcopy(target_block)

    # pipeline type 자동 감지 또는 model_block에서 가져오기
    if 'pipeline' not in cfg:
        cfg['pipeline'] = {}

    # model_block 처리: New schema (dict) only
    if 'pipeline_type' in model_block:
        cfg['pipeline']['type'] = model_block['pipeline_type']
    else:
        cfg['pipeline']['type'] = detect_pipeline_type(target_block)

    cfg['models'] = deepcopy(model_block.get('models', model_block))

    # output 섹션이 없으면 기본값 설정
    if 'output' not in cfg:
        cfg['output'] = {
            'base_dir': 'experiments/suites',
            'save_models': True,
            'save_predictions': True,
            'save_feature_importance': True
        }

    # _provenance 저장 (features_used.json에서 사용)
    cfg['_provenance'] = {
        'feature_set': feature_set_name,
        'target_set': target_set_name,
        'model_set': model_set_name
    }

    return cfg


def expand_manual_experiments(
    suite_cfg: Dict[str, Any],
    feature_sets: Dict[str, Any],
    target_sets: Dict[str, Any],
    model_sets: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Manual experiments 리스트를 완전한 config 리스트로 확장

    Args:
        suite_cfg: Suite configuration
        feature_sets: Feature set blocks
        target_sets: Target set blocks
        model_sets: Model set blocks

    Returns:
        Experiment config 리스트
    """
    suite_name = suite_cfg['suite']['name']
    base_experiment = suite_cfg['suite'].get('base_experiment', {})
    suite_seed = suite_cfg['suite'].get('seed')

    experiments = []
    for exp in suite_cfg['suite'].get('manual_experiments', []):
        name = exp['name']
        f_name = exp['feature_set']
        t_name = exp['target_set']
        m_name = exp['model_set']

        # 블록 가져오기
        feature_block = feature_sets.get(f_name)
        target_block = target_sets.get(t_name)
        model_block = model_sets.get(m_name)

        if feature_block is None:
            raise ValueError(f"Feature set '{f_name}' not found in feature_sets")
        if target_block is None:
            raise ValueError(f"Target set '{t_name}' not found in target_sets")
        if model_block is None:
            raise ValueError(f"Model set '{m_name}' not found in model_sets")

        # Config 생성
        cfg = build_experiment_config(
            suite_name=suite_name,
            base_experiment=deepcopy(base_experiment),
            feature_block=feature_block,
            target_block=target_block,
            model_block=model_block,
            exp_name=name,
            suite_seed=suite_seed,
            feature_set_name=f_name,
            target_set_name=t_name,
            model_set_name=m_name,
        )

        # exp에 추가 설정이 있으면 덮어쓰기 (예: seed override)
        if 'overrides' in exp:
            deep_update(cfg, exp['overrides'], inplace=True)

        experiments.append(cfg)

    return experiments


def expand_axes_grid(
    suite_cfg: Dict[str, Any],
    feature_sets: Dict[str, Any],
    target_sets: Dict[str, Any],
    model_sets: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Axes 기반 데카르트 곱(grid)으로 experiment configs 생성

    Args:
        suite_cfg: Suite configuration
        feature_sets: Feature set blocks
        target_sets: Target set blocks
        model_sets: Model set blocks

    Returns:
        Experiment config 리스트
    """
    suite_name = suite_cfg['suite']['name']
    base_experiment = suite_cfg['suite'].get('base_experiment', {})
    suite_seed = suite_cfg['suite'].get('seed')

    axes = suite_cfg['suite'].get('axes', {})
    if not axes:
        return []

    feat_names = axes.get('feature_set', [])
    targ_names = axes.get('target_set', [])
    model_names = axes.get('model_set', [])

    experiments = []
    for f_name, t_name, m_name in itertools.product(feat_names, targ_names, model_names):
        # 조합 이름
        exp_suffix = f"f-{f_name}__t-{t_name}__m-{m_name}"

        # 블록 가져오기
        feature_block = feature_sets.get(f_name)
        target_block = target_sets.get(t_name)
        model_block = model_sets.get(m_name)

        if feature_block is None:
            raise ValueError(f"Feature set '{f_name}' not found in feature_sets")
        if target_block is None:
            raise ValueError(f"Target set '{t_name}' not found in target_sets")
        if model_block is None:
            raise ValueError(f"Model set '{m_name}' not found in model_sets")

        # Config 생성
        cfg = build_experiment_config(
            suite_name=suite_name,
            base_experiment=deepcopy(base_experiment),
            feature_block=feature_block,
            target_block=target_block,
            model_block=model_block,
            exp_name=exp_suffix,
            suite_seed=suite_seed,
            feature_set_name=f_name,
            target_set_name=t_name,
            model_set_name=m_name,
        )

        experiments.append(cfg)

    return experiments


def expand_axes_groups(
    suite_cfg: Dict[str, Any],
    feature_sets: Dict[str, Any],
    target_sets: Dict[str, Any],
    model_sets: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    여러 axes 그룹을 독립적으로 처리하여 experiment configs 생성
    각 그룹은 독립적인 데카르트곱을 생성함

    Args:
        suite_cfg: Suite configuration
        feature_sets: Feature set blocks
        target_sets: Target set blocks
        model_sets: Model set blocks

    Returns:
        Experiment config 리스트
    """
    suite_name = suite_cfg['suite']['name']
    base_experiment = suite_cfg['suite'].get('base_experiment', {})
    suite_seed = suite_cfg['suite'].get('seed')

    axes_groups = suite_cfg['suite'].get('axes_groups', [])
    if not axes_groups:
        return []

    all_experiments = []

    for group_idx, group in enumerate(axes_groups):
        group_name = group.get('name', f'group{group_idx+1}')
        axes = group.get('axes', {})

        if not axes:
            continue

        feat_names = axes.get('feature_set', [])
        targ_names = axes.get('target_set', [])
        model_names = axes.get('model_set', [])

        # 각 그룹의 데카르트곱 생성
        for f_name, t_name, m_name in itertools.product(feat_names, targ_names, model_names):
            # 조합 이름 (그룹명 포함)
            exp_suffix = f"{group_name}__f-{f_name}__t-{t_name}__m-{m_name}"

            # 블록 가져오기
            feature_block = feature_sets.get(f_name)
            target_block = target_sets.get(t_name)
            model_block = model_sets.get(m_name)

            if feature_block is None:
                raise ValueError(f"Feature set '{f_name}' not found in feature_sets")
            if target_block is None:
                raise ValueError(f"Target set '{t_name}' not found in target_sets")
            if model_block is None:
                raise ValueError(f"Model set '{m_name}' not found in model_sets")

            # Config 생성
            cfg = build_experiment_config(
                suite_name=suite_name,
                base_experiment=deepcopy(base_experiment),
                feature_block=feature_block,
                target_block=target_block,
                model_block=model_block,
                exp_name=exp_suffix,
                suite_seed=suite_seed,
                feature_set_name=f_name,
                target_set_name=t_name,
                model_set_name=m_name,
            )

            all_experiments.append(cfg)

    return all_experiments


def run_suite(
    suite_config_path: Union[str, Path],
    output_root: Union[str, Path] = "experiments",
    presets_dir: Union[str, Path] = "catalog/presets",
    mode: str = "experiment"
) -> List[Dict[str, Any]]:
    """
    Suite 실행 메인 함수

    Args:
        suite_config_path: Suite YAML 파일 경로
        output_root: 결과 저장 root 디렉토리
        presets_dir: Preset blocks 디렉토리
        mode: 실행 모드 (experiment/diagnose/summary)

    Returns:
        실험 결과 리스트

    Example:
        >>> results = run_suite("catalog/suites/awgs_main_suite.yaml")
    """
    logger = get_logger("SuiteRunner")

    suite_path = Path(suite_config_path)
    suite_cfg = load_yaml(suite_path)

    suite_name = suite_cfg['suite']['name']
    logger.section(f"Suite: {suite_name}")
    logger.info(f"Suite config: {suite_path}")

    # Blocks 로드
    logger.info("Loading preset blocks...")
    feature_sets, target_sets, model_sets = load_blocks(presets_dir)
    logger.info(f"  Feature sets: {len(feature_sets)}")
    logger.info(f"  Target sets: {len(target_sets)}")
    logger.info(f"  Model sets: {len(model_sets)}")

    # Axes mode 확인 (suite 실행 전략: manual/grid/axes_groups/both)
    axes_mode = suite_cfg['suite'].get('mode', 'manual')
    logger.info(f"Axes mode: {axes_mode}")

    # Experiments 생성
    experiments: List[Dict[str, Any]] = []

    if axes_mode in ('manual', 'both'):
        logger.info("Expanding manual experiments...")
        manual_experiments = expand_manual_experiments(
            suite_cfg, feature_sets, target_sets, model_sets
        )
        experiments.extend(manual_experiments)
        logger.info(f"  Manual experiments: {len(manual_experiments)}")

    if axes_mode in ('grid', 'both'):
        logger.info("Expanding grid from axes...")
        grid_experiments = expand_axes_grid(
            suite_cfg, feature_sets, target_sets, model_sets
        )
        experiments.extend(grid_experiments)
        logger.info(f"  Grid experiments: {len(grid_experiments)}")

    if axes_mode in ('axes_groups', 'both'):
        logger.info("Expanding axes_groups (multiple independent grids)...")
        axes_groups_experiments = expand_axes_groups(
            suite_cfg, feature_sets, target_sets, model_sets
        )
        experiments.extend(axes_groups_experiments)
        logger.info(f"  Axes groups experiments: {len(axes_groups_experiments)}")
        # Show breakdown by group
        if axes_groups_experiments:
            groups = suite_cfg['suite'].get('axes_groups', [])
            for idx, group in enumerate(groups):
                group_name = group.get('name', f'group{idx+1}')
                axes = group.get('axes', {})
                feat_count = len(axes.get('feature_set', []))
                targ_count = len(axes.get('target_set', []))
                model_count = len(axes.get('model_set', []))
                total = feat_count * targ_count * model_count
                logger.info(f"    {group_name}: {feat_count}x{targ_count}x{model_count} = {total} experiments")

    logger.info(f"\nTotal experiments to run (before advanced expansion): {len(experiments)}")

    # ========================================================================
    # Advanced Expansion: Ablation + Robustness (공통 모듈 사용)
    # ========================================================================
    experiments, adv_meta = expand_with_advanced_options(
        experiments=experiments,
        suite_cfg=suite_cfg,
        logger=logger,
    )

    ablation_enabled = adv_meta["ablation_enabled"]
    robustness_enabled = adv_meta["robustness_enabled"]

    logger.info(f"\nTotal experiments after advanced expansion: {len(experiments)}")

    # 실행 단위로 타임스탬프 디렉토리 생성
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]  # 밀리초 3자리
    out_root = Path(output_root) / f'suite_{timestamp}'
    out_root.mkdir(parents=True, exist_ok=True)

    all_results = []
    start_time = datetime.now()

    # Build run_context for suite (to be passed to each experiment)
    run_context = {
        'yaml_type': 'suite',
        'pipeline_mode': mode,  # CLI --mode value (experiment/diagnose)
        'pipeline_submode': suite_cfg['suite'].get('mode', 'axes_groups'),  # manual/grid/axes_groups/both
        'suite_id': out_root.name,
        'run_id': out_root.name,
        'config_path': str(suite_path)
    }

    for i, cfg in enumerate(experiments, 1):
        logger.info(f"\n{'='*100}")
        logger.info(f"Experiment {i}/{len(experiments)}: {cfg['experiment']['name']}")
        logger.info(f"{'='*100}")

        try:
            # 각 실험마다 개별 output_dir 생성 (타임스탬프 없이 이름만)
            exp_name = cfg['experiment']['name']
            exp_output_dir = out_root / exp_name

            result = run_experiment(
                config=cfg,
                output_dir=exp_output_dir,
                logger_name=f"Experiment_{i}",
                mode=mode,
                run_context=run_context  # NEW: Pass run_context
            )
            all_results.append(result)

        except Exception as e:
            logger.error(f"Experiment failed: {cfg['experiment']['name']}")
            logger.error(f"Error: {str(e)}")
            import traceback
            logger.error(f"\n{traceback.format_exc()}")

            # Fail-fast 옵션 확인
            if suite_cfg['suite'].get('fail_fast', False):
                logger.error("\n!!! Stopping all experiments due to failure (fail_fast=True) !!!")
                raise
            else:
                # 실패 기록하고 계속 진행
                all_results.append({
                    'name': cfg['experiment']['name'],
                    'status': 'FAILED',
                    'error': str(e)
                })

    # Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    logger.section("Suite Completed!")
    logger.info(f"\nExecution time: {duration:.2f} seconds")
    logger.info(f"Total experiments: {len(all_results)}")

    # 성공/실패 집계
    success_count = sum(1 for r in all_results if r.get('status') == 'SUCCESS')
    failed_count = sum(1 for r in all_results if r.get('status') == 'FAILED')

    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {failed_count}")

    logger.info("\nResults summary:")
    for result in all_results:
        status = result.get('status', 'UNKNOWN')
        logger.info(f"  [{status}] {result.get('name', 'N/A')}")
        if status == 'SUCCESS':
            logger.info(f"      Output: {result.get('output_dir', 'N/A')}")
        elif status == 'FAILED':
            logger.info(f"      Error: {result.get('error', 'N/A')}")

    # Generate suite-level PF metrics summary
    logger.info("\nGenerating suite-level summary...")
    try:
        import pandas as pd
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

            # Reorder columns to put experiment first
            cols = ['experiment'] + [c for c in suite_pf.columns if c != 'experiment']
            suite_pf = suite_pf[cols]

            suite_summary_path = out_root / "suite_pf_metrics_summary.csv"
            suite_pf.to_csv(suite_summary_path, index=False, encoding='utf-8-sig')
            logger.info(f"[OK] Suite summary saved: {suite_summary_path}")
        else:
            logger.warning("  No successful experiments with pf_metrics.csv found")

    except Exception as e:
        logger.warning(f"[WARN] Failed to generate suite summary: {e}")
        import traceback
        logger.warning(traceback.format_exc())

    # Generate enhanced metadata files (Refactoring v2.0)
    logger.info("\nGenerating enhanced metadata...")
    try:
        generate_run_summary(
            suite_cfg=suite_cfg,
            out_root=out_root,
            all_results=all_results,
            start_time=start_time,
            end_time=end_time,
            config_path=str(suite_path)
        )
        logger.info("[OK] Generated run_summary.json")
    except Exception as e:
        logger.warning(f"[WARN] Failed to generate run_summary.json: {e}")
        import traceback
        logger.warning(traceback.format_exc())

    try:
        generate_enhanced_suite_summary(
            out_root=out_root,
            all_results=all_results,
            logger=logger
        )
    except Exception as e:
        logger.warning(f"[WARN] Failed to generate enhanced suite_summary.csv: {e}")
        import traceback
        logger.warning(traceback.format_exc())

    # ========================================================================
    # Robustness Summary (if enabled)
    # ========================================================================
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

    # ========================================================================
    # Ablation Summary (if enabled)
    # ========================================================================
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

    logger.info(f"\nAll results saved to: {out_root}")

    return all_results


# ============================================================================
# Enhanced Metadata Generation Functions (Refactoring 2.0)
# ============================================================================

def generate_run_summary(
    suite_cfg: Dict[str, Any],
    out_root: Path,
    all_results: List[Dict[str, Any]],
    start_time: datetime,
    end_time: datetime,
    config_path: str = None
) -> None:
    """
    Generate run_summary.json at suite root

    Args:
        suite_cfg: Suite configuration
        out_root: Suite output directory
        all_results: List of experiment results
        start_time: Suite start time
        end_time: Suite end time
        config_path: Path to suite config file
    """
    run_id = out_root.name
    suite_name = suite_cfg['suite']['name']

    n_success = sum(1 for r in all_results if r.get('status') == 'SUCCESS')
    n_failed = len(all_results) - n_success

    experiments = []
    for result in all_results:
        exp_entry = {
            "name": result['name'],
            "dir": result['name'],
            "status": result.get('status', 'UNKNOWN').lower()
        }

        # Add error message if failed
        if result.get('status') == 'FAILED' and 'error' in result:
            exp_entry["error"] = str(result['error'])

        experiments.append(exp_entry)

    run_summary = {
        "run": {
            "run_id": run_id,
            "run_scope": "suite",
            "mode": "experiment",
            "suite_name": suite_name,
            "timestamp": start_time.isoformat(),
            "config_path": str(config_path) if config_path else None,
            "axes_mode": suite_cfg['suite'].get('mode', 'manual'),
            "n_experiments_total": len(all_results),
            "n_experiments_success": n_success,
            "n_experiments_failed": n_failed,
            "execution_time_sec": (end_time - start_time).total_seconds()
        },
        "experiments": experiments
    }

    summary_path = out_root / "run_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)


def generate_enhanced_suite_summary(
    out_root: Path,
    all_results: List[Dict[str, Any]],
    logger: Any
) -> None:
    """
    Generate enhanced suite_summary.csv with metadata columns

    Args:
        out_root: Suite output directory
        all_results: List of experiment results
        logger: Logger instance
    """
    rows = []

    for result in all_results:
        if result.get('status') == 'SUCCESS':
            exp_dir = Path(result['output_dir'])

            # Read experiment_summary.json (NEW single source of truth)
            summary_path = exp_dir / "experiment_summary.json"

            if summary_path.exists():
                try:
                    with open(summary_path, 'r', encoding='utf-8') as f:
                        summary = json.load(f)

                    # Extract metadata
                    exp = summary.get('experiment', {})
                    data = summary.get('data', {})
                    pf_test = summary.get('metrics', {}).get('pf_test', {})

                    # Handle nested structure: use primary_metrics if exists
                    if 'primary_metrics' in pf_test:
                        metrics = pf_test['primary_metrics']
                    else:
                        # Backward compatibility: flat structure
                        metrics = pf_test

                    row = {
                        'experiment': result['name'],
                        'architecture': exp.get('architecture', ''),
                        'feature_set': exp.get('feature_set', ''),
                        'target_set': exp.get('target_set', ''),
                        'model_set': exp.get('model_set', ''),
                        'n_features': data.get('n_features', 0),
                        'n_samples': data.get('n_samples', 0),
                        'balanced_accuracy': metrics.get('balanced_accuracy', np.nan),
                        'accuracy': metrics.get('accuracy', np.nan),
                        'f1': metrics.get('f1', np.nan),
                        'roc_auc': metrics.get('roc_auc', np.nan),
                        'pr_auc': metrics.get('pr_auc', np.nan),
                        'precision': metrics.get('precision', np.nan),
                        'recall': metrics.get('recall', np.nan),
                        'output_dir': str(exp_dir)
                    }

                    rows.append(row)

                except Exception as e:
                    logger.warning(f"Failed to read experiment_summary.json for {result['name']}: {e}")

    if rows:
        df = pd.DataFrame(rows)

        # Save as suite_summary.csv
        suite_summary_path = out_root / "suite_summary.csv"
        df.to_csv(suite_summary_path, index=False, encoding='utf-8-sig')
        logger.info(f"[OK] Enhanced suite summary saved: {suite_summary_path}")
    else:
        logger.warning("  No successful experiments to generate suite summary")


