"""
Suite Experiment 확장용 공통 모듈.

- 입력: base experiments 리스트 + suite_cfg
- 처리:
    - advanced.ablation 기반 feature ablation 확장
    - advanced.robustness 기반 multi-seed 확장
- 출력: (확장된 experiments 리스트, 메타데이터 dict)

experiment 모드와 diagnose 모드에서 공통으로 사용.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..features.config_data_loader import get_feature_columns_preview
from ..utils.logger import get_logger
from .ablation import parse_ablation_config, expand_experiment_with_ablation


def expand_with_advanced_options(
    experiments: List[Dict[str, Any]],
    suite_cfg: Dict[str, Any],
    logger: Any = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    ablation + robustness 확장을 공통으로 적용

    Args:
        experiments: base experiment config 리스트
        suite_cfg: suite YAML 로드 결과
        logger: logger 인스턴스 (없으면 SuiteExpander logger 사용)

    Returns:
        (새 experiments 리스트, meta dict)
        meta = {
            "ablation_enabled": bool,
            "robustness_enabled": bool,
            "robustness_seeds": List[int],
        }
    """
    if logger is None:
        logger = get_logger("SuiteExpander")

    # Suite 공통 설정
    base_experiment = suite_cfg["suite"].get("base_experiment", {})

    # ========================================================================
    # 1) Ablation 확장
    # ========================================================================
    abl_cfg = parse_ablation_config(base_experiment)
    ablation_enabled = abl_cfg.enabled

    if ablation_enabled:
        logger.info(f"\n[Ablation Mode] Enabled with mode: '{abl_cfg.mode}'")
        if abl_cfg.groups:
            logger.info(f"  Groups defined: {list(abl_cfg.groups.keys())}")

        ablated_experiments: List[Dict[str, Any]] = []

        for cfg in experiments:
            # group_powerset 모드일 때만 실제 컬럼 목록을 미리 로딩
            available_columns = None
            if abl_cfg.mode == "group_powerset":
                feature_config = cfg.get("data", {}).get("features", {})
                if feature_config:
                    try:
                        available_columns = get_feature_columns_preview(
                            feature_config,
                            base_dir=Path.cwd(),
                            logger=logger,
                        )
                        logger.info(
                            f"  Feature columns preview: {len(available_columns)} columns"
                        )
                    except Exception as e:
                        logger.warning(
                            f"  Could not preview feature columns: {e}"
                        )
                        available_columns = None

            expanded_list = expand_experiment_with_ablation(
                cfg,
                abl_cfg,
                available_columns=available_columns,
            )

            for exp_cfg, abl_runtime in expanded_list:
                # 실험 이름에 ablation suffix 부여
                orig_name = exp_cfg["experiment"]["name"]
                if abl_runtime.suffix:
                    exp_cfg["experiment"]["name"] = (
                        f"{orig_name}{abl_runtime.suffix}"
                    )
                ablated_experiments.append(exp_cfg)

        n_baseline = len(experiments)
        n_ablation = len(ablated_experiments) - n_baseline
        experiments = ablated_experiments
        logger.info(
            f"  Expanded to {len(experiments)} total experiments "
            f"({n_baseline} baselines + {n_ablation} ablation variants)"
        )

    # ========================================================================
    # 2) Robustness (multi-seed) 확장
    # ========================================================================
    robustness_cfg = base_experiment.get("advanced", {}).get("robustness", {})
    robustness_enabled = robustness_cfg.get("enabled", False)
    base_seed = suite_cfg["suite"].get("seed", 2025)  # default seed

    seeds: List[int] = []

    if robustness_enabled:
        seeds = robustness_cfg.get("seeds", [base_seed])
        logger.info(
            f"\n[Robustness Mode] Enabled with {len(seeds)} seeds: {seeds}"
        )

        expanded_experiments: List[Dict[str, Any]] = []

        for seed in seeds:
            for cfg in experiments:
                cfg_copy = deepcopy(cfg)

                # 실험 이름에 seed suffix 부여
                orig_name = cfg_copy["experiment"]["name"]
                cfg_copy["experiment"]["name"] = f"{orig_name}__seed-{seed}"

                # split.random_state override
                if "split" not in cfg_copy:
                    cfg_copy["split"] = {}
                cfg_copy["split"]["random_state"] = seed

                # 모델 reproducibility를 위한 experiment seed 설정
                cfg_copy["experiment"]["seed"] = seed

                expanded_experiments.append(cfg_copy)

        experiments = expanded_experiments
        logger.info(
            f"  Expanded to {len(experiments)} total experiments "
            f"({len(experiments) // len(seeds)} configs x {len(seeds)} seeds)"
        )

    meta = {
        "ablation_enabled": ablation_enabled,
        "robustness_enabled": robustness_enabled,
        "robustness_seeds": seeds,
    }
    return experiments, meta

