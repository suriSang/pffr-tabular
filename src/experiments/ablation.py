"""
Ablation Experiment Expansion Module

Provides ablation variants for feature importance analysis:
- scenarios: User-defined drop columns
- powerset: Individual feature combinations
- group_powerset: Domain group combinations
"""

import math
import logging
import itertools
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class AblationConfig:
    """Parsed ablation configuration."""
    enabled: bool
    mode: Optional[str]  # "scenarios" | "powerset" | "group_powerset"
    groups: Dict[str, List[str]]  # Common domain groups
    raw_cfg: Dict[str, Any]  # scenarios/powerset/group_powerset raw config


@dataclass
class SelectionSplitConfig:
    """Configuration for selection split (3-split mode for data leakage prevention)."""
    enabled: bool = False
    seeds: List[int] = field(default_factory=lambda: [41, 42, 43, 44, 45])
    val_ratio: float = 0.15


@dataclass
class AblationRuntimeInfo:
    """Runtime information for ablation experiment."""
    mode: str  # "scenarios" | "powerset" | "group_powerset" | ""
    kind: str  # "baseline" | "scenario" | "powerset" | "group_powerset"
    suffix: str  # "__abl-scn-XXX", "__abl-pow-03", "__abl-gp-05" or ""
    scenario_id: Optional[str] = None
    combo_index: Optional[int] = None
    drop_columns: List[str] = field(default_factory=list)
    keep_columns: List[str] = field(default_factory=list)
    always_keep_columns: List[str] = field(default_factory=list)
    groups_selected: List[str] = field(default_factory=list)

    # Ablation mode: "drop" or "keep"
    treat_as: str = "drop"

    # Ablation target columns (A) - set at expansion time
    columns_specified: List[str] = field(default_factory=list)

    # F vs A matching results - filled by runner after feature loading
    columns_matched: List[str] = field(default_factory=list)  # F ∩ A
    n_columns_specified: int = 0
    n_columns_matched: int = 0
    effective: bool = False  # True if len(F ∩ A) > 0

    # Selection split config (3-split mode for data leakage prevention)
    selection_split: Optional[Dict[str, Any]] = None


# ============================================================================
# Helper Functions
# ============================================================================

def compute_n_combinations(n: int, k_min: int, k_max: int) -> int:
    """
    Compute total number of combinations C(n, k_min) + C(n, k_min+1) + ... + C(n, k_max).

    Args:
        n: Total number of items
        k_min: Minimum subset size
        k_max: Maximum subset size

    Returns:
        Total number of combinations
    """
    return sum(math.comb(n, k) for k in range(k_min, min(k_max, n) + 1))


def ask_for_confirmation(message: str) -> bool:
    """
    Ask user for confirmation via CLI.

    Args:
        message: Prompt message to display

    Returns:
        True if user confirms, False otherwise
    """
    try:
        response = input(f"{message} [y/N]: ").strip().lower()
        return response in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


# ============================================================================
# Config Parsing
# ============================================================================

def parse_ablation_config(base_exp_cfg: Dict[str, Any]) -> AblationConfig:
    """
    Parse ablation configuration from base_experiment config.

    Args:
        base_exp_cfg: base_experiment configuration dict

    Returns:
        AblationConfig with parsed settings
    """
    abl_cfg = (base_exp_cfg or {}).get("advanced", {}).get("ablation", {}) or {}

    # Check enabled flag
    enabled = abl_cfg.get("enabled", False)
    if not enabled:
        return AblationConfig(
            enabled=False,
            mode=None,
            groups={},
            raw_cfg={}
        )

    # Parse mode
    mode = abl_cfg.get("mode")
    valid_modes = ("scenarios", "powerset", "group_powerset", "backward")

    if mode not in valid_modes:
        logger.warning(
            f"Invalid ablation mode: '{mode}'. Must be one of {valid_modes}. "
            "Disabling ablation."
        )
        return AblationConfig(enabled=False, mode=None, groups={}, raw_cfg={})

    # Parse common groups
    groups = abl_cfg.get("groups", {}) or {}

    # Validate mode-specific requirements
    if mode == "scenarios":
        scenarios = abl_cfg.get("scenarios", [])
        if not scenarios:
            logger.warning(
                "ablation.mode='scenarios' but no scenarios defined. "
                "Disabling ablation."
            )
            return AblationConfig(enabled=False, mode=None, groups={}, raw_cfg={})

    elif mode == "powerset":
        powerset_cfg = abl_cfg.get("powerset", {}) or {}
        candidates = powerset_cfg.get("candidates", [])
        if not candidates:
            logger.warning(
                "ablation.mode='powerset' but no candidates defined. "
                "Disabling ablation."
            )
            return AblationConfig(enabled=False, mode=None, groups={}, raw_cfg={})

    elif mode == "group_powerset":
        if not groups:
            logger.warning(
                "ablation.mode='group_powerset' but no groups defined. "
                "Disabling ablation."
            )
            return AblationConfig(enabled=False, mode=None, groups={}, raw_cfg={})

        gp_cfg = abl_cfg.get("group_powerset", {}) or {}
        use_groups = gp_cfg.get("use_groups", list(groups.keys()))
        missing_groups = [g for g in use_groups if g not in groups]
        if missing_groups:
            logger.warning(
                f"group_powerset.use_groups references unknown groups: {missing_groups}. "
                "Disabling ablation."
            )
            return AblationConfig(enabled=False, mode=None, groups={}, raw_cfg={})

    elif mode == "backward":
        backward_cfg = abl_cfg.get("backward", {}) or {}
        candidates = backward_cfg.get("candidates", [])
        if not candidates:
            logger.warning(
                "ablation.mode='backward' but no candidates defined. "
                "Disabling ablation."
            )
            return AblationConfig(enabled=False, mode=None, groups={}, raw_cfg={})

    return AblationConfig(
        enabled=True,
        mode=mode,
        groups=groups,
        raw_cfg=abl_cfg
    )


# ============================================================================
# Expansion Functions
# ============================================================================

def _expand_scenarios(
    exp_cfg: Dict[str, Any],
    abl_cfg: AblationConfig
) -> List[Tuple[Dict[str, Any], AblationRuntimeInfo]]:
    """
    Expand experiment with scenario-based ablation.

    Each scenario defines drop_groups and/or drop columns.
    """
    results = []
    scenarios = abl_cfg.raw_cfg.get("scenarios", [])

    for scenario in scenarios:
        scenario_id = scenario.get("id", "unknown")
        drop_groups = scenario.get("drop_groups", [])
        drop_extra = scenario.get("drop", [])

        # Flatten drop_groups to column names
        drop_columns = []
        for group_name in drop_groups:
            if group_name in abl_cfg.groups:
                drop_columns.extend(abl_cfg.groups[group_name])
            else:
                logger.warning(
                    f"Scenario '{scenario_id}' references unknown group: '{group_name}'"
                )

        # Add extra drop columns
        drop_columns.extend(drop_extra)

        if not drop_columns:
            logger.warning(
                f"Scenario '{scenario_id}' has no drop columns. Skipping."
            )
            continue

        # Create runtime info
        runtime_info = AblationRuntimeInfo(
            mode="scenarios",
            kind="scenario",
            suffix=f"__abl-scn-{scenario_id}",
            scenario_id=scenario_id,
            drop_columns=drop_columns,
            groups_selected=drop_groups,
            treat_as="drop",
            columns_specified=drop_columns.copy(),
            n_columns_specified=len(drop_columns)
        )

        # Deep copy experiment config
        exp_copy = deepcopy(exp_cfg)
        exp_copy["ablation_runtime"] = asdict(runtime_info)

        results.append((exp_copy, runtime_info))

    return results


def _expand_powerset(
    exp_cfg: Dict[str, Any],
    abl_cfg: AblationConfig
) -> List[Tuple[Dict[str, Any], AblationRuntimeInfo]]:
    """
    Expand experiment with powerset-based ablation.

    Generates all combinations of candidates within size limits.
    """
    results = []
    powerset_cfg = abl_cfg.raw_cfg.get("powerset", {})

    candidates = powerset_cfg.get("candidates", [])
    treat_as = powerset_cfg.get("treat_as", "keep")
    min_size = powerset_cfg.get("min_size", 1)
    max_size = powerset_cfg.get("max_size", len(candidates))
    warn_threshold = powerset_cfg.get("warn_threshold", 50)
    hard_limit = powerset_cfg.get("hard_limit", 200)
    always_keep = powerset_cfg.get("always_keep", [])

    # Parse selection_split config (3-split mode for data leakage prevention)
    sel_split_cfg = powerset_cfg.get("selection_split", {})
    selection_split = None
    if sel_split_cfg.get("enabled", False):
        selection_split = {
            "enabled": True,
            "seeds": sel_split_cfg.get("seeds", [41, 42, 43, 44, 45]),
            "val_ratio": sel_split_cfg.get("val_ratio", 0.15)
        }
        logger.info(
            f"Powerset selection_split enabled: {len(selection_split['seeds'])} seeds, "
            f"val_ratio={selection_split['val_ratio']}"
        )

    # Compute number of combinations
    n = len(candidates)
    n_combos = compute_n_combinations(n, min_size, max_size)

    logger.info(
        f"Powerset ablation: {n} candidates, size [{min_size}, {max_size}], "
        f"total combinations: {n_combos}"
    )

    # Check limits
    if n_combos > hard_limit:
        raise ValueError(
            f"Powerset ablation would generate {n_combos} combinations, "
            f"exceeding hard_limit ({hard_limit}). "
            "Reduce candidates or adjust size limits."
        )

    if n_combos > warn_threshold:
        confirmed = ask_for_confirmation(
            f"Powerset ablation will generate {n_combos} combinations. Continue?"
        )
        if not confirmed:
            logger.info("User cancelled powerset ablation.")
            raise SystemExit(1)

    # Generate combinations
    combo_index = 0
    for k in range(min_size, min(max_size, n) + 1):
        for combo in itertools.combinations(candidates, k):
            columns = list(combo)

            if treat_as == "keep":
                runtime_info = AblationRuntimeInfo(
                    mode="powerset",
                    kind="powerset",
                    suffix=f"__abl-pow-{combo_index:02d}",
                    combo_index=combo_index,
                    keep_columns=columns,
                    always_keep_columns=always_keep,
                    treat_as="keep",
                    columns_specified=columns.copy(),
                    n_columns_specified=len(columns),
                    selection_split=selection_split
                )
            else:  # treat_as == "drop"
                runtime_info = AblationRuntimeInfo(
                    mode="powerset",
                    kind="powerset",
                    suffix=f"__abl-pow-{combo_index:02d}",
                    combo_index=combo_index,
                    drop_columns=columns,
                    always_keep_columns=always_keep,
                    treat_as="drop",
                    columns_specified=columns.copy(),
                    n_columns_specified=len(columns),
                    selection_split=selection_split
                )

            exp_copy = deepcopy(exp_cfg)
            exp_copy["ablation_runtime"] = asdict(runtime_info)
            results.append((exp_copy, runtime_info))

            combo_index += 1

    return results


def _expand_group_powerset(
    exp_cfg: Dict[str, Any],
    abl_cfg: AblationConfig,
    available_columns: Optional[List[str]] = None
) -> List[Tuple[Dict[str, Any], AblationRuntimeInfo]]:
    """
    Expand experiment with group-powerset-based ablation.

    Generates all combinations of domain groups within size limits.

    Args:
        exp_cfg: Experiment configuration
        abl_cfg: Ablation configuration
        available_columns: Feature columns available in the dataset (F).
            If provided, filters use_groups to only include groups with F∩A ≠ ∅.
    """
    results = []
    gp_cfg = abl_cfg.raw_cfg.get("group_powerset", {})

    # Determine which groups to use
    use_groups = gp_cfg.get("use_groups", list(abl_cfg.groups.keys()))
    treat_as = gp_cfg.get("treat_as", "keep")
    min_groups = gp_cfg.get("min_groups", 1)
    max_groups = gp_cfg.get("max_groups", len(use_groups))
    warn_threshold = gp_cfg.get("warn_threshold", 50)
    hard_limit = gp_cfg.get("hard_limit", 200)

    # ========================================================================
    # Pre-filter: Remove groups with no overlapping columns (F∩A = ∅)
    # ========================================================================
    if available_columns is not None:
        available_set = set(available_columns)
        original_groups = use_groups.copy()
        effective_groups = []
        skipped_groups = []

        for group_name in use_groups:
            group_cols = set(abl_cfg.groups.get(group_name, []))
            if group_cols & available_set:  # F ∩ A ≠ ∅
                effective_groups.append(group_name)
            else:
                skipped_groups.append(group_name)

        if skipped_groups:
            logger.info(
                f"[ABLATION] Skipping {len(skipped_groups)} groups with no overlapping columns: "
                f"{skipped_groups}"
            )

        use_groups = effective_groups

        if not use_groups:
            logger.warning(
                "[ABLATION] No effective groups after filtering. "
                "All specified groups have no overlapping columns with feature_set."
            )
            return results

    # Compute number of combinations
    m = len(use_groups)
    n_combos = compute_n_combinations(m, min_groups, max_groups)

    logger.info(
        f"Group powerset ablation: {m} effective groups, size [{min_groups}, {max_groups}], "
        f"total combinations: {n_combos}"
    )

    # Check limits
    if n_combos > hard_limit:
        raise ValueError(
            f"Group powerset ablation would generate {n_combos} combinations, "
            f"exceeding hard_limit ({hard_limit}). "
            "Reduce use_groups or adjust size limits."
        )

    if n_combos > warn_threshold:
        confirmed = ask_for_confirmation(
            f"Group powerset ablation will generate {n_combos} combinations. Continue?"
        )
        if not confirmed:
            logger.info("User cancelled group powerset ablation.")
            raise SystemExit(1)

    # Generate combinations
    combo_index = 0
    for k in range(min_groups, min(max_groups, m) + 1):
        for group_combo in itertools.combinations(use_groups, k):
            # Flatten group column names
            columns = []
            for group_name in group_combo:
                columns.extend(abl_cfg.groups[group_name])

            if treat_as == "keep":
                runtime_info = AblationRuntimeInfo(
                    mode="group_powerset",
                    kind="group_powerset",
                    suffix=f"__abl-gp-{combo_index:02d}",
                    combo_index=combo_index,
                    keep_columns=columns,
                    groups_selected=list(group_combo),
                    treat_as="keep",
                    columns_specified=columns.copy(),
                    n_columns_specified=len(columns)
                )
            else:  # treat_as == "drop"
                runtime_info = AblationRuntimeInfo(
                    mode="group_powerset",
                    kind="group_powerset",
                    suffix=f"__abl-gp-{combo_index:02d}",
                    combo_index=combo_index,
                    drop_columns=columns,
                    groups_selected=list(group_combo),
                    treat_as="drop",
                    columns_specified=columns.copy(),
                    n_columns_specified=len(columns)
                )

            exp_copy = deepcopy(exp_cfg)
            exp_copy["ablation_runtime"] = asdict(runtime_info)
            results.append((exp_copy, runtime_info))

            combo_index += 1

    return results


def _expand_backward(
    exp_cfg: Dict[str, Any],
    abl_cfg: AblationConfig
) -> List[Tuple[Dict[str, Any], AblationRuntimeInfo]]:
    """
    Backward elimination: 뒤에서부터 순차적으로 누적 제거.

    - candidates 리스트의 뒤에서부터 하나씩 제거
    - min_size에 도달하면 종료
    - always_keep은 항상 유지 (min_size 계산에 포함 안 됨)

    Example (10 candidates, min_size=5):
        baseline: all 10 candidates
        bwd-01: remove last -> 9 candidates
        bwd-02: remove last 2 -> 8 candidates
        ...
        bwd-05: remove last 5 -> 5 candidates (min_size reached)
    """
    results = []
    backward_cfg = abl_cfg.raw_cfg.get("backward", {})

    candidates = backward_cfg.get("candidates", [])
    always_keep = backward_cfg.get("always_keep", [])
    min_size = backward_cfg.get("min_size", 1)

    # Parse selection_split config
    sel_split_cfg = backward_cfg.get("selection_split", {})
    selection_split = None
    if sel_split_cfg.get("enabled", False):
        selection_split = {
            "enabled": True,
            "seeds": sel_split_cfg.get("seeds", [41, 42, 43, 44, 45]),
            "val_ratio": sel_split_cfg.get("val_ratio", 0.15)
        }
        logger.info(
            f"Backward selection_split enabled: {len(selection_split['seeds'])} seeds, "
            f"val_ratio={selection_split['val_ratio']}"
        )

    # Number of variants = candidates to remove until min_size
    n_variants = len(candidates) - min_size
    if n_variants <= 0:
        logger.warning(
            f"Backward ablation: min_size ({min_size}) >= candidates ({len(candidates)}). "
            "No variants to generate."
        )
        return results

    logger.info(
        f"Backward ablation: {len(candidates)} candidates, min_size={min_size}, "
        f"always_keep={len(always_keep)} -> {n_variants} variants"
    )

    # 뒤에서부터 누적 제거
    dropped_so_far = []
    for idx in range(n_variants):
        # 뒤에서 idx+1 번째 feature를 제거 대상에 추가
        drop_col = candidates[-(idx + 1)]
        dropped_so_far.append(drop_col)

        # 남은 candidates (앞에서부터 유지)
        keep_columns = candidates[:-(idx + 1)]

        runtime_info = AblationRuntimeInfo(
            mode="backward",
            kind="backward",
            suffix=f"__abl-bwd-{idx + 1:02d}",
            combo_index=idx,
            drop_columns=dropped_so_far.copy(),
            keep_columns=keep_columns,
            always_keep_columns=always_keep,
            treat_as="keep",  # keep_columns + always_keep 사용
            columns_specified=keep_columns + always_keep,
            n_columns_specified=len(keep_columns) + len(always_keep),
            selection_split=selection_split
        )

        exp_copy = deepcopy(exp_cfg)
        exp_copy["ablation_runtime"] = asdict(runtime_info)
        results.append((exp_copy, runtime_info))

    return results


# ============================================================================
# Main Expansion Function
# ============================================================================

def expand_experiment_with_ablation(
    exp_cfg: Dict[str, Any],
    abl_cfg: AblationConfig,
    available_columns: Optional[List[str]] = None
) -> List[Tuple[Dict[str, Any], AblationRuntimeInfo]]:
    """
    Expand a single experiment config with ablation variants.

    Always returns baseline first, then ablation variants if enabled.

    Args:
        exp_cfg: Single experiment configuration
        abl_cfg: Parsed ablation configuration
        available_columns: Feature columns available in the dataset (F).
            If provided, filters ablation groups to only include groups with F∩A ≠ ∅.

    Returns:
        List of (experiment_config, runtime_info) tuples.
        First element is always baseline.
    """
    results = []

    # 1. Always create baseline first
    baseline_info = AblationRuntimeInfo(
        mode=abl_cfg.mode or "",
        kind="baseline",
        suffix=""
    )
    baseline_cfg = deepcopy(exp_cfg)
    baseline_cfg["ablation_runtime"] = asdict(baseline_info)
    results.append((baseline_cfg, baseline_info))

    # 2. If ablation disabled, return baseline only
    if not abl_cfg.enabled or not abl_cfg.mode:
        return results

    # 3. Expand based on mode
    try:
        if abl_cfg.mode == "scenarios":
            ablation_variants = _expand_scenarios(exp_cfg, abl_cfg)

        elif abl_cfg.mode == "powerset":
            ablation_variants = _expand_powerset(exp_cfg, abl_cfg)

        elif abl_cfg.mode == "group_powerset":
            ablation_variants = _expand_group_powerset(
                exp_cfg, abl_cfg, available_columns=available_columns
            )

        elif abl_cfg.mode == "backward":
            ablation_variants = _expand_backward(exp_cfg, abl_cfg)

        else:
            logger.warning(f"Unknown ablation mode: {abl_cfg.mode}")
            ablation_variants = []

        results.extend(ablation_variants)

    except (ValueError, SystemExit):
        # Re-raise limit errors
        raise
    except Exception as e:
        logger.error(f"Error during ablation expansion: {e}")
        # Return baseline only on error
        return results[:1]

    logger.info(
        f"Ablation expansion complete: 1 baseline + {len(results) - 1} variants"
    )
    return results

