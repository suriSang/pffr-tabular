"""
Experiment ID Parsing Utilities

Common parser for experiment IDs with seed and ablation suffixes.
Used by robustness_summary and ablation_summary modules.

Naming convention:
    [suite_name]__[axes_group]__f-[feature_set]__t-[target_set]__m-[model_set][__abl-<mode>-<id>][__seed-<N>]

Examples:
    suite_1__hier__f-all__t-awgs__m-xgb
    suite_1__hier__f-all__t-awgs__m-xgb__seed-2021
    suite_1__hier__f-all__t-awgs__m-xgb__abl-scn-no_DEMO
    suite_1__hier__f-all__t-awgs__m-xgb__abl-scn-no_DEMO__seed-2021
"""

import re
from dataclasses import dataclass
from typing import Optional


# ============================================================================
# Constants
# ============================================================================

SEED_PREFIX = "__seed-"
ABL_PREFIX = "__abl-"

# Mode short codes to full names
ABL_MODE_MAP = {
    "scn": "scenarios",
    "pow": "powerset",
    "gp": "group_powerset",
    "bwd": "backward",
}


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class ExperimentIdParts:
    """Parsed components of an experiment ID."""
    full_id: str              # 전체 experiment_id
    canonical_id: str         # seed 제거 (robustness에서 사용)
    base_id: str              # seed + ablation 둘 다 제거
    seed: Optional[int]       # seed 값 (정수)
    ablation_mode: Optional[str]   # "scenarios" | "powerset" | "group_powerset" | None
    ablation_id: Optional[str]     # "no_DEMO", "03", "05" 등
    ablation_suffix: str           # "__abl-scn-no_DEMO" or ""

    # Derived fields for convenience
    @property
    def has_seed(self) -> bool:
        return self.seed is not None

    @property
    def has_ablation(self) -> bool:
        return self.ablation_mode is not None

    @property
    def is_baseline(self) -> bool:
        return not self.has_ablation


# ============================================================================
# Parser Functions
# ============================================================================

def parse_experiment_id(exp_id: str) -> ExperimentIdParts:
    """
    Parse experiment ID into components.

    Args:
        exp_id: Full experiment ID string

    Returns:
        ExperimentIdParts with all parsed components

    Examples:
        >>> parts = parse_experiment_id("suite__f-all__t-awgs__m-xgb__abl-scn-no_DEMO__seed-2021")
        >>> parts.base_id
        'suite__f-all__t-awgs__m-xgb'
        >>> parts.canonical_id
        'suite__f-all__t-awgs__m-xgb__abl-scn-no_DEMO'
        >>> parts.seed
        2021
        >>> parts.ablation_mode
        'scenarios'
        >>> parts.ablation_id
        'no_DEMO'
    """
    full = exp_id

    # 1) Extract and remove seed suffix
    seed = None
    canonical = full

    if SEED_PREFIX in full:
        # Find last occurrence of __seed-
        idx = full.rfind(SEED_PREFIX)
        seed_str = full[idx + len(SEED_PREFIX):]
        try:
            seed = int(seed_str)
        except ValueError:
            seed = None  # Invalid seed format, treat as no seed
        canonical = full[:idx]

    # Now canonical has __seed-... removed

    # 2) Extract and remove ablation suffix
    base = canonical
    ablation_mode = None
    ablation_id = None
    ablation_suffix = ""

    # Split by "__" and check last token
    tokens = canonical.split("__")
    last_token = tokens[-1] if tokens else ""

    if last_token.startswith("abl-"):
        # Parse: "abl-scn-no_DEMO" or "abl-pow-03" or "abl-gp-05"
        rest = last_token[len("abl-"):]  # "scn-no_DEMO"

        if "-" in rest:
            mode_short, abl_id = rest.split("-", 1)
        else:
            mode_short, abl_id = rest, ""

        ablation_suffix = "__" + last_token
        ablation_id = abl_id if abl_id else None

        # Map short code to full mode name
        ablation_mode = ABL_MODE_MAP.get(mode_short)

        # Remove ablation token from base
        base = "__".join(tokens[:-1]) if len(tokens) > 1 else ""

    # If no ablation, base == canonical
    if not base:
        base = canonical

    return ExperimentIdParts(
        full_id=full,
        canonical_id=canonical,
        base_id=base,
        seed=seed,
        ablation_mode=ablation_mode,
        ablation_id=ablation_id,
        ablation_suffix=ablation_suffix,
    )


def extract_axes_from_base_id(base_id: str) -> dict:
    """
    Extract axes components (feature_set, target_set, model_set, axes_group) from base_id.

    Args:
        base_id: Base experiment ID (without seed and ablation suffixes)

    Returns:
        Dict with axes_group, feature_set, target_set, model_set
    """
    result = {
        "axes_group": None,
        "feature_set": None,
        "target_set": None,
        "model_set": None,
    }

    # Parse f-xxx (feature_set)
    f_match = re.search(r'__f-([^_]+(?:_[^_]+)*?)(?=__[tm]-|$)', base_id)
    if f_match:
        result["feature_set"] = f_match.group(1)

    # Parse t-xxx (target_set)
    t_match = re.search(r'__t-([^_]+(?:_[^_]+)*?)(?=__[fm]-|$)', base_id)
    if t_match:
        result["target_set"] = t_match.group(1)

    # Parse m-xxx (model_set)
    m_match = re.search(r'__m-([^_]+(?:_[^_]+)*?)(?=__[ft]-|$)', base_id)
    if m_match:
        result["model_set"] = m_match.group(1)

    # Parse axes_group (between suite_name and f-)
    parts = base_id.split("__")
    if len(parts) >= 3 and parts[1] and not parts[1].startswith(("f-", "t-", "m-")):
        result["axes_group"] = parts[1]

    return result

