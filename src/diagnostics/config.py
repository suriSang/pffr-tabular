"""
Experiment diagnostics configuration.

Only threshold operating-point analysis and SHAP are exposed in this release.
"""

from typing import Any, Dict


DIAGNOSTIC_MODULES = [
    "threshold_analysis",
    "shap",
]


DEFAULT_THRESHOLD_ANALYSIS_CONFIG = {
    "enabled": True,
    "thresholds": "auto",
    "auto_grid": {
        "min": 0.0,
        "max": 1.0,
        "step": 0.01,
    },
    "default_threshold": 0.5,
    "metric_for_optimal": "balanced_accuracy",
}


PROFILE_NONE = {
    "threshold_analysis": False,
    "shap": False,
}

PROFILE_LIGHT = {
    "threshold_analysis": True,
    "shap": False,
}

PROFILE_FULL = {
    "threshold_analysis": True,
    "shap": True,
}


def _enabled_value(module_name: str, value: Any, default: bool) -> Any:
    if isinstance(value, dict):
        merged = value.copy()
        merged.setdefault("enabled", default)
        return merged
    if value is None:
        return default
    return bool(value)


def resolve_diagnostics_config(exp_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Resolve diagnostics profile and module switches from an experiment config.
    """
    diag_cfg = (exp_cfg or {}).get("diagnostics", {}) or {}

    if "enabled" in diag_cfg and "profile" not in diag_cfg:
        profile = "light" if diag_cfg["enabled"] else "none"
    else:
        profile = diag_cfg.get("profile", "light")

    if profile == "none":
        modules: Dict[str, Any] = PROFILE_NONE.copy()
    elif profile == "full":
        modules = PROFILE_FULL.copy()
    elif profile == "light":
        modules = PROFILE_LIGHT.copy()
    elif profile == "custom":
        modules = PROFILE_NONE.copy()
    else:
        raise ValueError(f"Unknown diagnostics profile: {profile}")

    user_modules = diag_cfg.get("modules") or {}
    if profile != "none":
        for name, module_cfg in user_modules.items():
            if name not in DIAGNOSTIC_MODULES:
                continue
            modules[name] = _enabled_value(
                name,
                module_cfg,
                default=bool(modules.get(name, False)),
            )

    return {
        "profile": profile,
        "modules": modules,
    }

