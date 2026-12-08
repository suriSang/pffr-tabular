"""
Diagnostic tools for the public release.

Public surface is intentionally narrow and accessed through the orchestrator
and the individual analysis modules:
- config: diagnostics configuration resolver
- diagnostics_orchestrator: integrated runner used by diagnose mode
- shap_analysis: SHAP-based feature attribution
- threshold_analysis: threshold sweep with fixed 0.5 and balanced-accuracy optimum
"""

__all__ = []
