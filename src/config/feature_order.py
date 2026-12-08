"""
Feature Order Configuration

Defines canonical ordering of features to ensure reproducibility across experiments.

Background:
XGBoost with colsample_bytree < 1.0 is sensitive to feature column order, causing
non-reproducible results when the same features appear in different orders.
This module enforces a consistent canonical order.

The canonical order prevents feature-order drift when configs assemble the same
columns from multiple source tables.
"""

from typing import List

# =============================================================================
# Canonical Feature Order (61 base features)
# =============================================================================
# Features are grouped by domain for readability and maintainability.
# New features not in this list will be appended in alphabetical order.

CANONICAL_FEATURE_ORDER: List[str] = [
    # =========================================================================
    # Demographics (4 features)
    # =========================================================================
    "age",
    "body_mass_index",
    "highest_education_level",
    "waist_to_hip_ratio_whr",

    # =========================================================================
    # History - Falls (3 features)
    # =========================================================================
    "history_of_falls_0_no_1_yes",
    "number_of_falls",
    "fear_of_falling",

    # =========================================================================
    # History - Diseases (14 features)
    # =========================================================================
    "cerebrovascular_disease",
    "hypertension",
    "hyperlipidemia",
    "diabetes_mellitus",
    "gastrointestinal_disease",
    "cardiovascular_diseaseanginamyocardial_infarction",
    "liver_disease",
    "respiratory_disease",
    "glaucomacataract",
    "osteoporosis",
    "low_back_pain",
    "knee_joint_pain",
    "hip_joint_pain",
    "total_number_of_comorbidities",

    # =========================================================================
    # Questionnaires (4 features)
    # =========================================================================
    "cognitive",
    "sleep",
    "stress",
    "quality_of_life",

    # =========================================================================
    # Gait - SWS (Slow Walking Speed) (8 features)
    # =========================================================================
    "gait_sws_average_stride_length",
    "gait_sws_average_stride_time_s",
    "gait_sws_average_double_support_percent",
    "gait_sws_average_stance_phase_percent",
    "gait_sws_stride_length_coefficient_of_variation",
    "gait_sws_stride_time_coefficient_of_variation",
    "gait_sws_double_support_coefficient_of_variation",
    "gait_sws_stance_phase_coefficient_of_variation",

    # =========================================================================
    # Gait - PWS (Preferred Walking Speed) (8 features)
    # =========================================================================
    "gait_pws_average_stride_length",
    "gait_pws_average_stride_time",
    "gait_pws_average_double_support",
    "gait_pws_average_stance_phase",
    "gait_pws_stride_length_coefficient_of_variation",
    "gait_pws_stride_time_coefficient_of_variation",
    "gait_pws_double_support_coefficient_of_variation",
    "gait_pws_stance_phase_coefficient_of_variation",

    # =========================================================================
    # Gait - FWS (Fast Walking Speed) (8 features)
    # =========================================================================
    "gait_fws_average_stride_length",
    "gait_fws_average_stride_time",
    "gait_fws_average_double_support",
    "gait_fws_average_stance_phase",
    "gait_fws_stride_length_coefficient_of_variation",
    "gait_fws_stride_time_coefficient_of_variation",
    "gait_fws_double_support_coefficient_of_variation",
    "gait_fws_stance_phase_coefficient_of_variation",

    # =========================================================================
    # Physical Function (10 features)
    # =========================================================================
    "armcurl_max",
    "sitreach_l",
    "sitreach_r",
    "tug_min_s",
    "backscratch_l",
    "backscratch_r",
    "balance_ols",
    "6mwt",
    "five_times_sit_to_stand",
    "floor_transfer_time",

    # =========================================================================
    # Gender (1 feature)
    # =========================================================================
    "gender_1_m_2_f",
]

# =============================================================================
# Stage1 Derived Features Order (Hierarchical Pipeline)
# =============================================================================
# When Stage1 predictions are added to Stage2/3, they must appear in this order
# after the canonical base features.

STAGE1_DERIVED_ORDER: List[str] = [
    "speed_pws_mps",  # Preferred walking speed
    "grip_kg",        # Handgrip strength
    "mets_week",      # Physical activity level
]


def get_canonical_order() -> List[str]:
    """
    Get the canonical feature order.

    Returns:
        List of feature names in canonical order
    """
    return CANONICAL_FEATURE_ORDER.copy()


def get_stage1_order() -> List[str]:
    """
    Get the Stage1 derived feature order.

    Returns:
        List of Stage1 target names in canonical order
    """
    return STAGE1_DERIVED_ORDER.copy()


def validate_canonical_order() -> None:
    """
    Validate the canonical order list for duplicates and consistency.

    Raises:
        ValueError: If duplicates found or other issues
    """
    # Check for duplicates
    if len(CANONICAL_FEATURE_ORDER) != len(set(CANONICAL_FEATURE_ORDER)):
        duplicates = [
            x for x in CANONICAL_FEATURE_ORDER
            if CANONICAL_FEATURE_ORDER.count(x) > 1
        ]
        raise ValueError(f"Duplicate features in CANONICAL_FEATURE_ORDER: {set(duplicates)}")

    # Check Stage1 order
    if len(STAGE1_DERIVED_ORDER) != len(set(STAGE1_DERIVED_ORDER)):
        duplicates = [
            x for x in STAGE1_DERIVED_ORDER
            if STAGE1_DERIVED_ORDER.count(x) > 1
        ]
        raise ValueError(f"Duplicate features in STAGE1_DERIVED_ORDER: {set(duplicates)}")


# Run validation on import
validate_canonical_order()

