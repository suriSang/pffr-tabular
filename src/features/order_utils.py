"""
Feature Order Utilities

Functions for enforcing canonical feature ordering across the pipeline.
"""

import hashlib
import pandas as pd
from typing import List, Optional
from ..config.feature_order import CANONICAL_FEATURE_ORDER, STAGE1_DERIVED_ORDER
from ..utils.logger import get_logger

logger = get_logger("FeatureOrder")


def apply_canonical_order(
    df: pd.DataFrame,
    id_column: Optional[str] = None,
    warn_unknown: bool = False
) -> pd.DataFrame:
    """
    Apply canonical ordering to DataFrame columns.

    Algorithm:
    1. Keep ID column first (if specified)
    2. Order features in CANONICAL_FEATURE_ORDER that exist in df
    3. Append remaining features (not in canonical list) in alphabetical order

    This ensures:
    - Known clinical features always appear in the same order
    - New features (engineered, derived, etc.) are appended consistently
    - All columns are preserved, only reordered

    Args:
        df: Input DataFrame
        id_column: Name of ID column to keep first (e.g., "no")
        warn_unknown: If True, log warning for features not in canonical order

    Returns:
        DataFrame with columns reordered

    Example:
        >>> df = pd.DataFrame({
        ...     'no': [1, 2, 3],
        ...     'gender_1_m_2_f': [1, 2, 1],
        ...     'age': [65, 70, 75],
        ...     'new_feature': [0.1, 0.2, 0.3]
        ... })
        >>> ordered_df = apply_canonical_order(df, id_column='no')
        >>> list(ordered_df.columns)
        ['no', 'age', 'gender_1_m_2_f', 'new_feature']  # ID, canonical, then ABC
    """
    cols = list(df.columns)

    # Separate ID column if specified
    if id_column and id_column in cols:
        non_id_cols = [c for c in cols if c != id_column]
    else:
        id_column = None
        non_id_cols = cols

    # 1. Features in canonical order that exist in df
    canonical_present = [c for c in CANONICAL_FEATURE_ORDER if c in non_id_cols]

    # 2. Remaining features not in canonical list (sorted alphabetically)
    canonical_set = set(CANONICAL_FEATURE_ORDER)
    remaining = sorted([c for c in non_id_cols if c not in canonical_set])

    # Log unknown features if requested
    if warn_unknown and remaining:
        logger.warning(
            f"Found {len(remaining)} features not in CANONICAL_FEATURE_ORDER. "
            f"These will be appended in alphabetical order: {remaining[:5]}..."
        )

    # 3. Build final column order
    if id_column:
        new_order = [id_column] + canonical_present + remaining
    else:
        new_order = canonical_present + remaining

    return df[new_order]


def apply_stage1_order(
    stage1_preds: dict,
    prefix: str = "stage1_pred_"
) -> pd.DataFrame:
    """
    Convert Stage1 predictions dict to DataFrame with canonical column order.

    Args:
        stage1_preds: Dict of {target_name: predictions_array}
        prefix: Prefix to add to column names

    Returns:
        DataFrame with columns in STAGE1_DERIVED_ORDER

    Example:
        >>> preds = {'grip_kg': [...], 'speed_pws_mps': [...], 'mets_week': [...]}
        >>> df = apply_stage1_order(preds)
        >>> list(df.columns)
        ['stage1_pred_speed_pws_mps', 'stage1_pred_grip_kg', 'stage1_pred_mets_week']
    """
    # Order predictions according to STAGE1_DERIVED_ORDER
    ordered_data = {}
    for target_name in STAGE1_DERIVED_ORDER:
        if target_name in stage1_preds:
            col_name = f"{prefix}{target_name}"
            ordered_data[col_name] = stage1_preds[target_name]

    # Add any remaining predictions not in canonical order (alphabetically)
    remaining_targets = sorted([t for t in stage1_preds.keys() if t not in STAGE1_DERIVED_ORDER])
    for target_name in remaining_targets:
        col_name = f"{prefix}{target_name}"
        ordered_data[col_name] = stage1_preds[target_name]
        logger.warning(
            f"Stage1 target '{target_name}' not in STAGE1_DERIVED_ORDER. "
            f"Appending to end."
        )

    return pd.DataFrame(ordered_data)


def compute_feature_order_hash(columns: List[str]) -> str:
    """
    Compute SHA256 hash of feature column order.

    This hash enables tracking and auditing of feature order changes
    across experiments. Identical feature sets in different orders
    will produce different hashes.

    Args:
        columns: List of column names in order

    Returns:
        Hexadecimal hash string (first 16 characters)

    Example:
        >>> cols1 = ['age', 'gender', 'bmi']
        >>> cols2 = ['gender', 'age', 'bmi']
        >>> compute_feature_order_hash(cols1) != compute_feature_order_hash(cols2)
        True
    """
    # Join columns with delimiter and encode
    columns_str = "|".join(columns)
    hash_obj = hashlib.sha256(columns_str.encode('utf-8'))

    # Return first 16 characters of hex digest
    return hash_obj.hexdigest()[:16]


def validate_feature_order(
    df: pd.DataFrame,
    expected_order: Optional[List[str]] = None,
    id_column: Optional[str] = None
) -> dict:
    """
    Validate that DataFrame columns follow expected order.

    Args:
        df: DataFrame to validate
        expected_order: Expected column order (defaults to CANONICAL_FEATURE_ORDER)
        id_column: ID column to exclude from validation

    Returns:
        Dict with validation results:
        {
            'is_canonical': bool,
            'mismatches': List[tuple],  # [(position, expected, actual)]
            'unknown_features': List[str],
            'feature_order_hash': str
        }
    """
    if expected_order is None:
        expected_order = CANONICAL_FEATURE_ORDER

    cols = [c for c in df.columns if c != id_column] if id_column else list(df.columns)

    # Find features in canonical order
    canonical_present = [c for c in expected_order if c in cols]

    # Find unknown features
    expected_set = set(expected_order)
    unknown = [c for c in cols if c not in expected_set]

    # Check if order matches
    mismatches = []
    for i, expected_col in enumerate(canonical_present):
        if i < len(cols) and cols[i] != expected_col:
            mismatches.append((i, expected_col, cols[i]))

    is_canonical = (len(mismatches) == 0) and (
        unknown == [] or unknown == sorted(unknown)
    )

    return {
        'is_canonical': is_canonical,
        'mismatches': mismatches,
        'unknown_features': unknown,
        'feature_order_hash': compute_feature_order_hash(cols)
    }


def log_feature_order_info(df: pd.DataFrame, id_column: Optional[str] = None):
    """
    Log information about feature ordering in DataFrame.

    Args:
        df: DataFrame to analyze
        id_column: ID column to exclude from analysis
    """
    cols = [c for c in df.columns if c != id_column] if id_column else list(df.columns)

    # Count canonical vs unknown
    canonical_present = [c for c in CANONICAL_FEATURE_ORDER if c in cols]
    unknown = [c for c in cols if c not in set(CANONICAL_FEATURE_ORDER)]

    logger.info(f"Feature order info:")
    logger.info(f"  Total features: {len(cols)}")
    logger.info(f"  Canonical features: {len(canonical_present)}")
    logger.info(f"  Unknown features: {len(unknown)}")
    logger.info(f"  Feature order hash: {compute_feature_order_hash(cols)}")

    if unknown:
        logger.info(f"  Unknown feature names: {unknown[:5]}{'...' if len(unknown) > 5 else ''}")

