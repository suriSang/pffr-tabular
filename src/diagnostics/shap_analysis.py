"""
SHAP-based Feature Importance Analysis Module

연구의 PFFR 분류 모델을 위한 SHAP 기반 특성 기여도 분석

- pf_end_to_end: PFFR 예측 함수 출력에 대한 SHAP
- pf_stage3: Stage 3 XGBoost combiner에 대한 직접 SHAP
  - Stage 3 모델이 있으면 자동 사용 (TreeExplainer - 빠르고 정확)
  - meta_only 모드: stage2_proba_S/W/I + optional stage1_pred features
  - hybrid_all 모드: X_base + stage1 + stage2 features
- pf_chain: Hierarchical 파이프라인에서 S/W/I SHAP를 alpha 가중 결합 (Stage 3 없을 때 fallback)
- Stage별 raw SHAP 저장 (stage1, stage2)
"""

from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union
import logging
import json
import pickle

import numpy as np
import pandas as pd

# Selection split for 3-split mode (data leakage prevention)
from ..features.splitter import selection_split

# SHAP is optional dependency
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    shap = None

logger = logging.getLogger(__name__)


# ============================================================================
# Utility Functions
# ============================================================================

def _subsample_df(
    df: pd.DataFrame,
    max_samples: Optional[int],
    random_state: int = 2025
) -> pd.DataFrame:
    """DataFrame을 최대 샘플 수로 서브샘플링"""
    if max_samples is None or len(df) <= max_samples:
        return df
    return df.sample(n=max_samples, random_state=random_state)


def _compute_global_shap_summary(shap_df: pd.DataFrame) -> pd.DataFrame:
    """
    Raw SHAP DataFrame에서 global summary 계산

    Args:
        shap_df: columns=['sample_id', 'feature', 'shap_value', ...]

    Returns:
        Global summary DataFrame with columns:
        [feature, mean_shap, mean_abs_shap, std_abs_shap, n_samples, share_abs_shap, cum_share]
    """
    agg = (
        shap_df
        .groupby("feature")["shap_value"]
        .agg(
            mean_shap="mean",
            mean_abs_shap=lambda s: s.abs().mean(),
            std_abs_shap=lambda s: s.abs().std(),
            n_samples="count"
        )
        .reset_index()
    )

    # 중요도 비율 계산
    total = agg["mean_abs_shap"].sum()
    if total > 0:
        agg["share_abs_shap"] = agg["mean_abs_shap"] / total
    else:
        agg["share_abs_shap"] = 0.0

    agg = agg.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    agg["cum_share"] = agg["share_abs_shap"].cumsum()

    return agg


def _compute_shap_summary_numbers(global_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Global SHAP summary에서 요약 숫자 계산

    Returns:
        {
            "n_features": int,
            "top_k_coverage": {"k3": float, "k5": float, "k10": float},
            "shap_gini": float,  # Herfindahl index
            "top_features": [{"feature": str, "share_abs_shap": float}, ...]
        }
    """
    shares = global_df["share_abs_shap"].values
    n_feat = len(shares)

    def top_k_cov(k: int) -> float:
        if n_feat == 0:
            return 0.0
        k = min(k, n_feat)
        return float(np.sort(shares)[::-1][:k].sum())

    k3 = top_k_cov(3)
    k5 = top_k_cov(5)
    k10 = top_k_cov(10)

    # Concentration index (Herfindahl)
    shap_gini = float((shares ** 2).sum()) if n_feat > 0 else 0.0

    # Top 3 features
    top_features = []
    for _, row in global_df.head(3).iterrows():
        top_features.append({
            "feature": row["feature"],
            "share_abs_shap": float(row["share_abs_shap"]),
        })

    return {
        "n_features": int(n_feat),
        "top_k_coverage": {"k3": k3, "k5": k5, "k10": k10},
        "shap_gini": shap_gini,
        "top_features": top_features,
    }


def _compute_foldwise_importance(
    fold_shap_values: List[np.ndarray],
    fold_sample_counts: List[int],
    feature_names: List[str]
) -> pd.DataFrame:
    """
    Fold별 mean_abs_shap -> 가중평균 + std/CI 계산

    Args:
        fold_shap_values: 각 fold의 SHAP values [(n_k, n_features), ...]
        fold_sample_counts: 각 fold의 샘플 수 [n_0, n_1, ...]
        feature_names: 피처 이름 리스트

    Returns:
        DataFrame with columns:
        [feature, mean_abs_shap, std_across_folds, ci_lower, ci_upper, n_folds, ...]
    """
    from scipy import stats

    # 1. Fold별 importance 계산
    fold_importances = []
    fold_mean_shap = []
    for shap_vals in fold_shap_values:
        imp = np.abs(shap_vals).mean(axis=0)  # (n_features,)
        mean_shap = shap_vals.mean(axis=0)  # (n_features,)
        fold_importances.append(imp)
        fold_mean_shap.append(mean_shap)

    fold_importances = np.array(fold_importances)  # (n_folds, n_features)
    fold_mean_shap = np.array(fold_mean_shap)  # (n_folds, n_features)

    n_folds = len(fold_shap_values)

    # 2. 가중 평균 (샘플 수 가중)
    weights = np.array(fold_sample_counts) / sum(fold_sample_counts)
    mean_abs_shap = np.average(fold_importances, axis=0, weights=weights)
    mean_shap = np.average(fold_mean_shap, axis=0, weights=weights)

    # 3. Fold간 weighted std
    # 가중 평균과 일관되게 weighted variance 사용
    if n_folds > 1:
        # Weighted variance: Σ w_i * (x_i - μ_weighted)^2
        variance = np.average((fold_importances - mean_abs_shap)**2, axis=0, weights=weights)
        # Bessel's correction for weighted sample variance
        # V_corrected = V * n / (n - 1) where n = n_folds (not sum of weights)
        std_across_folds = np.sqrt(variance * n_folds / (n_folds - 1))
    else:
        std_across_folds = np.zeros(len(feature_names))

    # 4. 95% CI (t-distribution, n_folds-1 df)
    # 컬럼명을 ci_lower_across_folds로 변경하여 "fold variability 기반"임을 명시
    if n_folds > 1:
        se = std_across_folds / np.sqrt(n_folds)
        t_crit = stats.t.ppf(0.975, n_folds - 1)
        ci_lower_across_folds = mean_abs_shap - t_crit * se
        ci_upper_across_folds = mean_abs_shap + t_crit * se
    else:
        ci_lower_across_folds = mean_abs_shap
        ci_upper_across_folds = mean_abs_shap

    # 5. 샘플 내 std (각 fold 내에서 abs(shap)의 std, 가중 평균)
    fold_std_within = []
    for shap_vals in fold_shap_values:
        std_within = np.abs(shap_vals).std(axis=0)  # (n_features,)
        fold_std_within.append(std_within)
    fold_std_within = np.array(fold_std_within)
    std_abs_shap = np.average(fold_std_within, axis=0, weights=weights)

    # 6. 중요도 비율 계산
    total = mean_abs_shap.sum()
    share_abs_shap = mean_abs_shap / total if total > 0 else np.zeros_like(mean_abs_shap)

    # 7. DataFrame 생성 및 정렬
    # CI 컬럼명을 '_across_folds'로 변경하여 fold variability 기반임을 명시
    result_df = pd.DataFrame({
        'feature': feature_names,
        'mean_shap': mean_shap,
        'mean_abs_shap': mean_abs_shap,
        'std_abs_shap': std_abs_shap,
        'std_across_folds': std_across_folds,
        'ci_lower_across_folds': ci_lower_across_folds,
        'ci_upper_across_folds': ci_upper_across_folds,
        'n_folds': n_folds,
        'n_samples': sum(fold_sample_counts),
        'share_abs_shap': share_abs_shap,
    })

    result_df = result_df.sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
    result_df['cum_share'] = result_df['share_abs_shap'].cumsum()

    return result_df


# ============================================================================
# Model Loading Functions
# ============================================================================

def _load_simple_xgb_model(model_path: Path) -> Any:
    """
    Simple XGBoost 모델 로드 (.pkl 또는 .json 형식)

    Returns:
        XGBoost model object (Booster or Classifier/Regressor)
    """
    import xgboost as xgb

    # Metadata 로드
    metadata_path = model_path.with_suffix('.json')
    task = 'classification'  # default

    if metadata_path.exists():
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        task = metadata.get('task', 'classification')

    # 모델 로드
    if task == 'classification':
        model = xgb.XGBClassifier()
    else:
        model = xgb.XGBRegressor()

    model.load_model(str(model_path))

    return model


def _load_oof_trainer_models(trainer_dir: Path) -> Tuple[List[Any], str]:
    """
    OOF Trainer의 fold 모델들 로드

    Returns:
        (list of fold models, task type)
    """
    import xgboost as xgb

    metadata_path = trainer_dir / "trainer_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Trainer metadata not found: {metadata_path}")

    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    task = metadata.get('task', 'classification')
    n_folds = metadata.get('n_folds', 5)

    fold_models = []
    for i in range(n_folds):
        # Try .ubj (new format) first, then .json (legacy)
        fold_path = trainer_dir / f"fold_{i}_model.ubj"
        if not fold_path.exists():
            fold_path = trainer_dir / f"fold_{i}_model.json"
        
        if fold_path.exists():
            if task == 'classification':
                model = xgb.XGBClassifier()
            else:
                model = xgb.XGBRegressor()
            model.load_model(str(fold_path))
            fold_models.append(model)

    return fold_models, task


def _load_models_for_stage(
    models_dir: Path,
    stage: str
) -> Dict[str, Dict[str, Any]]:
    """
    특정 stage의 모델들 로드

    Args:
        models_dir: models/ 디렉토리 경로
        stage: "stage1", "stage2", or "pf_direct"

    Returns:
        Dict of {target_name: {"model": model_or_list, "is_oof": bool, "task": str}}
    """
    stage_dir = models_dir / stage
    if not stage_dir.exists():
        return {}

    models = {}

    # Check all items in stage directory
    for item in stage_dir.iterdir():
        item_name = item.stem if item.is_file() else item.name
        
        # Remove .pkl suffix if present (for directory names like S.pkl/)
        if item_name.endswith('.pkl'):
            item_name = item_name[:-4]
        
        # Skip if already processed
        if item_name in models:
            continue
            
        # Case 1: Directory with trainer_metadata.json (OOF trainer)
        if item.is_dir() and (item / "trainer_metadata.json").exists():
            try:
                fold_models, task = _load_oof_trainer_models(item)
                if fold_models:
                    # fold_indices 로드 (OOF SHAP용)
                    fold_indices = {}
                    metadata_path = item / "trainer_metadata.json"
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                        fold_indices = metadata.get('fold_indices', {})

                    models[item_name] = {
                        "model": fold_models,
                        "is_oof": True,
                        "task": task,
                        "fold_indices": fold_indices
                    }
            except Exception as e:
                logger.warning(f"Failed to load OOF trainer {item}: {e}")
        
        # Case 2: .pkl file (simple model)
        elif item.is_file() and item.suffix == '.pkl':
            try:
                model = _load_simple_xgb_model(item)
                metadata_path = item.with_suffix('.json')
                task = 'classification'
                if metadata_path.exists():
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        task = json.load(f).get('task', 'classification')
                models[item_name] = {
                    "model": model,
                    "is_oof": False,
                    "task": task
                }
            except Exception as e:
                logger.warning(f"Failed to load model {item}: {e}")

    return models


# ============================================================================
# SHAP Computation Functions
# ============================================================================

def _compute_shap_xgb_single(
    model: Any,
    X: pd.DataFrame,
    task: str = 'classification'
) -> np.ndarray:
    """
    단일 XGBoost 모델에 대한 SHAP 값 계산

    Returns:
        SHAP values array (n_samples, n_features)
        Classification의 경우 positive class SHAP만 반환
    """
    # Ensure X is 2D (fixes SHAP IndexError when X is Series or 1D array)
    def _ensure_2d(data):
        if isinstance(data, pd.Series):
            return data.to_frame().T  # (n_features,) -> (1, n_features)
        if isinstance(data, np.ndarray) and data.ndim == 1:
            return data.reshape(1, -1)
        return data

    X = _ensure_2d(X)
    original_n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)

    # Handle single-row case: duplicate to avoid xgboost/shap internal squeeze issues
    duplicated = False
    if original_n_samples == 1:
        if isinstance(X, pd.DataFrame):
            X = pd.concat([X, X], axis=0, ignore_index=True)
        else:
            X = np.vstack([X, X])
        duplicated = True

    # Handle XGBModel wrapper - extract underlying model
    actual_model = model.model if hasattr(model, 'model') else model

    # Use XGBClassifier directly (not booster) for proper output handling
    # This fixes IndexError in SHAP library for binary classification
    try:
        explainer = shap.TreeExplainer(actual_model)
        shap_values = explainer.shap_values(X)
    except Exception as e:
        # Fallback: try with booster if XGBClassifier fails
        logger.warning(f"TreeExplainer with model failed ({e}), trying with booster...")
        if hasattr(actual_model, 'get_booster'):
            booster = actual_model.get_booster()
        else:
            booster = actual_model
        explainer = shap.TreeExplainer(booster)
        shap_values = explainer.shap_values(X)

    # If we duplicated, take only first row
    if duplicated:
        if isinstance(shap_values, list):
            shap_values = [sv[:1] for sv in shap_values]
        elif hasattr(shap_values, 'shape'):
            shap_values = shap_values[:1]

    # Classification: shap_values is list [neg, pos] or array with shape (n, f, 2)
    if task == 'classification':
        if isinstance(shap_values, list):
            return shap_values[1]  # positive class
        elif hasattr(shap_values, 'shape') and len(shap_values.shape) == 3:
            return shap_values[:, :, 1]

    return shap_values


def _compute_shap_xgb_oof(
    fold_models: List[Any],
    X: pd.DataFrame,
    task: str = 'classification'
) -> np.ndarray:
    """
    OOF Trainer (여러 fold 모델)에 대한 SHAP 값 계산 - fold 평균

    Returns:
        Averaged SHAP values across folds (n_samples, n_features)
    """
    all_shap = []
    for model in fold_models:
        shap_vals = _compute_shap_xgb_single(model, X, task)
        all_shap.append(shap_vals)

    return np.mean(all_shap, axis=0)


def _compute_shap_kernel(
    predict_fn,
    X: pd.DataFrame,
    background: pd.DataFrame,
    nsamples: int = 100,
    random_state: int = 42
) -> np.ndarray:
    """
    KernelExplainer를 사용한 SHAP 계산 (non-tree pipelines)

    Args:
        predict_fn: 예측 함수 (X -> probabilities)
        X: 설명할 데이터
        background: Background 데이터
        nsamples: KernelExplainer nsamples 파라미터
        random_state: 재현성을 위한 랜덤 시드

    Returns:
        SHAP values array (n_samples, n_features)
    """
    # KernelExplainer는 Monte Carlo 샘플링 기반이므로 시드 설정 필요
    np.random.seed(random_state)

    explainer = shap.KernelExplainer(predict_fn, background.values)
    shap_values = explainer.shap_values(X.values, nsamples=nsamples)

    return shap_values


# ============================================================================
# Raw SHAP CSV Creation
# ============================================================================

def _create_raw_shap_df(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    y_true: Optional[np.ndarray],
    y_pred: Optional[np.ndarray],
    proba: Optional[np.ndarray],
    target_name: str
) -> pd.DataFrame:
    """
    SHAP values를 long-format DataFrame으로 변환

    Returns:
        DataFrame with columns:
        [sample_id, feature, shap_value, y_true, y_pred, proba, target]
    """
    n_samples, n_features = shap_values.shape
    feature_names = X.columns.tolist()

    records = []
    for i in range(n_samples):
        sample_id = X.index[i] if hasattr(X.index, '__iter__') else i
        for j, feat in enumerate(feature_names):
            rec = {
                "sample_id": sample_id,
                "feature": feat,
                "shap_value": float(shap_values[i, j]),
                "y_true": y_true[i] if y_true is not None else None,
                "y_pred": y_pred[i] if y_pred is not None else None,
                "proba": proba[i] if proba is not None else None,
                "target": target_name
            }
            records.append(rec)

    return pd.DataFrame(records)


# ============================================================================
# TEST SHAP Computation
# ============================================================================

def _compute_shap_test_foldwise(
    fold_models: List[Any],
    X_test: pd.DataFrame,
    task: str = 'classification'
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    TEST 샘플에 대한 SHAP 계산 + fold-wise 집계

    모든 fold 모델이 동일한 test set에 대해 SHAP 계산.
    최종 모델 해석/설명 (논문 Figure)용.

    per-fold raw SHAP도 저장 (fold 컬럼 추가)

    Args:
        fold_models: OOF fold 모델 리스트
        X_test: 테스트 데이터
        task: 'classification' or 'regression'

    Returns:
        - raw_df: test 샘플의 raw SHAP (long format, per-fold 포함)
        - global_df: fold-wise 집계된 중요도
    """
    fold_shap_values = []
    feature_names = X_test.columns.tolist()

    for fold_idx, model in enumerate(fold_models):
        shap_vals = _compute_shap_xgb_single(model, X_test, task)
        fold_shap_values.append(shap_vals)

    # Per-fold raw SHAP 저장 (디버깅/추적용)
    all_records = []
    for fold_idx, shap_vals in enumerate(fold_shap_values):
        for i, sample_idx in enumerate(X_test.index):
            for j, feat in enumerate(feature_names):
                all_records.append({
                    'sample_id': sample_idx,
                    'fold': fold_idx,  # fold 정보 추가
                    'feature': feat,
                    'shap_value': float(shap_vals[i, j]),
                })

    raw_df = pd.DataFrame(all_records)

    # Global: fold-wise 집계
    fold_sample_counts = [len(X_test)] * len(fold_models)
    global_df = _compute_foldwise_importance(
        fold_shap_values, fold_sample_counts, feature_names
    )

    return raw_df, global_df


def _compute_stage_shap_test(
    models_info: Dict[str, Dict[str, Any]],
    X_test: pd.DataFrame,
    stage_name: str,
    shap_dir: Path
) -> Dict[str, Any]:
    """
    Stage별 TEST SHAP 계산

    Args:
        models_info: {target_name: {"model": list, "is_oof": bool, "task": str}}
        X_test: 테스트 데이터
        stage_name: "stage1", "stage2", or "stage3"
        shap_dir: shap/ 폴더 경로

    Returns:
        Dict with TEST SHAP summary info
    """
    test_dir = shap_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for target_name, info in models_info.items():
        fold_models = info["model"]
        task = info["task"]
        is_oof = info.get("is_oof", True)

        if not is_oof or not isinstance(fold_models, list):
            logger.info(f"    {stage_name}/{target_name}: Not OOF trainer, skipping")
            continue

        logger.info(f"  Computing TEST SHAP for {stage_name}/{target_name}...")

        try:
            if X_test is not None:
                test_raw, test_global = _compute_shap_test_foldwise(
                    fold_models, X_test, task
                )

                if not test_raw.empty:
                    # Raw 저장 (test/ 서브디렉토리)
                    test_raw_path = test_dir / f"{stage_name}_{target_name}_raw.csv"
                    test_raw.to_csv(test_raw_path, index=False, encoding='utf-8-sig')
                    logger.info(f"    Saved: test/{test_raw_path.name}")

                    # Global 저장 -> shap/ 폴더
                    test_global_path = shap_dir / f"shap_test_{stage_name}_{target_name}_global.csv"
                    test_global.to_csv(test_global_path, index=False, encoding='utf-8-sig')
                    logger.info(f"    Saved: shap/{test_global_path.name}")

                    results[target_name] = {
                        "raw_file": f"shap/test/{test_raw_path.name}",
                        "global_file": f"shap/{test_global_path.name}",
                        "n_samples": len(test_raw['sample_id'].unique()) if 'sample_id' in test_raw.columns else 0,
                    }

        except Exception as e:
            logger.error(f"    {stage_name}/{target_name} SHAP failed: {e}")
            import traceback
            logger.error(traceback.format_exc())

    return results


# ============================================================================
# Stage-level SHAP Computation (Legacy - for backward compatibility)
# ============================================================================

def _compute_stage_shap(
    models_info: Dict[str, Dict[str, Any]],
    X: pd.DataFrame,
    predictions_df: Optional[pd.DataFrame],
    stage_name: str,
    shap_dir: Path,
    max_samples: Optional[int] = None,
    random_state: int = 42
) -> Dict[str, pd.DataFrame]:
    """
    특정 stage의 모든 모델에 대한 SHAP 계산 및 저장

    Args:
        models_info: {target_name: {"model": model, "is_oof": bool, "task": str}}
        X: Feature DataFrame
        predictions_df: Predictions DataFrame (for y_true, y_pred, proba)
        stage_name: "stage1" or "stage2"
        shap_dir: shap/ 폴더 경로
        max_samples: 최대 샘플 수

    Returns:
        Dict of {target_name: raw_shap_df}
    """
    X_sub = _subsample_df(X, max_samples, random_state)
    sample_indices = X_sub.index

    results = {}

    for target_name, info in models_info.items():
        logger.info(f"  Computing SHAP for {stage_name}/{target_name}...")

        try:
            model = info["model"]
            is_oof = info["is_oof"]
            task = info["task"]

            # Compute SHAP
            if is_oof:
                shap_values = _compute_shap_xgb_oof(model, X_sub, task)
            else:
                shap_values = _compute_shap_xgb_single(model, X_sub, task)

            # Get predictions for this target
            y_true = None
            y_pred = None
            proba = None

            if predictions_df is not None:
                # Align with sample indices
                pred_aligned = predictions_df.loc[
                    predictions_df.index.intersection(sample_indices)
                ]

                if target_name in pred_aligned.columns:
                    y_pred = pred_aligned[target_name].values
                elif f"{target_name}_pred" in pred_aligned.columns:
                    y_pred = pred_aligned[f"{target_name}_pred"].values

                if f"{target_name}_proba" in pred_aligned.columns:
                    proba = pred_aligned[f"{target_name}_proba"].values

                if "y_true" in pred_aligned.columns:
                    y_true = pred_aligned["y_true"].values

            # Create raw DataFrame
            raw_df = _create_raw_shap_df(
                shap_values, X_sub, y_true, y_pred, proba,
                target_name=f"{stage_name}_{target_name}"
            )

            # Save raw CSV
            csv_path = shap_dir / f"{stage_name}_{target_name}_raw.csv"
            raw_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            logger.info(f"    Saved: {csv_path.name}")

            results[target_name] = raw_df

        except Exception as e:
            logger.warning(f"    Failed: {e}")

    return results


# ============================================================================
# SHAP for the PFFR prediction function
# ============================================================================

def _compute_pf_end_to_end_shap(
    exp_dir: Path,
    X_test: pd.DataFrame,
    pf_preds: pd.DataFrame,
    target_type: str,
    shap_dir: Path,
    diagnostics_dir: Path,
    max_samples: int = 2000,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    PFFR 예측 함수 출력에 대한 SHAP 계산

    Direct 파이프라인: 직접 TreeExplainer
    Hierarchical 파이프라인: KernelExplainer로 전체 파이프라인 래핑
    """
    models_dir = exp_dir / "models"
    X_sub = _subsample_df(X_test, max_samples, random_state)

    try:
        if target_type in ['direct', 'pf_direct']:
            # Direct pipeline - load the PFFR model and use TreeExplainer
            pf_models = _load_models_for_stage(models_dir, "pf_direct")

            if not pf_models:
                return {"status": "error: no_pf_models_found"}

            # Use first model
            model_name, info = list(pf_models.items())[0]
            model = info["model"]
            is_oof = info["is_oof"]

            logger.info(f"  Using direct PFFR model: {model_name} (OOF={is_oof})")

            if is_oof:
                shap_values = _compute_shap_xgb_oof(model, X_sub, 'classification')
            else:
                shap_values = _compute_shap_xgb_single(model, X_sub, 'classification')

        else:
            # Hierarchical pipeline - need KernelExplainer
            logger.info("  Hierarchical pipeline: using KernelExplainer (slow)")

            # Load all stage models
            stage1_models = _load_models_for_stage(models_dir, "stage1")
            stage2_models = _load_models_for_stage(models_dir, "stage2")

            if not stage1_models or not stage2_models:
                return {"status": "error: missing_stage_models"}

            # Get feature order from first stage2 model's metadata
            stage2_feature_order = None
            for label in ["S", "W", "I"]:
                if label in stage2_models:
                    info = stage2_models[label]
                    m = info["model"]
                    if info["is_oof"] and len(m) > 0:
                        # OOF: get feature_names from first fold model
                        if hasattr(m[0], 'feature_names_in_'):
                            stage2_feature_order = list(m[0].feature_names_in_)
                            break
                    elif hasattr(m, 'feature_names_in_'):
                        stage2_feature_order = list(m.feature_names_in_)
                        break
                    elif hasattr(m, 'feature_names_'):
                        stage2_feature_order = list(m.feature_names_)
                        break
            
            # Create pipeline predict function
            def pf_pipeline_predict(X_np: np.ndarray) -> np.ndarray:
                X_df = pd.DataFrame(X_np, columns=X_sub.columns)

                # Stage 1: Predict continuous values (sorted order)
                stage1_preds = {}
                for name in sorted(stage1_models.keys()):
                    info = stage1_models[name]
                    m = info["model"]
                    if info["is_oof"]:
                        # Average predictions from fold models
                        preds = np.mean([fm.predict(X_df) for fm in m], axis=0)
                    else:
                        preds = m.predict(X_df)
                    stage1_preds[f"stage1_pred_{name}"] = preds

                # Augment features
                stage1_df = pd.DataFrame(stage1_preds, index=X_df.index)
                X_aug = pd.concat([X_df, stage1_df], axis=1)
                
                # Reorder columns to match model's training feature order
                if stage2_feature_order is not None:
                    # Only keep columns that exist in both
                    common_cols = [c for c in stage2_feature_order if c in X_aug.columns]
                    X_aug = X_aug[common_cols]

                # Stage 2: Predict S/W/I probabilities
                probs = {}
                for label in ["S", "W", "I"]:
                    if label in stage2_models:
                        info = stage2_models[label]
                        m = info["model"]
                        if info["is_oof"]:
                            # Average probabilities from fold models
                            fold_probs = [fm.predict_proba(X_aug)[:, 1] for fm in m]
                            probs[label] = np.mean(fold_probs, axis=0)
                        else:
                            probs[label] = m.predict_proba(X_aug)[:, 1]

                # OR gate: PF_prob = 1 - (1-P_S)(1-P_W)(1-P_I)
                p_s = probs.get("S", np.zeros(len(X_np)))
                p_w = probs.get("W", np.zeros(len(X_np)))
                p_i = probs.get("I", np.zeros(len(X_np)))

                pf_prob = 1 - (1 - p_s) * (1 - p_w) * (1 - p_i)
                return pf_prob

            # Use KernelExplainer
            background = _subsample_df(X_sub, min(100, len(X_sub)), random_state)
            shap_values = _compute_shap_kernel(
                pf_pipeline_predict, X_sub, background, nsamples=100,
                random_state=random_state
            )

        # Get PFFR predictions aligned with X_sub
        pf_aligned = pf_preds.loc[pf_preds.index.intersection(X_sub.index)]
        y_true = pf_aligned["y_true"].values if "y_true" in pf_aligned.columns else None
        y_pred = pf_aligned["y_pred"].values if "y_pred" in pf_aligned.columns else None
        proba = pf_aligned["pf_proba"].values if "pf_proba" in pf_aligned.columns else None

        # Create raw DataFrame
        raw_df = _create_raw_shap_df(
            shap_values, X_sub, y_true, y_pred, proba,
            target_name="PF_end_to_end"
        )

        # Save raw CSV (test/ 서브디렉토리)
        test_shap_dir = shap_dir / "test"
        test_shap_dir.mkdir(exist_ok=True)
        raw_path = test_shap_dir / "pf_end_to_end_raw.csv"
        raw_df.to_csv(raw_path, index=False, encoding='utf-8-sig')
        logger.info(f"  Saved: test/{raw_path.name}")

        # Compute global summary
        # 이름 변경 (shap_pf_end_to_end -> shap_test_pf_end_to_end)
        # shap/ (primary) + diagnostics/ (복제)
        global_df = _compute_global_shap_summary(raw_df)
        global_path = shap_dir / "shap_test_pf_end_to_end_global.csv"
        global_df.to_csv(global_path, index=False, encoding='utf-8-sig')
        logger.info(f"  Saved: shap/{global_path.name}")
        # diagnostics에도 복제 (PF 파일)
        global_df.to_csv(diagnostics_dir / "shap_test_pf_end_to_end_global.csv", index=False, encoding='utf-8-sig')

        # Compute summary numbers
        summary_nums = _compute_shap_summary_numbers(global_df)

        return {
            "status": "success",
            "file_global": f"shap/{global_path.name}",
            **summary_nums
        }

    except Exception as e:
        logger.error(f"  SHAP for the PFFR prediction function failed: {e}")
        return {"status": f"error: {str(e)}"}


# ============================================================================
# PFFR Stage 3 SHAP (Stage 3 XGBoost Combiner)
# ============================================================================

def _compute_pf_stage3_shap(
    exp_dir: Path,
    X_test: pd.DataFrame,
    pf_preds: pd.DataFrame,
    shap_dir: Path,
    diagnostics_dir: Path,
    max_samples: int = 2000,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    PFFR Stage 3 SHAP 계산 (Stage 3 XGBoost Combiner 전용)

    Stage 3 모델이 존재하면 해당 모델에 대한 SHAP를 직접 계산.
    TreeExplainer를 사용하여 빠르고 정확한 SHAP 값 계산.

    Args:
        exp_dir: 실험 디렉토리
        X_test: Test features DataFrame (원본 피처)
        pf_preds: PFFR predictions DataFrame (y_true, y_pred, pf_proba)
        shap_dir: shap/ 디렉토리
        diagnostics_dir: diagnostics/ 디렉토리
        max_samples: 최대 샘플 수
        random_state: 랜덤 시드

    Returns:
        Summary dict or error status
    """
    models_dir = exp_dir / "models"
    stage3_dir = models_dir / "stage3" / "PF"

    # Stage 3 모델 존재 확인
    if not stage3_dir.exists():
        return {"status": "skipped: no_stage3_model"}

    metadata_path = stage3_dir / "trainer_metadata.json"
    if not metadata_path.exists():
        return {"status": "error: no_trainer_metadata"}

    try:
        # 1. Metadata 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        n_folds = metadata.get('n_folds', 5)
        task = metadata.get('task', 'classification')

        logger.info(f"  Stage 3 model: {n_folds} folds, task={task}")

        # 2. Fold 모델 로드
        import xgboost as xgb
        fold_models = []
        for i in range(n_folds):
            fold_path = stage3_dir / f"fold_{i}_model.ubj"
            if not fold_path.exists():
                fold_path = stage3_dir / f"fold_{i}_model.json"

            if fold_path.exists():
                if task == 'classification':
                    model = xgb.XGBClassifier()
                else:
                    model = xgb.XGBRegressor()
                model.load_model(str(fold_path))
                fold_models.append(model)

        if not fold_models:
            return {"status": "error: no_fold_models_loaded"}

        logger.info(f"  Loaded {len(fold_models)} fold models")

        # 3. Stage 3 피처 준비
        # Stage 3 모델의 feature_names를 사용하여 입력 준비
        stage3_feature_names = None
        if hasattr(fold_models[0], 'feature_names_in_'):
            stage3_feature_names = list(fold_models[0].feature_names_in_)
        elif hasattr(fold_models[0], 'feature_names_'):
            stage3_feature_names = list(fold_models[0].feature_names_)

        if stage3_feature_names is None:
            return {"status": "error: cannot_get_feature_names"}

        logger.info(f"  Stage 3 features: {len(stage3_feature_names)}")

        # Stage 3 피처 구성 (stage2_proba_S, stage2_proba_W, stage2_proba_I, ...)
        # Stage 1/2 모델에서 예측값 생성
        stage1_models = _load_models_for_stage(models_dir, "stage1")
        stage2_models = _load_models_for_stage(models_dir, "stage2")

        # Stage 1 예측
        stage1_preds = {}
        if stage1_models:
            for name in sorted(stage1_models.keys()):
                info = stage1_models[name]
                m = info["model"]
                if info["is_oof"]:
                    preds = np.mean([fm.predict(X_test) for fm in m], axis=0)
                else:
                    preds = m.predict(X_test)
                stage1_preds[f"stage1_pred_{name}"] = preds

        # Stage 2 augmented features 준비 (Stage 2 모델 입력용)
        X_aug = X_test.copy()
        if stage1_preds:
            stage1_df = pd.DataFrame(stage1_preds, index=X_test.index)
            X_aug = pd.concat([X_test, stage1_df], axis=1)

            # Stage 2 모델의 feature order 적용
            for label in ["S", "W", "I"]:
                if label in stage2_models:
                    info = stage2_models[label]
                    m = info["model"]
                    feature_order = None
                    if info["is_oof"] and len(m) > 0:
                        if hasattr(m[0], 'feature_names_in_'):
                            feature_order = list(m[0].feature_names_in_)
                    elif hasattr(m, 'feature_names_in_'):
                        feature_order = list(m.feature_names_in_)

                    if feature_order:
                        common_cols = [c for c in feature_order if c in X_aug.columns]
                        X_aug = X_aug[common_cols]
                    break

        # Stage 2 확률 예측
        stage2_probas = {}
        for label in ["S", "W", "I"]:
            if label in stage2_models:
                info = stage2_models[label]
                m = info["model"]
                if info["is_oof"]:
                    fold_probs = [fm.predict_proba(X_aug)[:, 1] for fm in m]
                    stage2_probas[f"stage2_proba_{label}"] = np.mean(fold_probs, axis=0)
                else:
                    stage2_probas[f"stage2_proba_{label}"] = m.predict_proba(X_aug)[:, 1]

        # Stage 3 피처 구성
        X_stage3 = pd.DataFrame(index=X_test.index)

        # stage3_feature_names를 기준으로 피처 구성
        for feat in stage3_feature_names:
            if feat in stage2_probas:
                X_stage3[feat] = stage2_probas[feat]
            elif feat in stage1_preds:
                X_stage3[feat] = stage1_preds[feat]
            elif feat in X_test.columns:
                X_stage3[feat] = X_test[feat].values
            else:
                logger.warning(f"    Feature '{feat}' not found, filling with 0")
                X_stage3[feat] = 0.0

        logger.info(f"  Stage 3 input shape: {X_stage3.shape}")

        # 4. Subsample
        X_sub = _subsample_df(X_stage3, max_samples, random_state)
        sample_indices = X_sub.index

        # 5. SHAP 계산 (fold 평균)
        logger.info(f"  Computing SHAP for {len(X_sub)} samples...")
        shap_values = _compute_shap_xgb_oof(fold_models, X_sub, task)

        # 6. PFFR predictions 정렬
        pf_aligned = pf_preds.loc[pf_preds.index.intersection(sample_indices)]
        y_true = pf_aligned["y_true"].values if "y_true" in pf_aligned.columns else None
        y_pred = pf_aligned["y_pred"].values if "y_pred" in pf_aligned.columns else None
        proba = pf_aligned["pf_proba"].values if "pf_proba" in pf_aligned.columns else None

        # 7. Raw DataFrame 생성
        raw_df = _create_raw_shap_df(
            shap_values, X_sub, y_true, y_pred, proba,
            target_name="PF_stage3"
        )

        # 8. TEST Raw CSV 저장 (test/ 서브디렉토리)
        test_shap_dir = shap_dir / "test"
        test_shap_dir.mkdir(exist_ok=True)
        test_raw_path = test_shap_dir / "pf_stage3_raw.csv"
        raw_df.to_csv(test_raw_path, index=False, encoding='utf-8-sig')
        logger.info(f"  Saved: test/{test_raw_path.name}")

        # 9. TEST Global summary 계산
        # shap/ (primary) + diagnostics/ (복제)
        global_df = _compute_global_shap_summary(raw_df)
        test_global_path = shap_dir / "shap_test_pf_stage3_global.csv"
        global_df.to_csv(test_global_path, index=False, encoding='utf-8-sig')
        logger.info(f"  Saved: shap/{test_global_path.name}")
        # diagnostics에도 복제 (PF 파일)
        global_df.to_csv(diagnostics_dir / "shap_test_pf_stage3_global.csv", index=False, encoding='utf-8-sig')

        # 10. Summary numbers 계산
        summary_nums = _compute_shap_summary_numbers(global_df)

        return {
            "status": "success",
            "file_global": f"shap/{test_global_path.name}",
            "stage3_mode": _detect_stage3_mode(stage3_feature_names),
            "n_stage3_features": len(stage3_feature_names),
            **summary_nums
        }

    except Exception as e:
        logger.error(f"  PFFR Stage 3 SHAP failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {"status": f"error: {str(e)}"}


def _detect_stage3_mode(feature_names: List[str]) -> str:
    """Stage 3 모드 감지 (meta_only vs hybrid_all)"""
    has_stage2_proba = any(f.startswith("stage2_proba_") for f in feature_names)
    has_raw_features = any(
        not (f.startswith("stage1_") or f.startswith("stage2_"))
        for f in feature_names
    )

    if has_stage2_proba and has_raw_features:
        return "hybrid_all"
    elif has_stage2_proba:
        return "meta_only"
    else:
        return "unknown"


# ============================================================================
# Selection Split SHAP (3-Split Mode for Data Leakage Prevention)
# ============================================================================

def _train_simple_xgb_for_selection(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    target_type: str,
    random_state: int = 42
) -> Any:
    """
    Selection split용 간단한 XGBoost 모델 학습.

    OOF 없이 단일 모델만 학습하여 빠른 SHAP 계산 지원.

    Args:
        X_train: 학습 데이터
        y_train: 학습 타겟
        target_type: "hierarchical" or "direct" (classification 가정)
        random_state: 랜덤 시드

    Returns:
        Trained XGBClassifier
    """
    import xgboost as xgb

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=random_state,
        use_label_encoder=False,
        eval_metric='logloss',
        verbosity=0
    )

    model.fit(X_train, y_train)

    return model


def _compute_selection_shap(
    exp_dir: Path,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    target_type: str,
    config: Dict[str, Any],
    shap_dir: Path,
    diagnostics_dir: Path,
    exp_cfg: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Selection용 3-split SHAP 계산 (Full HierarchicalPipeline 사용).

    Data leakage 방지를 위해 dev 데이터를 train'과 sel-val로 분할하고,
    Full HierarchicalPipeline (Stage 1 -> 2 -> 3 XGBoost OOF)으로 학습 후
    모델을 저장하고, 저장된 모델을 로드해서 SHAP ranking 계산.

    모델 저장 후 기존 pf_stage3 SHAP 로직 재사용으로 변경.
             exp_cfg의 model_set 설정을 그대로 사용하여 일관성 보장.

    Args:
        exp_dir: 실험 디렉토리
        X_dev: Dev 데이터 (train + val)
        y_dev: 개발셋의 PFFR 타깃
        target_type: "hierarchical" or "direct"
        config: selection_split 설정
            - seeds: List[int] - 시드 리스트
            - val_ratio: float - sel-val 비율 (default: 0.15)
        shap_dir: shap/ 디렉토리
        diagnostics_dir: diagnostics/ 디렉토리
        exp_cfg: Full experiment config (for loading targets and training full pipeline)

    Returns:
        Summary dict with aggregated ranking
    """
    from sklearn.model_selection import train_test_split

    seeds = config.get('seeds', [41, 42, 43, 44, 45])
    val_ratio = config.get('val_ratio', 0.15)
    max_samples = config.get('max_samples', 2000)

    selection_dir = shap_dir / "selection"
    selection_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"  Selection split: {len(seeds)} seeds, val_ratio={val_ratio}")

    # Check if we can use full pipeline (need exp_cfg and hierarchical mode)
    use_full_pipeline = (
        exp_cfg is not None and
        target_type == 'hierarchical'
    )

    if not use_full_pipeline:
        logger.warning("  Full pipeline not available (need exp_cfg and hierarchical mode)")
        return {"status": "error: full_pipeline_required"}

    logger.info("  Using full HierarchicalPipeline with model save/load approach")

    # Load all targets for full pipeline
    try:
        from ..features.config_data_loader import ConfigDataLoader

        loader = ConfigDataLoader(exp_cfg)
        features, continuous_targets, middle_labels, final_label = loader.load_all()

        # Align with X_dev indices
        dev_idx = X_dev.index
        y_continuous_dev = {k: v.loc[dev_idx] for k, v in continuous_targets.items()}
        y_middle_dev = {k: v.loc[dev_idx] for k, v in middle_labels.items()}
        y_final_dev = final_label.loc[dev_idx] if final_label is not None else pd.Series(y_dev, index=dev_idx)

        logger.info(f"  Loaded targets: continuous={list(y_continuous_dev.keys())}, middle={list(y_middle_dev.keys())}")

    except Exception as e:
        logger.error(f"  Failed to load targets: {e}")
        return {"status": f"error: failed_to_load_targets - {e}"}

    all_rankings = []

    for seed in seeds:
        logger.info(f"\n  [Selection Seed {seed}] Processing...")

        try:
            # 1. Split dev -> train_prime + sel_val
            dev_idx_list = X_dev.index.tolist()
            train_prime_idx, sel_val_idx = train_test_split(
                dev_idx_list,
                test_size=val_ratio,
                random_state=seed,
                stratify=y_final_dev.values
            )

            X_sel_val = X_dev.loc[sel_val_idx]

            # 2. Split train_prime -> train'' + internal_val (for early stopping)
            y_final_train_prime = y_final_dev.loc[train_prime_idx]
            train_idx, internal_val_idx = train_test_split(
                train_prime_idx,
                test_size=0.2,
                random_state=seed,
                stratify=y_final_train_prime.values
            )

            X_train = X_dev.loc[train_idx]
            X_internal_val = X_dev.loc[internal_val_idx]

            logger.info(f"    Split: train''={len(X_train)}, internal_val={len(X_internal_val)}, sel-val={len(X_sel_val)}")

            # 3. Create output directory for this seed's models
            seed_model_dir = selection_dir / f"seed_{seed}"
            seed_model_dir.mkdir(parents=True, exist_ok=True)

            # 4. Train HierarchicalPipeline with output_dir (models will be saved automatically)
            from ..models.hierarchical_pipeline import HierarchicalPipeline

            # Split all targets
            y_cont_train = {k: v.loc[train_idx] for k, v in y_continuous_dev.items()}
            y_cont_internal_val = {k: v.loc[internal_val_idx] for k, v in y_continuous_dev.items()}
            y_middle_train = {k: v.loc[train_idx] for k, v in y_middle_dev.items()}
            y_middle_internal_val = {k: v.loc[internal_val_idx] for k, v in y_middle_dev.items()}

            pipeline = HierarchicalPipeline(
                config=exp_cfg,
                output_dir=seed_model_dir,  # Models will be saved here
                mode="summary"
            )

            # Stage 1 training
            logger.info(f"    Training Stage 1...")
            pipeline.train_stage1(
                X_train, y_cont_train,
                X_internal_val, y_cont_internal_val
            )

            # Stage 2 training
            logger.info(f"    Training Stage 2...")
            pipeline.train_stage2(
                X_train, y_middle_train,
                X_internal_val, y_middle_internal_val
            )

            # Stage 3 training (check if config has XGBoost combiner)
            final_cfg = exp_cfg.get('models', {}).get('final', {})
            pf_cfg = final_cfg.get('PF', {})
            stage3_backend = pf_cfg.get('backend', 'or')

            if stage3_backend != 'xgboost':
                logger.warning(f"    Seed {seed}: Stage 3 backend is '{stage3_backend}', not 'xgboost'. Skipping.")
                continue

            logger.info(f"    Training Stage 3 XGBoost combiner...")

            # Collect OOF predictions
            stage2_oof = {}
            for label_name, model in pipeline.stage2_models.items():
                if hasattr(model, 'oof_predictions') and model.oof_predictions is not None:
                    stage2_oof[label_name] = model.oof_predictions

            stage1_oof = {}
            for target_name, model in pipeline.stage1_models.items():
                if hasattr(model, 'oof_predictions') and model.oof_predictions is not None:
                    stage1_oof[target_name] = model.oof_predictions

            # Prepare train' data (train'' + internal_val)
            X_train_prime = pd.concat([X_train, X_internal_val])
            y_final_train_prime_full = pd.concat([
                y_final_dev.loc[train_idx],
                y_final_dev.loc[internal_val_idx]
            ])

            # Train Stage 3 (model will be saved automatically due to output_dir)
            pipeline.train_stage3(
                X_dev=X_train_prime,
                y_final_dev=y_final_train_prime_full,
                stage2_oof=stage2_oof,
                stage1_oof=stage1_oof if len(stage1_oof) > 0 else None
            )

            logger.info(f"    Models saved to: {seed_model_dir}")

            # 5. Load saved models for End-to-End SHAP (KernelExplainer)
            # (Same approach as _compute_pf_end_to_end_shap)
            models_dir = seed_model_dir / "models"

            stage1_models_loaded = _load_models_for_stage(models_dir, "stage1")
            stage2_models_loaded = _load_models_for_stage(models_dir, "stage2")

            if not stage1_models_loaded or not stage2_models_loaded:
                logger.warning(f"    Seed {seed}: Missing stage models. Skipping.")
                continue

            logger.info(f"    Loaded Stage 1: {list(stage1_models_loaded.keys())}, Stage 2: {list(stage2_models_loaded.keys())}")

            # Get Stage 2 feature order for augmentation
            stage2_feature_order = None
            for label in ["S", "W", "I"]:
                if label in stage2_models_loaded:
                    info = stage2_models_loaded[label]
                    m = info["model"]
                    if info["is_oof"] and len(m) > 0:
                        if hasattr(m[0], 'feature_names_in_'):
                            stage2_feature_order = list(m[0].feature_names_in_)
                            break
                    elif hasattr(m, 'feature_names_in_'):
                        stage2_feature_order = list(m.feature_names_in_)
                        break

            # 6. Subsample sel_val for SHAP computation
            X_sub = _subsample_df(X_sel_val, max_samples, seed)
            y_sel_val_sub = y_final_dev.loc[X_sub.index].values

            # 7. Create End-to-End pipeline predict function (OR gate)
            def pf_pipeline_predict(X_np: np.ndarray) -> np.ndarray:
                X_df = pd.DataFrame(X_np, columns=X_sub.columns)

                # Stage 1: Predict continuous values (sorted order)
                stage1_preds_inner = {}
                for name in sorted(stage1_models_loaded.keys()):
                    info = stage1_models_loaded[name]
                    m = info["model"]
                    if info["is_oof"]:
                        preds = np.mean([fm.predict(X_df) for fm in m], axis=0)
                    else:
                        preds = m.predict(X_df)
                    stage1_preds_inner[f"stage1_pred_{name}"] = preds

                # Augment features
                stage1_df = pd.DataFrame(stage1_preds_inner, index=X_df.index)
                X_aug = pd.concat([X_df, stage1_df], axis=1)

                # Reorder columns to match model's training feature order
                if stage2_feature_order is not None:
                    common_cols = [c for c in stage2_feature_order if c in X_aug.columns]
                    X_aug = X_aug[common_cols]

                # Stage 2: Predict S/W/I probabilities
                probs = {}
                for label in ["S", "W", "I"]:
                    if label in stage2_models_loaded:
                        info = stage2_models_loaded[label]
                        m = info["model"]
                        if info["is_oof"]:
                            fold_probs = [fm.predict_proba(X_aug)[:, 1] for fm in m]
                            probs[label] = np.mean(fold_probs, axis=0)
                        else:
                            probs[label] = m.predict_proba(X_aug)[:, 1]

                # OR gate: PF_prob = 1 - (1-P_S)(1-P_W)(1-P_I)
                p_s = probs.get("S", np.zeros(len(X_np)))
                p_w = probs.get("W", np.zeros(len(X_np)))
                p_i = probs.get("I", np.zeros(len(X_np)))

                pf_prob = 1 - (1 - p_s) * (1 - p_w) * (1 - p_i)
                return pf_prob

            # 8. Compute SHAP using KernelExplainer (End-to-End on original features)
            logger.info(f"    Computing End-to-End SHAP using KernelExplainer...")
            background = _subsample_df(X_sub, min(100, len(X_sub)), seed)
            shap_values = _compute_shap_kernel(
                pf_pipeline_predict, X_sub, background, nsamples=100,
                random_state=seed
            )

            logger.info(f"    SHAP computed: {shap_values.shape}")

            # Compute the PFFR probability for the results
            pf_proba = pf_pipeline_predict(X_sub.values)

            # 9. Create results
            raw_df = _create_raw_shap_df(
                shap_values, X_sub,
                y_true=y_sel_val_sub,
                y_pred=(pf_proba >= 0.5).astype(int),
                proba=pf_proba,
                target_name=f"PF_selection_seed{seed}"
            )

            # Save per-seed results
            raw_path = seed_model_dir / "pf_end_to_end_raw.csv"
            raw_df.to_csv(raw_path, index=False, encoding='utf-8-sig')

            global_df = _compute_global_shap_summary(raw_df)
            global_path = seed_model_dir / "shap_pf_end_to_end_global.csv"
            global_df.to_csv(global_path, index=False, encoding='utf-8-sig')

            logger.info(f"    Saved: selection/seed_{seed}/")

            # Collect ranking for aggregation
            global_df['seed'] = seed
            all_rankings.append(global_df[['feature', 'mean_abs_shap', 'share_abs_shap', 'seed']])

        except Exception as e:
            logger.warning(f"    Seed {seed} failed: {e}")
            import traceback
            logger.warning(traceback.format_exc())
            continue

    if not all_rankings:
        return {
            "status": "error: all_seeds_failed",
            "n_seeds": len(seeds),
            "val_ratio": val_ratio
        }

    # Aggregate rankings across seeds
    aggregated = _aggregate_selection_rankings(all_rankings, selection_dir)

    return {
        "status": "success",
        "n_seeds": len(all_rankings),
        "val_ratio": val_ratio,
        "pipeline_mode": "end_to_end_kernel",
        "aggregated_ranking_file": "shap/selection/aggregated_ranking.csv",
        "top_features": aggregated['feature'].head(5).tolist()
    }


def _aggregate_selection_rankings(
    rankings: List[pd.DataFrame],
    selection_dir: Path
) -> pd.DataFrame:
    """
    여러 시드의 SHAP ranking을 집계.

    Args:
        rankings: 각 시드의 ranking DataFrame
            columns: [feature, mean_abs_shap, share_abs_shap, seed]
        selection_dir: selection/ 디렉토리

    Returns:
        Aggregated ranking DataFrame
    """
    # Combine all rankings
    combined = pd.concat(rankings, ignore_index=True)

    # Aggregate by feature
    agg = (
        combined
        .groupby('feature')
        .agg(
            mean_abs_shap_mean=('mean_abs_shap', 'mean'),
            mean_abs_shap_std=('mean_abs_shap', 'std'),
            share_abs_shap_mean=('share_abs_shap', 'mean'),
            share_abs_shap_std=('share_abs_shap', 'std'),
            n_seeds=('seed', 'nunique')
        )
        .reset_index()
    )

    # Compute rank stability (lower std = more stable)
    agg['rank_stability'] = 1 / (1 + agg['mean_abs_shap_std'].fillna(0))

    # Sort by mean importance
    agg = agg.sort_values('mean_abs_shap_mean', ascending=False).reset_index(drop=True)
    agg['rank'] = agg.index + 1
    agg['cum_share'] = agg['share_abs_shap_mean'].cumsum()

    # Save
    agg_path = selection_dir / "aggregated_ranking.csv"
    agg.to_csv(agg_path, index=False, encoding='utf-8-sig')
    logger.info(f"  Saved: selection/aggregated_ranking.csv")

    return agg


# ============================================================================
# Main Entry Point
# ============================================================================

def run_shap_diagnostics(
    exp_dir: Path,
    X_test: pd.DataFrame,
    y_test: Optional[np.ndarray],
    pf_proba: Optional[pd.Series],
    target_type: str,
    config: Dict[str, Any],
    X_dev: Optional[pd.DataFrame] = None,  # Selection split용 (train + val)
    y_dev: Optional[np.ndarray] = None,  # Selection split용
    exp_cfg: Optional[Dict[str, Any]] = None  # Full experiment config
) -> Dict[str, Any]:
    """
    SHAP Diagnostics 메인 함수

    Args:
        exp_dir: Experiment 출력 디렉토리
        X_test: Test features DataFrame
        y_test: Test labels for PFFR
        pf_proba: PFFR probability predictions
        target_type: "hierarchical" or "direct"
        config: SHAP 설정 dict
            - pf_stage3: bool or "auto" - Stage 3가 있으면 자동 사용
            - max_samples: int
            - random_state: int
            - selection_split: dict - 3-split 모드 설정 (optional)
                - enabled: bool
                - seeds: List[int]
                - val_ratio: float
        X_dev: Dev 데이터 (train + val) - selection_split 사용 시 필요
        y_dev: Dev 타겟 - selection_split 사용 시 필요
        exp_cfg: Full experiment config - selection_split에서 full pipeline 학습에 필요

    Returns:
        Summary dict for diagnostics_summary.json
    """
    if not SHAP_AVAILABLE:
        logger.error("SHAP is not installed. Install with: pip install shap")
        return {
            "enabled": False,
            "status": "error: shap_not_installed"
        }

    logger.info("\n[SHAP] Starting SHAP diagnostics...")

    # Config (단순화됨)
    pf_stage3 = config.get("pf_stage3", "auto")  # "auto" | True | False
    max_samples = config.get("max_samples", 2000)
    random_state = config.get("random_state", 42)

    # Check if Stage 3 model exists
    stage3_model_exists = (exp_dir / "models" / "stage3" / "PF" / "trainer_metadata.json").exists()

    # Create directories
    shap_dir = exp_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir = exp_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    # Prepare PFFR predictions DataFrame
    pf_preds = pd.DataFrame({"y_true": y_test}, index=X_test.index)
    if pf_proba is not None:
        pf_preds["pf_proba"] = pf_proba.values if hasattr(pf_proba, 'values') else pf_proba
        pf_preds["y_pred"] = (pf_preds["pf_proba"] >= 0.5).astype(int)

    result = {
        "enabled": True,
        "raw_dir": "shap",
    }

    # ========================================================================
    # Stage-level SHAP (for hierarchical only)
    # ========================================================================
    stage_shap_results = {}

    if target_type == "hierarchical":
        models_dir = exp_dir / "models"

        # Stage 1 SHAP
        stage1_models = _load_models_for_stage(models_dir, "stage1")
        if stage1_models:
            logger.info("\n[SHAP] Computing Stage 1 TEST SHAP...")
            stage_shap_results["stage1"] = _compute_stage_shap_test(
                stage1_models, X_test, "stage1", shap_dir
            )

        # Stage 2 SHAP (needs augmented features: X + stage1 predictions)
        stage2_models = _load_models_for_stage(models_dir, "stage2")
        if stage2_models:
            logger.info("\n[SHAP] Computing Stage 2 TEST SHAP...")

            # Augment X_test with Stage1 predictions for Stage2 SHAP
            X_aug_test = X_test.copy()
            if stage1_models:
                stage1_pred_dict = {}
                for name in sorted(stage1_models.keys()):
                    info = stage1_models[name]
                    m = info["model"]
                    if info["is_oof"]:
                        preds = np.mean([fm.predict(X_test) for fm in m], axis=0)
                    else:
                        preds = m.predict(X_test)
                    stage1_pred_dict[f"stage1_pred_{name}"] = preds

                stage1_df = pd.DataFrame(stage1_pred_dict, index=X_test.index)
                X_aug_test = pd.concat([X_test, stage1_df], axis=1)

                # Get feature order from first stage2 model and reorder
                for label in ["S", "W", "I"]:
                    if label in stage2_models:
                        info = stage2_models[label]
                        m = info["model"]
                        feature_order = None
                        if info["is_oof"] and len(m) > 0:
                            if hasattr(m[0], 'feature_names_in_'):
                                feature_order = list(m[0].feature_names_in_)
                        elif hasattr(m, 'feature_names_in_'):
                            feature_order = list(m.feature_names_in_)
                        elif hasattr(m, 'feature_names_'):
                            feature_order = list(m.feature_names_)

                        if feature_order:
                            common_cols = [c for c in feature_order if c in X_aug_test.columns]
                            X_aug_test = X_aug_test[common_cols]
                        break

                logger.info(f"    Augmented features: {X_test.shape} -> {X_aug_test.shape}")

            stage_shap_results["stage2"] = _compute_stage_shap_test(
                stage2_models, X_aug_test, "stage2", shap_dir
            )

    # Store stage SHAP results
    if stage_shap_results:
        result["stage_shap"] = stage_shap_results

    # ========================================================================
    # SHAP for the PFFR prediction function (항상 실행)
    # ========================================================================
    logger.info("\n[SHAP] Computing SHAP for the PFFR prediction function...")
    result["pf_end_to_end"] = _compute_pf_end_to_end_shap(
        exp_dir, X_test, pf_preds, target_type,
        shap_dir, diagnostics_dir, max_samples, random_state
    )

    # ========================================================================
    # PFFR Stage 3 SHAP (Hierarchical only, Stage 3 XGBoost combiner)
    # ========================================================================
    use_stage3 = (pf_stage3 == "auto" and stage3_model_exists) or (pf_stage3 is True)

    if use_stage3:
        if target_type != "hierarchical":
            result["pf_stage3"] = {"status": "skipped: not_supported_for_direct"}
        else:
            logger.info("\n[SHAP] Computing PFFR Stage 3 SHAP (XGBoost combiner)...")
            result["pf_stage3"] = _compute_pf_stage3_shap(
                exp_dir, X_test, pf_preds, shap_dir, diagnostics_dir,
                max_samples, random_state
            )
    else:
        result["pf_stage3"] = {"status": "disabled" if pf_stage3 is False else "skipped: no_stage3_model"}

    # ========================================================================
    # Selection Split SHAP (3-Split Mode for Data Leakage Prevention)
    # ========================================================================
    selection_config = config.get("selection_split", {})
    selection_enabled = selection_config.get("enabled", False)

    if selection_enabled:
        if X_dev is None or y_dev is None:
            logger.warning("[SHAP] selection_split enabled but X_dev/y_dev not provided")
            result["selection_split"] = {"status": "error: X_dev or y_dev not provided"}
        else:
            logger.info("\n[SHAP] Computing Selection Split SHAP (3-split mode)...")
            result["selection_split"] = _compute_selection_shap(
                exp_dir, X_dev, y_dev, target_type,
                selection_config, shap_dir, diagnostics_dir,
                exp_cfg=exp_cfg  # Full experiment config for full pipeline training
            )
    else:
        result["selection_split"] = {"status": "disabled"}

    logger.info("\n[SHAP] SHAP diagnostics completed.")
    return result

