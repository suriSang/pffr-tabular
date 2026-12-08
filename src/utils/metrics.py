"""
ML 평가 지표
분류 및 회귀 모델 평가를 위한 유틸리티
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    balanced_accuracy_score,
    mean_absolute_error, mean_squared_error, r2_score
)


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    pos_label: int = 1
) -> Dict[str, float]:
    """
    분류 모델 평가

    Args:
        y_true: 실제 라벨
        y_pred: 예측 라벨
        y_prob: 예측 확률 (ROC-AUC 계산용)
        pos_label: 양성 클래스 라벨

    Returns:
        평가 지표 딕셔너리
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        'recall': recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        'f1': f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
    }

    if y_prob is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
            metrics['pr_auc'] = average_precision_score(y_true, y_prob)
        except ValueError:
            metrics['roc_auc'] = np.nan
            metrics['pr_auc'] = np.nan

    return metrics


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    회귀 모델 평가

    Args:
        y_true: 실제 값
        y_pred: 예측 값

    Returns:
        평가 지표 딕셔너리
    """
    metrics = {
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'r2': r2_score(y_true, y_pred)
    }

    return metrics


def get_confusion_matrix_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, int]:
    """
    Confusion matrix 통계

    Args:
        y_true: 실제 라벨
        y_pred: 예측 라벨

    Returns:
        TP, TN, FP, FN
    """
    cm = confusion_matrix(y_true, y_pred)

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        return {
            'TP': int(tp),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn),
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0
        }
    else:
        return {'confusion_matrix': cm.tolist()}


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[list] = None
) -> str:
    """
    분류 리포트 출력

    Args:
        y_true: 실제 라벨
        y_pred: 예측 라벨
        target_names: 클래스 이름

    Returns:
        리포트 문자열
    """
    return classification_report(y_true, y_pred, target_names=target_names)


def calculate_cv_scores(
    scores: Dict[str, list]
) -> pd.DataFrame:
    """
    Cross-validation 점수 요약

    Args:
        scores: fold별 점수 딕셔너리

    Returns:
        요약 DataFrame
    """
    summary = []

    for metric, values in scores.items():
        summary.append({
            'metric': metric,
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        })

    return pd.DataFrame(summary)

