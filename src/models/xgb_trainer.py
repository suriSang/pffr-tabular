"""
XGBoost Trainer
OOF, Calibration, Stacking 기능을 포함한 XGBoost 트레이너
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, r2_score
try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # scikit-learn < 1.6
    FrozenEstimator = None

from .xgb import XGBModel
from ..utils.logger import get_logger


class XGBTrainer:
    """XGBoost 트레이너 (OOF, Calibration, Stacking 지원)"""

    def __init__(
        self,
        task: str = 'classification',
        params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        n_folds: int = 5
    ):
        """
        Args:
            task: 작업 타입 ('classification', 'regression')
            params: XGBoost 하이퍼파라미터
            random_state: 랜덤 시드
            n_folds: Cross-validation fold 수
        """
        self.logger = get_logger("XGBTrainer")
        self.task = task
        self.params = params or {}
        self.random_state = random_state
        self.n_folds = n_folds

        # 학습된 모델들
        self.fold_models: List[XGBModel] = []
        self.calibrated_models: List[Any] = []

        # OOF 예측
        self.oof_predictions = None
        self.oof_indices = None

        # 메타데이터
        self.feature_names_ = None
        self.is_fitted = False
        self.use_calibration = False

    def fit_simple(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        early_stopping_rounds: int = 10,
        verbose: bool = True
    ):
        """
        단순 학습 (fold 없이)

        Args:
            X_train: 학습 피처
            y_train: 학습 타깃
            X_val: 검증 피처
            y_val: 검증 타깃
            early_stopping_rounds: Early stopping 라운드
            verbose: 학습 과정 출력 여부
        """
        self.logger.info("=" * 80)
        self.logger.info("XGBTrainer: fit_simple")
        self.logger.info("=" * 80)

        self.feature_names_ = X_train.columns.tolist()

        # 단일 모델 학습
        model = XGBModel(
            task=self.task,
            params=self.params,
            random_state=self.random_state
        )

        model.fit(
            X_train, y_train,
            X_val, y_val,
            early_stopping_rounds=early_stopping_rounds,
            verbose=verbose
        )

        self.fold_models = [model]
        self.is_fitted = True
        self.use_calibration = False

        self.logger.info("Simple training complete!")

    def fit_with_oof(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        calibration_method: Optional[str] = 'sigmoid',
        early_stopping_rounds: int = 10,
        verbose: bool = True
    ):
        """
        OOF (Out-of-Fold) 학습 + Calibration

        Args:
            X: 전체 피처
            y: 전체 타깃
            calibration_method: Calibration 방법 ('sigmoid', 'isotonic', None)
            early_stopping_rounds: Early stopping 라운드
            verbose: 학습 과정 출력 여부
        """
        self.logger.info("=" * 80)
        self.logger.info("XGBTrainer: fit_with_oof")
        self.logger.info(f"Calibration: {calibration_method}")
        self.logger.info("=" * 80)

        self.feature_names_ = X.columns.tolist()
        self.use_calibration = (calibration_method is not None)

        # Store the original DataFrame index for row-order checks.
        self._train_index_values = X.index.values

        # OOF 예측 초기화
        if self.task == 'classification':
            self.oof_predictions = np.zeros(len(y))
        else:
            self.oof_predictions = np.zeros(len(y))

        self.oof_indices = []

        # Cross-validation split
        if self.task == 'classification':
            kf = StratifiedKFold(
                n_splits=self.n_folds,
                shuffle=True,
                random_state=self.random_state
            )
        else:
            kf = KFold(
                n_splits=self.n_folds,
                shuffle=True,
                random_state=self.random_state
            )

        # Fold 별 학습
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, y if self.task == 'classification' else None)):
            self.logger.info(f"\n{'=' * 60}")
            self.logger.info(f"Fold {fold + 1}/{self.n_folds}")
            self.logger.info(f"{'=' * 60}")

            X_train_fold = X.iloc[train_idx]
            y_train_fold = y.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
            y_val_fold = y.iloc[val_idx]

            # 모델 학습
            model = XGBModel(
                task=self.task,
                params=self.params,
                random_state=self.random_state + fold
            )

            model.fit(
                X_train_fold, y_train_fold,
                X_val_fold, y_val_fold,
                early_stopping_rounds=early_stopping_rounds,
                verbose=verbose
            )

            # OOF 예측
            if self.task == 'classification':
                oof_pred = model.predict_proba(X_val_fold)[:, 1]
            else:
                oof_pred = model.predict(X_val_fold)

            self.oof_predictions[val_idx] = oof_pred
            self.oof_indices.append(val_idx)

            # Calibration
            if calibration_method and self.task == 'classification':
                self.logger.info(f"Applying {calibration_method} calibration...")
                if FrozenEstimator is not None:
                    calibrated = CalibratedClassifierCV(
                        FrozenEstimator(model.model),
                        method=calibration_method,
                    )
                else:
                    calibrated = CalibratedClassifierCV(
                        model.model,
                        method=calibration_method,
                        cv='prefit'
                    )
                calibrated.fit(X_val_fold, y_val_fold)
                self.calibrated_models.append(calibrated)
            else:
                self.calibrated_models.append(None)

            self.fold_models.append(model)

        self.is_fitted = True

        # OOF 성능 평가
        self._evaluate_oof(y)

        self.logger.info("\nOOF training complete!")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        예측 (모든 fold 모델의 평균)

        Args:
            X: 피처 DataFrame

        Returns:
            예측 값 (분류: 이진값 0/1, 회귀: 연속값)
        """
        if not self.is_fitted:
            raise ValueError("Model not trained yet")

        predictions = []

        for model in self.fold_models:
            pred = model.predict(X)
            predictions.append(pred)

        # 평균
        avg_pred = np.mean(predictions, axis=0)

        # 분류 모델이면 이진화 (threshold 0.5)
        if self.task == 'classification':
            return (avg_pred >= 0.5).astype(int)
        else:
            return avg_pred

    def predict_proba(self, X: pd.DataFrame, use_calibration: bool = True) -> np.ndarray:
        """
        예측 확률 (분류 전용)

        Args:
            X: 피처 DataFrame
            use_calibration: Calibration된 모델 사용 여부

        Returns:
            예측 확률 (shape: (n_samples, 2) - sklearn 표준 형식)
        """
        if not self.is_fitted:
            raise ValueError("Model not trained yet")

        if self.task != 'classification':
            raise ValueError("predict_proba is only available for classification")

        predictions = []

        for i, model in enumerate(self.fold_models):
            if use_calibration and self.use_calibration and self.calibrated_models[i] is not None:
                # Calibrated 예측 (2D array)
                pred = self.calibrated_models[i].predict_proba(X)
            else:
                # 일반 예측 (2D array)
                pred = model.predict_proba(X)

            predictions.append(pred)

        # 평균 (fold models의 평균)
        avg_proba = np.mean(predictions, axis=0)  # shape: (n_samples, 2)
        return avg_proba

    def get_test_stacker_features(
        self,
        X: pd.DataFrame,
        use_calibration: bool = True
    ) -> pd.DataFrame:
        """
        테스트 데이터의 스태커 피처 생성 (각 fold 모델의 예측)

        Args:
            X: 피처 DataFrame
            use_calibration: Calibration된 모델 사용 여부

        Returns:
            스태커 피처 DataFrame (shape: [n_samples, n_folds])
        """
        if not self.is_fitted:
            raise ValueError("Model not trained yet")

        stacker_features = []

        for i, model in enumerate(self.fold_models):
            if self.task == 'classification':
                if use_calibration and self.use_calibration and self.calibrated_models[i] is not None:
                    pred = self.calibrated_models[i].predict_proba(X)[:, 1]
                else:
                    pred = model.predict_proba(X)[:, 1]
            else:
                pred = model.predict(X)

            stacker_features.append(pred)

        # DataFrame으로 변환
        stacker_df = pd.DataFrame(
            np.column_stack(stacker_features),
            columns=[f'fold_{i}_pred' for i in range(len(self.fold_models))],
            index=X.index
        )

        return stacker_df

    def get_feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """
        피처 중요도 (모든 fold의 평균)

        Args:
            importance_type: 중요도 타입 ('gain', 'weight', 'cover')

        Returns:
            피처 중요도 DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Model not trained yet")

        importance_dfs = []

        for model in self.fold_models:
            imp_df = model.get_feature_importance(importance_type)
            importance_dfs.append(imp_df)

        # 평균
        all_importances = pd.concat(importance_dfs, axis=0)
        avg_importance = all_importances.groupby('feature')['importance'].mean().reset_index()
        avg_importance = avg_importance.sort_values('importance', ascending=False)

        return avg_importance

    def save(self, save_dir: Path):
        """
        모델 저장

        Args:
            save_dir: 저장 디렉토리
        """
        if not self.is_fitted:
            raise ValueError("Model not trained yet")

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Fold 모델 저장 (.ubj = XGBoost native UBJSON format)
        for i, model in enumerate(self.fold_models):
            model_path = save_dir / f"fold_{i}_model.ubj"
            model.save(model_path)

        # Calibrated 모델 저장
        if self.use_calibration:
            import pickle
            for i, cal_model in enumerate(self.calibrated_models):
                if cal_model is not None:
                    cal_path = save_dir / f"fold_{i}_calibrated.pkl"
                    with open(cal_path, 'wb') as f:
                        pickle.dump(cal_model, f)

        # OOF 예측 저장
        if self.oof_predictions is not None:
            oof_df = pd.DataFrame({
                'oof_prediction': self.oof_predictions
            })
            oof_df.to_parquet(save_dir / 'oof_predictions.parquet')

        # 메타데이터 저장
        import json
        metadata = {
            'task': self.task,
            'params': self.params,
            'n_folds': self.n_folds,
            'feature_names': self.feature_names_,
            'use_calibration': self.use_calibration
        }

        # OOF fold indices 저장 (SHAP OOF 분석용)
            # Store both positional and original indices for row-order checks.
        if self.oof_indices is not None:
            metadata['fold_indices'] = {
                str(i): {
                    'positional': idx.tolist() if hasattr(idx, 'tolist') else list(idx),
                    'original_index': self._train_index_values[idx].tolist()
                        if hasattr(self, '_train_index_values') else None
                }
                for i, idx in enumerate(self.oof_indices)
            }
            # 전체 train index도 저장 (디버깅/검증용)
            if hasattr(self, '_train_index_values'):
                metadata['train_index_values'] = self._train_index_values.tolist()

        with open(save_dir / 'trainer_metadata.json', 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Trainer saved to: {save_dir}")

    def _evaluate_oof(self, y_true: pd.Series):
        """OOF 예측 평가"""
        if self.task == 'classification':
            # Binary classification
            oof_pred_binary = (self.oof_predictions >= 0.5).astype(int)
            acc = accuracy_score(y_true, oof_pred_binary)
            auc = roc_auc_score(y_true, self.oof_predictions)

            self.logger.info(f"\nOOF Performance:")
            self.logger.info(f"  Accuracy: {acc:.4f}")
            self.logger.info(f"  AUC-ROC: {auc:.4f}")
        else:
            # Regression
            mse = mean_squared_error(y_true, self.oof_predictions)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_true, self.oof_predictions)

            self.logger.info(f"\nOOF Performance:")
            self.logger.info(f"  RMSE: {rmse:.4f}")
            self.logger.info(f"  R2: {r2:.4f}")

