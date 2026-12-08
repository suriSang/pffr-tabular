"""
XGBoost 모델
분류 및 회귀 모델 래퍼
"""

import xgboost as xgb
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Any
from ..utils.logger import get_logger


class XGBModel:
    """XGBoost 모델 래퍼 클래스"""

    def __init__(
        self,
        task: str = 'classification',
        params: Optional[Dict[str, Any]] = None,
        random_state: int = 42
    ):
        """
        Args:
            task: 작업 타입 ('classification', 'regression')
            params: XGBoost 하이퍼파라미터
            random_state: 랜덤 시드
        """
        self.logger = get_logger("XGBModel")
        self.task = task
        self.random_state = random_state

        # 기본 파라미터 설정
        default_params = self._get_default_params()

        # 사용자 파라미터 병합
        if params:
            default_params.update(params)

        self.params = default_params
        self.model = None
        self.feature_names_ = None

    def _get_default_params(self) -> Dict[str, Any]:
        """
        기본 하이퍼파라미터 반환

        Returns:
            파라미터 딕셔너리
        """
        if self.task == 'classification':
            return {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 1,
                'gamma': 0,
                'reg_alpha': 0,
                'reg_lambda': 1,
                'random_state': self.random_state,
                'n_jobs': -1,
                'verbosity': 0
            }
        elif self.task == 'regression':
            return {
                'objective': 'reg:squarederror',
                'eval_metric': 'rmse',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 1,
                'gamma': 0,
                'reg_alpha': 0,
                'reg_lambda': 1,
                'random_state': self.random_state,
                'n_jobs': -1,
                'verbosity': 0
            }
        else:
            raise ValueError(f"Unknown task: {self.task}")

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        early_stopping_rounds: int = 10,
        verbose: bool = True
    ):
        """
        모델 학습

        Args:
            X_train: 학습 피처
            y_train: 학습 타겟
            X_val: 검증 피처 (early stopping용)
            y_val: 검증 타겟
            early_stopping_rounds: Early stopping 라운드
            verbose: 학습 과정 출력 여부
        """
        self.logger.info(f"Training XGBoost {self.task} model...")
        self.logger.info(f"Train shape: X={X_train.shape}, y={y_train.shape}")

        if X_val is not None:
            self.logger.info(f"Val shape: X={X_val.shape}, y={y_val.shape}")

        # 피처 이름 저장
        self.feature_names_ = X_train.columns.tolist()

        # 모델 생성 (XGBClassifier/XGBRegressor는 objective를 자동 설정하므로 params에서 제거)
        model_params = self.params.copy()

        if self.task == 'classification':
            # XGBClassifier는 자동으로 objective='binary:logistic' 설정
            # 명시적인 objective 파라미터는 충돌 가능하므로 제거
            model_params.pop('objective', None)
            model_params.pop('base_score', None)  # base_score도 auto로 설정되도록
            self.model = xgb.XGBClassifier(**model_params)
        elif self.task == 'regression':
            # Regression은 objective가 필요할 수 있으므로 유지
            self.model = xgb.XGBRegressor(**model_params)

        # 학습
        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]

            # XGBoost 버전 호환성 처리
            fit_success = False

            # 1) Try XGBoost 1.x style (early_stopping_rounds parameter)
            if not fit_success:
                try:
                    self.model.fit(
                        X_train, y_train,
                        eval_set=eval_set,
                        early_stopping_rounds=early_stopping_rounds,
                        verbose=verbose
                    )
                    fit_success = True
                except (TypeError, AttributeError):
                    pass

            # 2) Try XGBoost 2.0+ style (callbacks)
            if not fit_success:
                try:
                    from xgboost.callback import EarlyStopping
                    callbacks = [EarlyStopping(rounds=early_stopping_rounds)] if early_stopping_rounds else None
                    self.model.fit(
                        X_train, y_train,
                        eval_set=eval_set,
                        callbacks=callbacks,
                        verbose=verbose
                    )
                    fit_success = True
                except (ImportError, TypeError, AttributeError):
                    pass

            # 3) Try without early stopping (eval_set only)
            if not fit_success:
                try:
                    self.logger.warning("Early stopping not supported, training with eval_set only")
                    self.model.fit(
                        X_train, y_train,
                        eval_set=eval_set,
                        verbose=verbose
                    )
                    fit_success = True
                except Exception:
                    pass

            # 4) Last resort: train without validation
            if not fit_success:
                self.logger.warning("Training with eval_set failed, training without validation")
                # Create fresh model to avoid inconsistent state
                if self.task == 'classification':
                    # Remove objective and base_score for XGBClassifier (auto-set)
                    fallback_params = model_params.copy()
                    fallback_params.pop('objective', None)
                    fallback_params.pop('base_score', None)
                    self.model = xgb.XGBClassifier(**fallback_params)
                elif self.task == 'regression':
                    self.model = xgb.XGBRegressor(**model_params)
                self.model.fit(X_train, y_train, verbose=verbose)

            # Best iteration 출력
            if hasattr(self.model, 'best_iteration'):
                self.logger.info(f"Best iteration: {self.model.best_iteration}")
                self.logger.info(f"Best score: {self.model.best_score:.4f}")

        else:
            self.model.fit(X_train, y_train, verbose=verbose)

        self.logger.info("Training complete!")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        예측

        Args:
            X: 피처 DataFrame

        Returns:
            예측 값
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        예측 확률 (분류 전용)

        Args:
            X: 피처 DataFrame

        Returns:
            예측 확률
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        if self.task != 'classification':
            raise ValueError("predict_proba is only available for classification")

        return self.model.predict_proba(X)

    def get_feature_importance(
        self,
        importance_type: str = 'gain'
    ) -> pd.DataFrame:
        """
        피처 중요도

        Args:
            importance_type: 중요도 타입 ('gain', 'weight', 'cover')

        Returns:
            피처 중요도 DataFrame
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        importance = self.model.get_booster().get_score(importance_type=importance_type)

        # DataFrame 변환
        importance_df = pd.DataFrame([
            {'feature': k, 'importance': v}
            for k, v in importance.items()
        ]).sort_values('importance', ascending=False)

        return importance_df

    def save(self, save_path: Path):
        """
        모델 저장

        Args:
            save_path: 저장 경로
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # 모델 저장
        self.model.save_model(str(save_path))

        # 메타데이터 저장
        import json

        metadata = {
            'task': self.task,
            'params': self.params,
            'feature_names': self.feature_names_,
            'n_features': len(self.feature_names_) if self.feature_names_ else None
        }

        # Avoid collision: if save_path ends with .json, use _meta.json suffix
        if save_path.suffix == '.json':
            metadata_path = save_path.with_suffix('.meta.json')
        else:
            metadata_path = save_path.with_suffix('.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Model saved to: {save_path}")
        self.logger.info(f"Metadata saved to: {metadata_path}")

    def load(self, load_path: Path):
        """
        모델 로드

        Args:
            load_path: 로드 경로
        """
        load_path = Path(load_path)

        if not load_path.exists():
            raise FileNotFoundError(f"Model file not found: {load_path}")

        # 메타데이터 로드
        import json

        # Try both .meta.json (new format) and .json (legacy) for metadata
        if load_path.suffix == '.json':
            metadata_path = load_path.with_suffix('.meta.json')
        else:
            metadata_path = load_path.with_suffix('.json')
        
        # Fallback to .json if .meta.json doesn't exist
        if not metadata_path.exists() and load_path.suffix != '.json':
            metadata_path = load_path.with_suffix('.json')
        
        if metadata_path.exists():
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)

            self.task = metadata['task']
            self.params = metadata['params']
            self.feature_names_ = metadata['feature_names']

        # 모델 로드
        if self.task == 'classification':
            self.model = xgb.XGBClassifier()
        elif self.task == 'regression':
            self.model = xgb.XGBRegressor()

        self.model.load_model(str(load_path))

        self.logger.info(f"Model loaded from: {load_path}")

    def get_params(self) -> Dict[str, Any]:
        """
        파라미터 반환

        Returns:
            파라미터 딕셔너리
        """
        return self.params.copy()

    def set_params(self, **params):
        """
        파라미터 설정

        Args:
            **params: 설정할 파라미터
        """
        self.params.update(params)

        if self.model is not None:
            self.model.set_params(**params)

