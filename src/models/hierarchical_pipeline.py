"""
계층적 파이프라인
Stage 1: Continuous 회귀 -> Stage 2: Middle 분류 -> Stage 3: Final PF (논리식)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from ..utils.metrics import evaluate_classification, evaluate_regression
from .base_pipeline import BasePipeline
from .factory import ModelFactory
from .xgb_trainer import XGBTrainer
from ..features.order_utils import apply_canonical_order, apply_stage1_order


class HierarchicalPipeline(BasePipeline):
    """계층적 학습 파이프라인 (3-stage)"""

    def __init__(self, config: Dict, output_dir: Optional[Path] = None, mode: str = "experiment"):
        """
        Args:
            config: 실험 config 딕셔너리
            output_dir: 결과 저장 디렉토리
            mode: 실행 모드 (experiment/diagnose/summary)
        """
        super().__init__(config, output_dir, mode)

        # 모델 저장소
        self.stage1_models = {}  # {target_name: model}
        self.stage2_models = {}  # {label_name: model}

        # 예측값 저장 (stage2에서 사용)
        self.stage1_predictions_train = {}
        self.stage1_predictions_val = {}

        # Stage 3 Combiner Model
        self.stage3_model = None       # XGBTrainer or None
        self.stage3_backend = None     # 'or' | 'xgboost'
        self.stage3_mode = None        # 'meta_only' | 'hybrid_all'
        self.stage3_include_stage1 = False  # Stage1 predictions 포함 여부

    def train_stage1(
        self,
        X_train: pd.DataFrame,
        y_continuous_dict: Dict[str, pd.Series],
        X_val: pd.DataFrame,
        y_val_dict: Dict[str, pd.Series]
    ) -> Dict[str, Dict[str, float]]:
        """
        Stage 1: Continuous 회귀 학습

        Args:
            X_train: 학습 피처
            y_continuous_dict: 학습 연속 타깃들
            X_val: 검증 피처
            y_val_dict: 검증 연속 타깃들

        Returns:
            {target_name: metrics} 딕셔너리
        """
        self.logger.section("Stage 1: Continuous Regression Training")

        # 새 스키마: config['models']['continuous'] 딕셔너리
        continuous_models_cfg = self.config.get('models', {}).get('continuous', {})

        if len(continuous_models_cfg) == 0:
            self.logger.warning("No stage1 models defined in config")
            return {}

        results = {}

        for target_name, model_spec in continuous_models_cfg.items():
            self.logger.info(f"\n{'='*80}")
            self.logger.info(f"Training: {target_name} (backend={model_spec.get('backend')}, trainer={model_spec.get('trainer')})")
            self.logger.info(f"{'='*80}")

            # 타깃 확인
            if target_name not in y_continuous_dict:
                self.logger.warning(f"Target '{target_name}' not found in continuous targets. Skipping.")
                continue

            y_train = y_continuous_dict[target_name]
            y_val = y_val_dict[target_name]

            # ModelFactory로 모델/트레이너 생성
            model = ModelFactory.create(model_spec)

            # Trainer 타입별 학습
            if isinstance(model, XGBTrainer):
                # OOF Trainer: fit_with_oof 사용
                trainer_params = getattr(model, '_trainer_params', {})

                # 전체 데이터 준비 (train + val)
                X_full = pd.concat([X_train, X_val], axis=0)
                y_full = pd.concat([y_train, y_val], axis=0)

                model.fit_with_oof(
                    X_full,
                    y_full,
                    calibration_method=trainer_params.get('calibrate'),
                    early_stopping_rounds=trainer_params.get('early_stopping_rounds', 10),
                    verbose=False
                )

                # 진짜 OOF predictions 사용 (Data Leakage 방지)
                # X_full = concat([X_train, X_val]) 순서이므로 분리
                n_train = len(X_train)
                y_train_pred = pd.Series(model.oof_predictions[:n_train], index=X_train.index)
                y_val_pred = pd.Series(model.oof_predictions[n_train:], index=X_val.index)
            else:
                # 단순 모델: fit 사용
                model.fit(X_train, y_train, X_val=X_val, y_val=y_val, verbose=False)

                y_train_pred = pd.Series(model.predict(X_train), index=X_train.index)
                y_val_pred = pd.Series(model.predict(X_val), index=X_val.index)

            # 평가
            train_metrics = evaluate_regression(y_train, y_train_pred)
            val_metrics = evaluate_regression(y_val, y_val_pred)

            self.logger.info(f"\nTrain metrics:")
            for metric, value in train_metrics.items():
                self.logger.info(f"  {metric}: {value:.4f}")

            self.logger.info(f"\nVal metrics:")
            for metric, value in val_metrics.items():
                self.logger.info(f"  {metric}: {value:.4f}")

            # 저장
            self.stage1_models[target_name] = model
            results[target_name] = {
                'train': train_metrics,
                'val': val_metrics
            }

            # 예측값 저장 (Stage 2에서 사용)
            self.stage1_predictions_train[target_name] = y_train_pred
            self.stage1_predictions_val[target_name] = y_val_pred

            # 모델 저장 (models/stage1/ 구조)
            if self.output_dir:
                model_dir = self.output_dir / "models" / "stage1"
                model_dir.mkdir(parents=True, exist_ok=True)
                # OOF Trainer는 디렉토리로 저장, Simple은 .pkl 파일로 저장
                if isinstance(model, XGBTrainer):
                    model_path = model_dir / target_name  # 디렉토리
                else:
                    model_path = model_dir / f"{target_name}.pkl"  # 파일
                model.save(model_path)

        self.logger.info(f"\nStage 1 complete: Trained {len(self.stage1_models)} models")

        return results

    def train_stage2(
        self,
        X_train: pd.DataFrame,
        y_middle_dict: Dict[str, pd.Series],
        X_val: pd.DataFrame,
        y_val_dict: Dict[str, pd.Series]
    ) -> Dict[str, Dict[str, float]]:
        """
        Stage 2: Middle 이진 분류 학습 (Stage 1 예측값 추가)

        Args:
            X_train: 학습 피처
            y_middle_dict: 학습 middle 라벨들
            X_val: 검증 피처
            y_val_dict: 검증 middle 라벨들

        Returns:
            {label_name: metrics} 딕셔너리
        """
        self.logger.section("Stage 2: Middle Classification Training")

        # 새 스키마: config['models']['middle'] 딕셔너리
        middle_models_cfg = self.config.get('models', {}).get('middle', {})

        if len(middle_models_cfg) == 0:
            self.logger.warning("No stage2 models defined in config")
            return {}

        results = {}

        for label_name, model_spec in middle_models_cfg.items():
            self.logger.info(f"\n{'='*80}")
            self.logger.info(f"Training: {label_name} (backend={model_spec.get('backend')}, trainer={model_spec.get('trainer')})")
            self.logger.info(f"{'='*80}")

            # 타깃 확인
            if label_name not in y_middle_dict:
                self.logger.warning(f"Label '{label_name}' not found in middle labels. Skipping.")
                continue

            y_train = y_middle_dict[label_name]
            y_val = y_val_dict[label_name]

            # 피처 증강 (Stage 1 예측값 추가 - 항상 활성화)
            if len(self.stage1_predictions_train) > 0:
                X_train_aug = self._augment_features(X_train, self.stage1_predictions_train)
                X_val_aug = self._augment_features(X_val, self.stage1_predictions_val)
                self.logger.info(f"  Augmented features: {X_train.shape} -> {X_train_aug.shape}")
            else:
                X_train_aug = X_train
                X_val_aug = X_val

            # ModelFactory로 모델/트레이너 생성
            model = ModelFactory.create(model_spec)

            # Trainer 타입별 학습
            if isinstance(model, XGBTrainer):
                # OOF Trainer
                trainer_params = getattr(model, '_trainer_params', {})

                # 전체 데이터 준비
                X_full = pd.concat([X_train_aug, X_val_aug], axis=0)
                y_full = pd.concat([y_train, y_val], axis=0)
                n_train = len(X_train_aug)

                model.fit_with_oof(
                    X_full,
                    y_full,
                    calibration_method=trainer_params.get('calibrate'),
                    early_stopping_rounds=trainer_params.get('early_stopping_rounds', 10),
                    verbose=False
                )

                # 평가(중요): OOF 예측으로만 평가하여 누수 방지
                # - model.predict(...) / model.predict_proba(...)는 fold 평균 예측이라
                #   각 샘플이 학습에 포함된 fold 모델 예측이 섞여들어 과대평가될 수 있음.
                oof_proba = getattr(model, "oof_predictions", None)
                if oof_proba is None or len(oof_proba) != len(X_full):
                    raise ValueError(
                        f"Stage2 OOF predictions missing or length mismatch for '{label_name}'. "
                        f"expected={len(X_full)}, got={0 if oof_proba is None else len(oof_proba)}"
                    )

                y_train_prob = oof_proba[:n_train]
                y_val_prob = oof_proba[n_train:]
                y_train_pred = (y_train_prob >= 0.5).astype(int)
                y_val_pred = (y_val_prob >= 0.5).astype(int)
            else:
                # 단순 모델
                model.fit(X_train_aug, y_train, X_val=X_val_aug, y_val=y_val, verbose=False)

                y_train_pred = model.predict(X_train_aug)
                y_val_pred = model.predict(X_val_aug)
                y_train_prob = model.predict_proba(X_train_aug)[:, 1]
                y_val_prob = model.predict_proba(X_val_aug)[:, 1]

            # 평가
            train_metrics = evaluate_classification(y_train, y_train_pred, y_train_prob)
            val_metrics = evaluate_classification(y_val, y_val_pred, y_val_prob)

            self.logger.info(f"\nTrain metrics:")
            for metric, value in train_metrics.items():
                self.logger.info(f"  {metric}: {value:.4f}")

            self.logger.info(f"\nVal metrics:")
            for metric, value in val_metrics.items():
                self.logger.info(f"  {metric}: {value:.4f}")

            # 저장
            self.stage2_models[label_name] = model
            results[label_name] = {
                'train': train_metrics,
                'val': val_metrics
            }

            # 모델 저장 (models/stage2/ 구조)
            if self.output_dir:
                model_dir = self.output_dir / "models" / "stage2"
                model_dir.mkdir(parents=True, exist_ok=True)
                # OOF Trainer는 디렉토리로 저장, Simple은 .pkl 파일로 저장
                if isinstance(model, XGBTrainer):
                    model_path = model_dir / label_name  # 디렉토리
                else:
                    model_path = model_dir / f"{label_name}.pkl"  # 파일
                model.save(model_path)

        self.logger.info(f"\nStage 2 complete: Trained {len(self.stage2_models)} models")

        return results

    def train_stage3(
        self,
        X_dev: pd.DataFrame,
        y_final_dev: pd.Series,
        stage2_oof: Dict[str, np.ndarray],
        stage1_oof: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, Any]:
        """
        Stage 3: Final PF Combiner Model 학습 (XGBoost on Stage 2 OOF)

        OR 로직 대신 XGBoost combiner를 사용하여 Stage 2 확률들을 결합.
        OOF-based training으로 data leakage 방지.

        Args:
            X_dev: train+val 전체 피처 (원본 X_base, NOT augmented!)
            y_final_dev: train+val 전체 Final PF 타깃
            stage2_oof: {label_name: oof_probabilities} - Stage 2 OOF 확률들
            stage1_oof: {target_name: oof_predictions} - Stage 1 OOF 예측값 (optional)

        Returns:
            Stage 3 학습 결과 딕셔너리
        """
        self.logger.section("Stage 3: Final PF Combiner Training")

        # final 섹션에서 설정 로드
        final_cfg = self.config.get('models', {}).get('final', {})
        pf_cfg = final_cfg.get('PF', {})

        # backend 확인 (default: 'or')
        backend = pf_cfg.get('backend', 'or')
        self.stage3_backend = backend

        if backend == 'or':
            self.logger.info("Stage 3 backend: OR (logical rule) - skipping combiner training")
            return {'backend': 'or', 'status': 'skipped'}

        if backend != 'xgboost':
            self.logger.warning(f"Unknown Stage 3 backend: {backend}, falling back to OR")
            self.stage3_backend = 'or'
            return {'backend': 'or', 'status': 'fallback'}

        # XGBoost combiner 학습
        self.logger.info(f"Stage 3 backend: xgboost")

        mode = pf_cfg.get('mode', 'meta_only')
        include_stage1 = pf_cfg.get('include_stage1_preds', False)

        self.stage3_mode = mode
        self.stage3_include_stage1 = include_stage1

        self.logger.info(f"  Mode: {mode}")
        self.logger.info(f"  Include Stage1 preds: {include_stage1}")

        # Stage 3 피처 준비
        X_stage3 = self._prepare_stage3_features(
            X_dev, stage2_oof, stage1_oof if include_stage1 else None, mode
        )

        self.logger.info(f"  Stage 3 features shape: {X_stage3.shape}")

        # ModelFactory로 모델 생성
        model = ModelFactory.create(pf_cfg)

        if not isinstance(model, XGBTrainer):
            self.logger.warning("Stage 3 model is not an OOF trainer - cannot train combiner")
            self.stage3_backend = 'or'
            return {'backend': 'or', 'status': 'no_oof_trainer'}

        # OOF 학습
        trainer_params = getattr(model, '_trainer_params', {})

        model.fit_with_oof(
            X_stage3,
            y_final_dev,
            calibration_method=trainer_params.get('calibrate'),
            early_stopping_rounds=trainer_params.get('early_stopping_rounds', 50),
            verbose=False
        )

        self.stage3_model = model

        # OOF 예측으로 평가
        oof_preds = model.oof_predictions
        if oof_preds is not None:
            # OOF predictions가 probability인지 확인
            if np.min(oof_preds) >= 0 and np.max(oof_preds) <= 1:
                oof_pred_binary = (oof_preds >= 0.5).astype(int)
                metrics = evaluate_classification(
                    y_final_dev.values, oof_pred_binary, oof_preds
                )

                self.logger.info(f"\nStage 3 OOF metrics:")
                for metric, value in metrics.items():
                    self.logger.info(f"  {metric}: {value:.4f}")
            else:
                self.logger.warning(f"OOF predictions not in [0,1]: min={np.min(oof_preds):.4f}, max={np.max(oof_preds):.4f}")
                metrics = {}

            self.logger.info(f"\nStage 3 OOF predictions: {len(oof_preds)} samples")
        else:
            self.logger.warning("OOF predictions not available")
            metrics = {}

        # 모델 저장
        if self.output_dir:
            model_dir = self.output_dir / "models" / "stage3"
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / "PF"  # OOF trainer는 디렉토리로 저장
            model.save(model_path)
            self.logger.info(f"  Model saved: {model_path}")

        self.logger.info(f"\nStage 3 complete: XGBoost combiner trained")

        return {
            'backend': 'xgboost',
            'mode': mode,
            'include_stage1_preds': include_stage1,
            'metrics': metrics,
            'oof_shape': len(oof_preds) if oof_preds is not None else 0,
            'status': 'success'
        }

    def _prepare_stage3_features(
        self,
        X_base: pd.DataFrame,
        stage2_oof: Dict[str, Union[np.ndarray, pd.Series]],
        stage1_oof: Optional[Dict[str, Union[np.ndarray, pd.Series]]],
        mode: str
    ) -> pd.DataFrame:
        """
        Stage 3 학습용 피처 준비

        Args:
            X_base: 원본 피처 (train+val)
            stage2_oof: {label_name: oof_probabilities}
            stage1_oof: {target_name: oof_predictions} or None
            mode: 'meta_only' | 'hybrid_all'

        Returns:
            Stage 3 피처 DataFrame (X_base.index 사용)
        """
        # Stage 2 OOF를 DataFrame으로 변환
        stage2_df = pd.DataFrame(index=X_base.index)
        for label_name, oof_proba in stage2_oof.items():
            col_name = f'stage2_proba_{label_name}'
            if isinstance(oof_proba, pd.Series):
                stage2_df[col_name] = oof_proba.reindex(X_base.index)
            else:
                if len(oof_proba) != len(X_base):
                    raise ValueError(
                        f"Stage2 OOF length mismatch for '{label_name}': "
                        f"expected={len(X_base)}, got={len(oof_proba)}"
                    )
                stage2_df[col_name] = oof_proba

        if mode == 'meta_only':
            # meta_only: Stage 2 probas + optional Stage 1 preds
            result_df = stage2_df.copy()

            if stage1_oof is not None:
                for target_name, oof_pred in stage1_oof.items():
                    col_name = f'stage1_pred_{target_name}'
                    if isinstance(oof_pred, pd.Series):
                        result_df[col_name] = oof_pred.reindex(X_base.index)
                    else:
                        if len(oof_pred) != len(X_base):
                            raise ValueError(
                                f"Stage1 OOF length mismatch for '{target_name}': "
                                f"expected={len(X_base)}, got={len(oof_pred)}"
                            )
                        result_df[col_name] = oof_pred

        elif mode == 'hybrid_all':
            # hybrid_all: X_base + Stage 1 preds + Stage 2 probas
            result_df = X_base.copy()

            if stage1_oof is not None:
                for target_name, oof_pred in stage1_oof.items():
                    col_name = f'stage1_pred_{target_name}'
                    if isinstance(oof_pred, pd.Series):
                        result_df[col_name] = oof_pred.reindex(X_base.index)
                    else:
                        if len(oof_pred) != len(X_base):
                            raise ValueError(
                                f"Stage1 OOF length mismatch for '{target_name}': "
                                f"expected={len(X_base)}, got={len(oof_pred)}"
                            )
                        result_df[col_name] = oof_pred

            # Stage 2 확률 추가
            for col in stage2_df.columns:
                result_df[col] = stage2_df[col].values

        else:
            self.logger.warning(f"Unknown mode '{mode}', using meta_only")
            result_df = stage2_df.copy()

        return result_df

    def _augment_features(
        self,
        X: pd.DataFrame,
        stage1_preds: Dict[str, Union[np.ndarray, pd.Series]]
    ) -> pd.DataFrame:
        """
        피처에 Stage 1 예측값 추가

        Args:
            X: 원본 피처
            stage1_preds: {target_name: predictions} 딕셔너리

        Returns:
            증강된 피처 DataFrame
        """
        # 원본 피처에 캐노니컬 순서 적용
        X_base = apply_canonical_order(X, id_column=None, warn_unknown=False)

        # Stage 1 예측값을 DataFrame으로 변환 (캐노니컬 순서 적용)
        stage1_df = apply_stage1_order(stage1_preds, prefix="stage1_pred_")
        # 인덱스 기반으로 안전하게 정렬/정합 (행 섞임 방지)
        if not stage1_df.index.equals(X_base.index):
            stage1_df = stage1_df.reindex(X_base.index)
        if stage1_df.isna().any().any():
            missing = stage1_df.isna().any(axis=1)
            raise ValueError(
                f"Stage1 predictions missing for {int(missing.sum())} rows while augmenting features. "
                f"Check index alignment between X and stage1 predictions."
            )

        # 원본 피처와 결합
        X_aug = pd.concat([X_base, stage1_df], axis=1)

        return X_aug

    def predict_stage1(self, X: pd.DataFrame) -> Dict[str, pd.Series]:
        """
        Stage 1 예측

        Args:
            X: 피처 DataFrame

        Returns:
            {target_name: predictions} 딕셔너리
        """
        predictions = {}

        for target_name, model in self.stage1_models.items():
            predictions[target_name] = pd.Series(model.predict(X), index=X.index)

        return predictions

    def predict_stage2(
        self,
        X: pd.DataFrame,
        use_stage1_predictions: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Stage 2 예측

        Args:
            X: 피처 DataFrame
            use_stage1_predictions: Stage 1 예측값 사용 여부

        Returns:
            {label_name: predictions} 딕셔너리
        """
        predictions = {}

        # Stage 1 예측값 계산
        if use_stage1_predictions and len(self.stage1_models) > 0:
            stage1_preds = self.predict_stage1(X)
            X_aug = self._augment_features(X, stage1_preds)
        else:
            X_aug = X

        # Stage 2 예측
        for label_name, model in self.stage2_models.items():
            predictions[label_name] = model.predict(X_aug)

        return predictions

    def predict_stage2_proba(
        self,
        X: pd.DataFrame,
        use_stage1_predictions: bool = True,
        use_calibration: bool = True
    ) -> Dict[str, Optional[np.ndarray]]:
        """
        Stage 2 확률 예측 (diagnostics용)

        Args:
            X: 피처 DataFrame
            use_stage1_predictions: Stage 1 예측값 사용 여부

        Returns:
            {label_name: probabilities} 딕셔너리
            확률이 없으면 None (positive class 확률만, shape: (N,))
        """
        probabilities = {}

        # Stage 1 예측값 계산
        if use_stage1_predictions and len(self.stage1_models) > 0:
            stage1_preds = self.predict_stage1(X)
            X_aug = self._augment_features(X, stage1_preds)
        else:
            X_aug = X

        # Stage 2 확률 예측
        for label_name, model in self.stage2_models.items():
            try:
                if isinstance(model, XGBTrainer):
                    proba = model.predict_proba(X_aug, use_calibration=use_calibration)
                else:
                    proba = model.predict_proba(X_aug)

                # XGBTrainer는 2D(2-class)는 1D(positive prob) 반환 가능
                if hasattr(proba, "ndim") and proba.ndim == 2:
                    probabilities[label_name] = proba[:, 1]
                else:
                    probabilities[label_name] = np.asarray(proba)
            except (AttributeError, ValueError) as e:
                # predict_proba 미지원 시 None
                probabilities[label_name] = None

        return probabilities

    def compute_pf_oof_proba(
        self,
        stage2_oof: Dict[str, np.ndarray]
    ) -> Optional[np.ndarray]:
        """
        Stage 2 OOF predictions로부터 PF OOF probability 계산

        OOF-based threshold selection을 위해 사용됨.
        Stage 2 모델의 OOF predictions (train+val 데이터에 대한 holdout 예측)을
        논리식 rule (OR/AND)에 따라 결합하여 Final PF 확률 계산.

        Args:
            stage2_oof: {label_name: oof_predictions array}
                        각 Stage 2 모델의 OOF predictions (XGBTrainer.oof_predictions)

        Returns:
            PF OOF probability array, or None if not available
            Shape: (n_samples,), values in [0, 1]
        """
        # 설정에서 논리식 rule 및 입력 확인
        final_label_cfg = self.config.get('data', {}).get('targets', {}).get('final_label', {})
        fallback_config = final_label_cfg.get('fallback', {})

        rule = fallback_config.get('rule', 'OR')
        inputs = fallback_config.get('inputs', ['S', 'W', 'I'])

        # 입력 확률들 수집
        proba_arrays = []
        for key in inputs:
            if key not in stage2_oof or stage2_oof[key] is None:
                self.logger.warning(f"OOF predictions for '{key}' not available")
                return None
            proba_arrays.append(stage2_oof[key])

        # 배열 길이 확인
        if len(proba_arrays) == 0:
            return None

        n_samples = len(proba_arrays[0])
        for i, arr in enumerate(proba_arrays):
            if len(arr) != n_samples:
                self.logger.warning(f"OOF array length mismatch: {inputs[i]} has {len(arr)}, expected {n_samples}")
                return None

        # 논리식에 따라 확률 계산
        if rule == 'OR':
            # P(A OR B OR C) = 1 - (1-A)(1-B)(1-C)
            pf_proba = np.ones(n_samples)
            for proba in proba_arrays:
                pf_proba *= (1 - proba)
            pf_proba = 1 - pf_proba

        elif rule == 'AND':
            # P(A AND B AND C) = A * B * C (independence assumption)
            pf_proba = np.ones(n_samples)
            for proba in proba_arrays:
                pf_proba *= proba

        elif rule == 'at_least':
            # 'at_least' rule은 확률 계산이 복잡함 - 지원하지 않음
            self.logger.warning(f"OOF probability calculation not supported for rule '{rule}'")
            return None

        else:
            self.logger.warning(f"Unknown rule '{rule}' for OOF probability calculation")
            return None

        return pf_proba

    def predict_final(
        self,
        X: pd.DataFrame,
        use_stage1_predictions: bool = True
    ) -> np.ndarray:
        """
        Stage 3: Final PF 예측 (논리식 또는 XGBoost combiner)

        Args:
            X: 피처 DataFrame
            use_stage1_predictions: Stage 1 예측값 사용 여부

        Returns:
            Final PF 예측 배열
        """
        # Stage 2 예측
        middle_preds = self.predict_stage2(X, use_stage1_predictions)

        # 논리식 계산 (OR rule - 항상 계산)
        fallback_config = self.config['data']['targets']['final_label']['fallback']
        rule = fallback_config['rule']
        inputs = fallback_config['inputs']

        # 입력 라벨들 가져오기
        label_arrays = []
        for key in inputs:
            if key not in middle_preds:
                raise ValueError(f"Middle label '{key}' not found in predictions")
            label_arrays.append(middle_preds[key])

        # 논리 연산
        if rule == 'OR':
            final_pred_logic = np.any(label_arrays, axis=0).astype(int)
        elif rule == 'AND':
            final_pred_logic = np.all(label_arrays, axis=0).astype(int)
        elif rule == 'at_least':
            min_on = fallback_config['min_on']
            final_pred_logic = (np.sum(label_arrays, axis=0) >= min_on).astype(int)
        else:
            raise ValueError(f"Unknown rule: {rule}")

        # Stage 3 XGBoost combiner가 있으면 사용
        if self.stage3_model is not None and self.stage3_backend == 'xgboost':
            # Stage 2 확률 예측
            # Stage 3 학습은 Stage2 OOF(uncalibrated)로 이루어지므로,
            # Stage 3 입력도 uncalibrated로 맞춰 분포 불일치를 줄임.
            stage2_probas = self.predict_stage2_proba(
                X, use_stage1_predictions, use_calibration=False
            )

            # Stage 1 예측 (필요한 경우)
            stage1_preds = None
            if self.stage3_include_stage1 and len(self.stage1_models) > 0:
                stage1_preds = self.predict_stage1(X)

            # Stage 3 피처 준비
            X_stage3 = self._prepare_stage3_features(
                X, stage2_probas, stage1_preds, self.stage3_mode
            )

            # XGBoost 예측
            final_pred = self.stage3_model.predict(X_stage3)
            return final_pred

        return final_pred_logic

    def predict_final_proba(
        self,
        X: pd.DataFrame,
        use_stage1_predictions: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Stage 3: Final PF 확률 예측

        Args:
            X: 피처 DataFrame
            use_stage1_predictions: Stage 1 예측값 사용 여부

        Returns:
            (chain_or_proba, stage3_proba or None, final_proba)
            - chain_or_proba: OR chain rule 확률 (항상)
            - stage3_proba: Stage 3 XGBoost 확률 (XGBoost 있을 때만)
            - final_proba: 최종 primary 확률 (backend에 따라 선택됨)
        """
        # Stage 2 확률 예측
        stage2_probas = self.predict_stage2_proba(X, use_stage1_predictions, use_calibration=True)
        stage2_probas_for_s3 = stage2_probas
        if self.stage3_model is not None and self.stage3_backend == 'xgboost':
            stage2_probas_for_s3 = self.predict_stage2_proba(X, use_stage1_predictions, use_calibration=False)

        # OR chain rule 확률 계산 (항상)
        fallback_config = self.config['data']['targets']['final_label']['fallback']
        inputs = fallback_config.get('inputs', ['S', 'W', 'I'])

        # P(A OR B OR C) = 1 - (1-A)(1-B)(1-C)
        chain_or_proba = np.ones(len(X))
        all_probas_available = True
        for key in inputs:
            proba = stage2_probas_for_s3.get(key)
            if proba is None:
                all_probas_available = False
                break
            chain_or_proba *= (1 - proba)
        chain_or_proba = 1 - chain_or_proba if all_probas_available else None

        # Stage 3 XGBoost 확률 (있으면)
        stage3_proba = None
        if self.stage3_model is not None and self.stage3_backend == 'xgboost':
            # Stage 1 예측 (필요한 경우)
            stage1_preds = None
            if self.stage3_include_stage1 and len(self.stage1_models) > 0:
                stage1_preds = self.predict_stage1(X)

            # Stage 3 피처 준비
            X_stage3 = self._prepare_stage3_features(
                X, stage2_probas_for_s3, stage1_preds, self.stage3_mode
            )

            # XGBoost 확률 예측
            stage3_proba = self.stage3_model.predict_proba(X_stage3)
            if stage3_proba.ndim == 2:
                stage3_proba = stage3_proba[:, 1]

        # Primary 확률 결정
        if stage3_proba is not None:
            final_proba = stage3_proba
        else:
            final_proba = chain_or_proba

        return chain_or_proba, stage3_proba, final_proba

    def evaluate_all_stages(
        self,
        X_test: pd.DataFrame,
        y_continuous_dict: Dict[str, pd.Series],
        y_middle_dict: Dict[str, pd.Series],
        y_final: Optional[pd.Series]
    ) -> Dict[str, Any]:
        """
        모든 stage 평가

        Args:
            X_test: 테스트 피처
            y_continuous_dict: 연속 타깃들
            y_middle_dict: Middle 라벨들
            y_final: Final 라벨

        Returns:
            전체 평가 결과 딕셔너리
        """
        self.logger.section("Evaluating All Stages")

        results = {}

        # 예측 결과 저장용 (CSV 저장 시 재사용)
        stage1_preds = None
        stage2_preds = None
        stage2_probas = None
        stage2_probas_for_s3 = None
        final_pred = None
        final_proba = None

        # Stage 1 평가
        if len(self.stage1_models) > 0:
            self.logger.info("\n--- Stage 1: Continuous Regression ---")
            stage1_results = {}

            stage1_preds = self.predict_stage1(X_test)

            for target_name, y_pred in stage1_preds.items():
                if target_name not in y_continuous_dict:
                    continue

                y_true = y_continuous_dict[target_name]
                metrics = evaluate_regression(y_true, y_pred)

                self.logger.info(f"\n{target_name}:")
                for metric, value in metrics.items():
                    self.logger.info(f"  {metric}: {value:.4f}")

                stage1_results[target_name] = metrics

            results['stage1'] = stage1_results

        # Stage 2 평가 (확률 계산 - Stage 3에서도 재사용)
        if len(self.stage2_models) > 0:
            self.logger.info("\n--- Stage 2: Middle Classification ---")
            stage2_results = {}

            stage2_preds = self.predict_stage2(X_test, use_stage1_predictions=True)
            stage2_probas = self.predict_stage2_proba(X_test, use_stage1_predictions=True, use_calibration=True)
            stage2_probas_for_s3 = stage2_probas
            if self.stage3_model is not None and self.stage3_backend == 'xgboost':
                stage2_probas_for_s3 = self.predict_stage2_proba(X_test, use_stage1_predictions=True, use_calibration=False)

            for label_name, y_pred in stage2_preds.items():
                if label_name not in y_middle_dict:
                    continue

                y_true = y_middle_dict[label_name]
                y_proba = stage2_probas.get(label_name)

                # y_proba 사용 가능 시 전달
                metrics = evaluate_classification(y_true, y_pred, y_proba)

                self.logger.info(f"\n{label_name}:")
                for metric, value in metrics.items():
                    self.logger.info(f"  {metric}: {value:.4f}")

                stage2_results[label_name] = metrics

            results['stage2'] = stage2_results

        # Stage 3 평가
        # 예측 결과 초기화 (CSV 저장 시 재사용)
        stage3_pred_logic = None
        stage3_proba_chain_or = None
        stage3_pred_stage3 = None
        stage3_proba_stage3 = None
        final_pred = None
        final_proba = None

        if y_final is not None:
            self.logger.info("\n--- Stage 3: Final PF ---")

            # 논리식 예측 (항상 계산)
            # Stage 2 binary predictions 사용
            fallback_config = self.config['data']['targets']['final_label']['fallback']
            rule = fallback_config['rule']
            inputs = fallback_config['inputs']

            label_arrays = []
            for key in inputs:
                if key in stage2_preds:
                    label_arrays.append(stage2_preds[key])

            if len(label_arrays) == len(inputs):
                if rule == 'OR':
                    stage3_pred_logic = np.any(label_arrays, axis=0).astype(int)
                elif rule == 'AND':
                    stage3_pred_logic = np.all(label_arrays, axis=0).astype(int)
                elif rule == 'at_least':
                    min_on = fallback_config['min_on']
                    stage3_pred_logic = (np.sum(label_arrays, axis=0) >= min_on).astype(int)

            # OR chain rule 확률 계산 (항상)
            if len(self.stage2_models) > 0 and stage2_probas_for_s3 is not None:
                proba_arrays = []
                all_probas_available = True
                for key in inputs:
                    proba = stage2_probas_for_s3.get(key)
                    if proba is None:
                        all_probas_available = False
                        break
                    proba_arrays.append(proba)

                if all_probas_available:
                    # P(A OR B OR C) = 1 - (1-A)(1-B)(1-C)
                    stage3_proba_chain_or = np.ones(len(proba_arrays[0]))
                    for proba in proba_arrays:
                        stage3_proba_chain_or *= (1 - proba)
                    stage3_proba_chain_or = 1 - stage3_proba_chain_or

            # Stage 3 XGBoost combiner (있으면)
            if self.stage3_model is not None and self.stage3_backend == 'xgboost':
                self.logger.info(f"\n  Stage 3 backend: XGBoost (mode={self.stage3_mode})")

                # Stage 1 예측 (필요한 경우)
                stage1_preds_for_s3 = None
                if self.stage3_include_stage1 and len(self.stage1_models) > 0:
                    stage1_preds_for_s3 = self.predict_stage1(X_test)

                # Stage 3 피처 준비
                X_stage3 = self._prepare_stage3_features(
                    X_test, stage2_probas_for_s3, stage1_preds_for_s3, self.stage3_mode
                )

                # XGBoost 예측
                stage3_pred_stage3 = self.stage3_model.predict(X_stage3)
                stage3_proba_stage3 = self.stage3_model.predict_proba(X_stage3)
                if stage3_proba_stage3.ndim == 2:
                    stage3_proba_stage3 = stage3_proba_stage3[:, 1]

                # Primary: XGBoost
                final_pred = stage3_pred_stage3
                final_proba = stage3_proba_stage3
                self.logger.info(f"  Primary score: Stage 3 XGBoost")
            else:
                # Primary: OR rule
                final_pred = stage3_pred_logic
                final_proba = stage3_proba_chain_or
                backend_info = self.stage3_backend if self.stage3_backend else 'or (default)'
                self.logger.info(f"  Stage 3 backend: {backend_info}")
                self.logger.info(f"  Primary score: chain OR rule")

            # 평가 - 논리식
            if stage3_pred_logic is not None:
                metrics_logic = evaluate_classification(y_final, stage3_pred_logic, stage3_proba_chain_or)
                self.logger.info(f"\n  Final PF (Logical OR):")
                for metric, value in metrics_logic.items():
                    self.logger.info(f"    {metric}: {value:.4f}")
            else:
                metrics_logic = {}

            # 평가 - XGBoost (있으면)
            if stage3_pred_stage3 is not None:
                metrics_xgb = evaluate_classification(y_final, stage3_pred_stage3, stage3_proba_stage3)
                self.logger.info(f"\n  Final PF (XGBoost combiner):")
                for metric, value in metrics_xgb.items():
                    self.logger.info(f"    {metric}: {value:.4f}")
            else:
                metrics_xgb = None

            # Stage 3 결과 저장
            results['stage3'] = {
                'logic': metrics_logic,
                'xgboost': metrics_xgb,
                'backend': self.stage3_backend or 'or',
                'primary_metrics': metrics_xgb if metrics_xgb else metrics_logic
            }

        # 예측 결과 포함 (CSV 저장 시 재사용을 위해)
        results['_predictions'] = {
            'stage1': stage1_preds,
            'stage2': stage2_preds,
            'stage2_proba': stage2_probas,
            # Stage 3 predictions - 항상 저장
            'stage3_pred_logic': stage3_pred_logic,
            'stage3_proba_chain_or': stage3_proba_chain_or,
            # Stage 3 XGBoost (있으면)
            'stage3_pred_stage3': stage3_pred_stage3,
            'stage3_proba_stage3': stage3_proba_stage3,
            # Primary (diagnostics에서 사용)
            'stage3': final_pred,
            'stage3_proba': final_proba
        }

        return results

    # save_results는 BasePipeline에서 상속

    def train(
        self,
        X_train: pd.DataFrame,
        y_continuous_dict: Dict[str, pd.Series],
        y_middle_dict: Dict[str, pd.Series],
        X_val: pd.DataFrame,
        y_val_continuous_dict: Dict[str, pd.Series],
        y_val_middle_dict: Dict[str, pd.Series]
    ) -> Tuple[Dict, Dict]:
        """
        Full training (Stage1 + Stage2) - BasePipeline 인터페이스 구현

        Args:
            X_train: 학습 피처
            y_continuous_dict: 연속 타깃 딕셔너리
            y_middle_dict: Middle 라벨 딕셔너리
            X_val: 검증 피처
            y_val_continuous_dict: 검증 연속 타깃
            y_val_middle_dict: 검증 middle 라벨

        Returns:
            (stage1_results, stage2_results)
        """
        stage1_results = self.train_stage1(X_train, y_continuous_dict, X_val, y_val_continuous_dict)
        stage2_results = self.train_stage2(X_train, y_middle_dict, X_val, y_val_middle_dict)

        return stage1_results, stage2_results

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_continuous_dict: Dict[str, pd.Series],
        y_middle_dict: Dict[str, pd.Series],
        y_final: Optional[pd.Series],
        idx_test: Optional[pd.Index] = None
    ) -> Dict[str, Any]:
        """
        Full evaluation (Stage1 + Stage2 + Stage3) - BasePipeline 인터페이스 구현

        Args:
            X_test: 테스트 피처
            y_continuous_dict: 연속 타깃 딕셔너리
            y_middle_dict: Middle 라벨 딕셔너리
            y_final: Final PF 라벨
            idx_test: 테스트 인덱스 (diagnostics용)

        Returns:
            전체 평가 결과
        """
        results = self.evaluate_all_stages(X_test, y_continuous_dict, y_middle_dict, y_final)

        return results



