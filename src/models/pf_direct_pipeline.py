"""
Direct PFFR classification pipeline.

This pipeline trains a single-stage binary classifier for the study's PFFR outcome.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..utils.metrics import evaluate_classification
from .base_pipeline import BasePipeline
from .factory import ModelFactory
from .xgb_trainer import XGBTrainer


class PFDirectPipeline(BasePipeline):
    """Single-stage PFFR prediction pipeline."""

    def __init__(self, config: Dict, output_dir: Optional[Path] = None, mode: str = "experiment"):
        super().__init__(config, output_dir, mode)
        self.pf_models = {}

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Dict[str, Dict[str, float]]:
        """Train direct PFFR models."""
        self.logger.section("Direct PFFR Training")

        direct_models = self.config.get("models", {}).get("direct", {})
        if not direct_models:
            raise ValueError("No direct models defined in config['models']['direct']")

        results = {}
        for model_name, model_spec in direct_models.items():
            self.logger.info(f"\n{'=' * 80}")
            self.logger.info(f"Training: {model_name} (direct PFFR classifier)")
            self.logger.info(f"{'=' * 80}")

            random_state = self.config["experiment"]["seed"]
            model_spec_with_seed = dict(model_spec)
            model_spec_with_seed.setdefault("trainer_params", {})
            model_spec_with_seed["trainer_params"]["random_state"] = random_state

            model = ModelFactory.create(model_spec_with_seed)

            if isinstance(model, XGBTrainer):
                trainer_params = getattr(model, "_trainer_params", {})
                X_full = pd.concat([X_train, X_val], axis=0)
                y_full = pd.concat([y_train, y_val], axis=0)

                model.fit_with_oof(
                    X_full,
                    y_full,
                    calibration_method=trainer_params.get("calibrate"),
                    early_stopping_rounds=trainer_params.get("early_stopping_rounds", 10),
                    verbose=False,
                )

                y_full_pred = model.predict(X_full)
                y_full_prob = model.predict_proba(X_full)[:, 1]
                n_train = len(X_train)
                y_train_pred = y_full_pred[:n_train]
                y_train_prob = y_full_prob[:n_train]
                y_val_pred = y_full_pred[n_train:]
                y_val_prob = y_full_prob[n_train:]
            else:
                model.fit(X_train, y_train, X_val=X_val, y_val=y_val, verbose=False)
                y_train_pred = model.predict(X_train)
                y_val_pred = model.predict(X_val)
                y_train_prob = model.predict_proba(X_train)[:, 1]
                y_val_prob = model.predict_proba(X_val)[:, 1]

            train_metrics = evaluate_classification(y_train, y_train_pred, y_train_prob)
            val_metrics = evaluate_classification(y_val, y_val_pred, y_val_prob)

            self.logger.info("\nTrain metrics:")
            for metric, value in train_metrics.items():
                self.logger.info(f"  {metric}: {value:.4f}")

            self.logger.info("\nVal metrics:")
            for metric, value in val_metrics.items():
                self.logger.info(f"  {metric}: {value:.4f}")

            self.pf_models[model_name] = model
            results[model_name] = {
                "train": train_metrics,
                "val": val_metrics,
            }
            self.save_model(model, model_name, "pf_direct")

        self.logger.info(f"\nDirect PFFR training complete: Trained {len(self.pf_models)} models")
        return results

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        idx_test: Optional[pd.Index] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate direct PFFR models."""
        self.logger.section("Direct PFFR Evaluation")

        results = {}
        for model_name, model in self.pf_models.items():
            self.logger.info(f"\n{'=' * 80}")
            self.logger.info(f"Evaluating: {model_name}")
            self.logger.info(f"{'=' * 80}")

            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            metrics = evaluate_classification(y_test, y_pred, y_prob)

            self.logger.info("\nTest metrics:")
            for metric, value in metrics.items():
                self.logger.info(f"  {metric}: {value:.4f}")

            results[model_name] = metrics

        return results

    def predict(self, X: pd.DataFrame, model_name: Optional[str] = None) -> np.ndarray:
        """Predict PFFR labels."""
        if model_name is None:
            if not self.pf_models:
                raise ValueError("No models trained")
            model_name = list(self.pf_models.keys())[0]

        if model_name not in self.pf_models:
            raise ValueError(f"Model '{model_name}' not found")

        return self.pf_models[model_name].predict(X)

    def predict_proba(self, X: pd.DataFrame, model_name: Optional[str] = None) -> np.ndarray:
        """Predict PFFR probabilities."""
        if model_name is None:
            if not self.pf_models:
                raise ValueError("No models trained")
            model_name = list(self.pf_models.keys())[0]

        if model_name not in self.pf_models:
            raise ValueError(f"Model '{model_name}' not found")

        return self.pf_models[model_name].predict_proba(X)

