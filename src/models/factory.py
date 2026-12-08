"""Model factory for the public XGBoost pipelines."""

from typing import Any, Dict, Union

from .xgb import XGBModel
from .xgb_trainer import XGBTrainer
from ..utils.logger import get_logger


class ModelFactory:
    """Create a model or trainer from a model specification."""

    logger = get_logger("ModelFactory")

    @staticmethod
    def create(model_spec: Dict[str, Any]) -> Union[XGBModel, XGBTrainer]:
        """
        Create an XGBoost model or OOF trainer from a model specification.
        """
        backend = model_spec.get("backend")
        trainer = model_spec.get("trainer")
        task = model_spec.get("task")
        model_params = dict(model_spec.get("model_params", {}))
        trainer_params = dict(model_spec.get("trainer_params", {}))

        ModelFactory.logger.info(
            f"Creating model: backend={backend}, trainer={trainer}, task={task}"
        )

        if backend != "xgboost":
            raise ValueError(
                f"Unknown backend '{backend}'. Valid options: 'xgboost'"
            )

        if trainer == "simple":
            return XGBModel(
                task=task,
                params=model_params,
                random_state=trainer_params.get("random_state", 42),
            )

        if trainer == "oof":
            trainer_obj = XGBTrainer(
                task=task,
                params=model_params,
                random_state=trainer_params.get("random_state", 42),
                n_folds=trainer_params.get("n_splits", 5),
            )
            trainer_obj._trainer_params = trainer_params
            return trainer_obj

        raise ValueError(
            f"Unknown trainer '{trainer}' for backend 'xgboost'. "
            "Valid options: 'simple', 'oof'"
        )

