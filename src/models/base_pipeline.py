"""
Base Pipeline
모든 파이프라인의 공통 로직 추상화
"""

import json
import numpy as np
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Any
from ..utils.logger import get_logger
from .xgb import XGBModel
from .xgb_trainer import XGBTrainer


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


class BasePipeline(ABC):
    """파이프라인 기본 클래스 (추상)"""

    def __init__(self, config: Dict[str, Any], output_dir: Optional[Path] = None, mode: str = "experiment"):
        """
        Args:
            config: 실험 config 딕셔너리
            output_dir: 결과 저장 디렉토리
            mode: execution mode (experiment/diagnose)
        """
        self.config = config
        self.output_dir = Path(output_dir) if output_dir else None
        self.mode = mode
        self.logger = get_logger(self.__class__.__name__)

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        # 파이프라인별 모델 저장소 (상속 클래스에서 정의)
        self.models = {}

    @abstractmethod
    def train(self, *args, **kwargs):
        """파이프라인별 학습 로직 (추상 메서드)"""
        pass

    @abstractmethod
    def evaluate(self, *args, **kwargs):
        """파이프라인별 평가 로직 (추상 메서드)"""
        pass

    def _create_model(self, model_config: Dict[str, Any]) -> Any:
        """
        모델 인스턴스 생성 (공통 로직)

        Args:
            model_config: 모델 설정
                {
                    'name': 'model_name',
                    'type': 'xgboost',
                    'stage': 'continuous' or 'middle' or 'pf_direct',
                    'params': {...}
                }

        Returns:
            모델 인스턴스 (XGBModel)
        """
        model_type = model_config['type']
        stage = model_config['stage']
        params = model_config.get('params', {})

        # Task 결정
        if stage == 'continuous':
            task = 'regression'
        else:
            task = 'classification'

        # 모델 생성
        random_state = self.config['experiment']['seed']

        if model_type == 'xgboost':
            model = XGBModel(task=task, params=params, random_state=random_state)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        return model

    def save_results(self, results: Dict[str, Any], filename: str = "results.json"):
        """
        결과 저장 (공통 로직)

        Args:
            results: 결과 딕셔너리
            filename: 저장 파일명
        """
        if not self.output_dir:
            self.logger.warning("No output_dir specified, results not saved")
            return

        output_file = self.output_dir / filename

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

        self.logger.info(f"Results saved to: {output_file}")

    def save_model(self, model: Any, model_name: str, stage: str):
        """
        모델 저장 (공통 로직)

        Args:
            model: 모델 인스턴스
            model_name: 모델 이름
            stage: 스테이지 이름 (stage1, stage2, pf_direct)
        """
        if not self.output_dir:
            return

        # 새 경로 구조: models/{stage}/
        model_dir = self.output_dir / "models" / stage
        model_dir.mkdir(parents=True, exist_ok=True)

        # OOF Trainer는 디렉토리로 저장, Simple은 .pkl 파일로 저장
        # Import lazily to avoid circular imports
        from .xgb_trainer import XGBTrainer

        if isinstance(model, XGBTrainer):
            model_path = model_dir / model_name  # 디렉토리
        else:
            model_path = model_dir / f"{model_name}.pkl"  # 파일
        model.save(model_path)

        self.logger.info(f"Model saved: {model_path}")

    def get_pipeline_type(self) -> str:
        """
        파이프라인 타입 반환

        Returns:
            'hierarchical' or 'pf_direct'
        """
        return self.config['data']['targets'].get('type', 'hierarchical')

    def get_experiment_name(self) -> str:
        """
        실험 이름 반환

        Returns:
            실험 이름
        """
        return self.config['experiment']['name']


