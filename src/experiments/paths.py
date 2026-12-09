"""
Experiment Paths Manager

실험 폴더 내 모든 아티팩트 경로를 중앙에서 관리하는 클래스.
경로 변경 시 이 파일만 수정하면 됨.

폴더 구조:
    <experiment>/
    ├── experiment_summary.json     # 루트 (요약)
    ├── experiment_results.json     # 루트 (요약)
    ├── features_used.json          # 루트 (요약)
    ├── pf_metrics.csv              # 루트 (요약)
    ├── hierarchical_PF_importance.csv  # 루트 (요약)
    │
    ├── data/                       # 원시 데이터
    │   ├── X_train.parquet
    │   ├── X_test.parquet
    │   ├── y_train.parquet
    │   └── y_test.parquet
    │
    ├── metrics/                    # 스테이지별 메트릭
    │   ├── stage1_test_metrics.csv
    │   ├── stage2_test_metrics.csv
    │   ├── stage3_test_metrics.csv
    │   └── direct_test_metrics.csv
    │
    ├── predictions/                # 예측값
    │   ├── stage1_predictions.csv
    │   ├── stage2_predictions.csv
    │   ├── stage3_predictions.csv
    │   ├── stage3_oof_predictions.csv  # OOF for threshold selection
    │   ├── pf_predictions.csv
    │   └── test_predictions.csv
    │
    ├── importance/                 # 피처 중요도 (flat 형식)
    │   ├── PF.csv
    │   ├── stage1_grip_kg.csv
    │   ├── stage2_S.csv
    │   ├── stage3_PF.csv           # Stage 3 combiner
    │   └── direct_pf.csv
    │
    ├── models/                     # 학습된 모델
    │   ├── stage1/
    │   │   ├── grip_kg.pkl
    │   │   └── ...
    │   ├── stage2/
    │   │   ├── S.pkl
    │   │   └── ...
    │   └── stage3/                 # Stage 3 combiner
    │       └── PF/
    │
    └── diagnostics/                # 진단 결과
"""

from pathlib import Path
from typing import Union


class ExperimentPaths:
    """실험 폴더 내 모든 아티팩트 경로를 관리하는 클래스."""

    def __init__(self, exp_dir: Union[str, Path]):
        """
        Args:
            exp_dir: 실험 출력 디렉토리 경로
        """
        self.exp_dir = Path(exp_dir)

        # 하위 디렉토리 정의
        self.data_dir = self.exp_dir / "data"
        self.metrics_dir = self.exp_dir / "metrics"
        self.predictions_dir = self.exp_dir / "predictions"
        self.importance_dir = self.exp_dir / "importance"
        self.models_dir = self.exp_dir / "models"
        self.diagnostics_dir = self.exp_dir / "diagnostics"

    # =========================================================================
    # 디렉토리 생성
    # =========================================================================

    def ensure_dirs(self) -> None:
        """모든 하위 디렉토리 생성."""
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(exist_ok=True)
        self.metrics_dir.mkdir(exist_ok=True)
        self.predictions_dir.mkdir(exist_ok=True)
        self.importance_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        self.diagnostics_dir.mkdir(exist_ok=True)

    def ensure_model_stage_dir(self, stage: str) -> Path:
        """모델 스테이지 디렉토리 생성 및 반환.

        Args:
            stage: "stage1", "stage2", "pf_direct" 등

        Returns:
            생성된 디렉토리 경로
        """
        stage_dir = self.models_dir / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        return stage_dir

    # =========================================================================
    # 루트 레벨 (요약/메타)
    # =========================================================================

    @property
    def experiment_summary(self) -> Path:
        """experiment_summary.json 경로."""
        return self.exp_dir / "experiment_summary.json"

    @property
    def experiment_results(self) -> Path:
        """experiment_results.json 경로."""
        return self.exp_dir / "experiment_results.json"

    @property
    def features_used(self) -> Path:
        """features_used.json 경로."""
        return self.exp_dir / "features_used.json"

    @property
    def pf_metrics(self) -> Path:
        """pf_metrics.csv 경로 (루트에 유지 - 요약)."""
        return self.exp_dir / "pf_metrics.csv"

    @property
    def hierarchical_pf_importance(self) -> Path:
        """hierarchical_PF_importance.csv 경로 (루트에 유지 - 요약)."""
        return self.exp_dir / "hierarchical_PF_importance.csv"

    # =========================================================================
    # data/ (원시 데이터)
    # =========================================================================

    @property
    def x_train(self) -> Path:
        """X_train.parquet 경로."""
        return self.data_dir / "X_train.parquet"

    @property
    def x_val(self) -> Path:
        """X_val.parquet 경로 (selection_split용)."""
        return self.data_dir / "X_val.parquet"

    @property
    def x_test(self) -> Path:
        """X_test.parquet 경로."""
        return self.data_dir / "X_test.parquet"

    @property
    def y_train(self) -> Path:
        """y_train.parquet 경로."""
        return self.data_dir / "y_train.parquet"

    @property
    def y_val(self) -> Path:
        """y_val.parquet 경로 (selection_split용)."""
        return self.data_dir / "y_val.parquet"

    @property
    def y_test(self) -> Path:
        """y_test.parquet 경로."""
        return self.data_dir / "y_test.parquet"

    # =========================================================================
    # metrics/ (스테이지별 메트릭)
    # =========================================================================

    def stage_metrics(self, stage: int) -> Path:
        """스테이지별 test metrics 경로.

        Args:
            stage: 1, 2, 3

        Returns:
            stage{N}_test_metrics.csv 경로
        """
        return self.metrics_dir / f"stage{stage}_test_metrics.csv"

    @property
    def direct_metrics(self) -> Path:
        """direct_test_metrics.csv 경로."""
        return self.metrics_dir / "direct_test_metrics.csv"

    # =========================================================================
    # predictions/ (예측값)
    # =========================================================================

    def stage_predictions(self, stage: int) -> Path:
        """스테이지별 predictions 경로.

        Args:
            stage: 1, 2, 3

        Returns:
            stage{N}_predictions.csv 경로
        """
        return self.predictions_dir / f"stage{stage}_predictions.csv"

    def stage_oof_predictions(self, stage: int) -> Path:
        """스테이지별 OOF predictions 경로.

        OOF predictions are used for threshold selection without data leakage.

        Args:
            stage: 1, 2, or 3
                - Stage 1: regression OOF (continuous values)
                - Stage 2: classification OOF (S, W, I probabilities)
                - Stage 3: PFFR classification OOF (threshold selection용)

        Returns:
            stage{N}_oof_predictions.csv 경로
        """
        return self.predictions_dir / f"stage{stage}_oof_predictions.csv"

    @property
    def pf_predictions(self) -> Path:
        """pf_predictions.csv 경로 (direct pipeline)."""
        return self.predictions_dir / "pf_predictions.csv"

    @property
    def test_predictions(self) -> Path:
        """test_predictions.csv 경로 (diagnose mode)."""
        return self.predictions_dir / "test_predictions.csv"

    # =========================================================================
    # importance/ (피처 중요도 - flat 형식)
    # =========================================================================

    @property
    def pf_importance(self) -> Path:
        """PF.csv 경로 (importance 폴더 내)."""
        return self.importance_dir / "PF.csv"

    def stage1_importance(self, target_name: str) -> Path:
        """Stage 1 타깃별 importance 경로.

        Args:
            target_name: "grip_kg", "mets_week", "speed_pws_mps" 등

        Returns:
            stage1_{target_name}.csv 경로
        """
        return self.importance_dir / f"stage1_{target_name}.csv"

    def stage2_importance(self, label_name: str) -> Path:
        """Stage 2 레이블별 importance 경로.

        Args:
            label_name: "S", "W", "I" 등

        Returns:
            stage2_{label_name}.csv 경로
        """
        return self.importance_dir / f"stage2_{label_name}.csv"

    def stage3_importance(self, model_name: str = "PF") -> Path:
        """Stage 3 combiner 모델 importance 경로.

        Args:
            model_name: 모델 이름 (기본값: "PF")

        Returns:
            stage3_{model_name}.csv 경로
        """
        return self.importance_dir / f"stage3_{model_name}.csv"

    def direct_importance(self, model_name: str) -> Path:
        """Direct pipeline 모델별 importance 경로.

        Args:
            model_name: 모델 이름

        Returns:
            direct_{model_name}.csv 경로
        """
        return self.importance_dir / f"direct_{model_name}.csv"

    # =========================================================================
    # models/ (학습된 모델)
    # =========================================================================

    def model_file(self, stage: str, name: str, ext: str = "pkl") -> Path:
        """모델 파일 경로.

        Args:
            stage: "stage1", "stage2", "pf_direct"
            name: 모델/타깃 이름
            ext: 확장자 ("pkl", "json")

        Returns:
            models/{stage}/{name}.{ext} 경로
        """
        return self.models_dir / stage / f"{name}.{ext}"

    def stage3_model_dir(self, model_name: str = "PF") -> Path:
        """Stage 3 combiner 모델 디렉토리 경로.

        Stage 3 XGBoost combiner는 OOF trainer 형식으로 저장됨.
        - fold_0_model.ubj, fold_1_model.ubj, ...
        - fold_0_calibrated.pkl, ...
        - trainer_metadata.json

        Args:
            model_name: 모델 이름 (기본값: "PF")

        Returns:
            models/stage3/{model_name}/ 경로
        """
        return self.models_dir / "stage3" / model_name

    # =========================================================================
    # diagnostics/ (진단 결과)
    # =========================================================================

    def diagnostics_file(self, filename: str) -> Path:
        """진단 결과 파일 경로.

        Args:
            filename: 파일명

        Returns:
            diagnostics/{filename} 경로
        """
        return self.diagnostics_dir / filename

    # =========================================================================
    # 하위 호환성 (deprecated - 기존 코드 마이그레이션용)
    # =========================================================================

    def legacy_stage_dir(self, stage: str) -> Path:
        """기존 stage1/, stage2/ 디렉토리 경로 (deprecated).

        WARNING: 이 메서드는 하위 호환성을 위해 유지됨.
        새 코드에서는 사용하지 말 것.
        """
        return self.exp_dir / stage

    # =========================================================================
    # 유틸리티
    # =========================================================================

    def list_all_files(self) -> list:
        """실험 폴더 내 모든 파일 목록 반환."""
        if not self.exp_dir.exists():
            return []
        return [str(p.relative_to(self.exp_dir)) for p in self.exp_dir.rglob("*") if p.is_file()]

    def __repr__(self) -> str:
        return f"ExperimentPaths(exp_dir='{self.exp_dir}')"

