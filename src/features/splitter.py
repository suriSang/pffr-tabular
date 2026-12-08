"""
데이터 분할
Train/Validation/Test 분할 및 저장
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from ..utils.logger import get_logger


class DataSplitter:
    """데이터 분할 클래스"""

    def __init__(self, output_dir: Optional[Path] = None, random_state: int = 42):
        """
        Args:
            output_dir: 분할 결과 저장 디렉토리
            random_state: 랜덤 시드
        """
        self.logger = get_logger("DataSplitter")
        self.output_dir = Path(output_dir) if output_dir else None
        self.random_state = random_state

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def train_val_test_split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Train/Val/Test 분할

        Args:
            X: 피처 DataFrame
            y: 타겟 Series
            train_size: 학습 비율
            val_size: 검증 비율
            test_size: 테스트 비율
            stratify: 층화 샘플링 여부

        Returns:
            (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        self.logger.section("Train/Val/Test Split")

        # 비율 확인
        total = train_size + val_size + test_size
        if not np.isclose(total, 1.0):
            raise ValueError(f"Sizes must sum to 1.0, got {total}")

        self.logger.info(f"Split ratio: Train={train_size}, Val={val_size}, Test={test_size}")
        self.logger.info(f"Stratified: {stratify}")

        # 인덱스 리셋
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)

        # 1단계: Train + Val vs Test 분할
        stratify_arr = y if stratify else None

        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_arr
        )

        # 2단계: Train vs Val 분할
        val_ratio = val_size / (train_size + val_size)
        stratify_arr = y_trainval if stratify else None

        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval,
            test_size=val_ratio,
            random_state=self.random_state,
            stratify=stratify_arr
        )

        # 분포 출력
        self._log_split_distribution("Train", y_train, len(X))
        self._log_split_distribution("Val", y_val, len(X))
        self._log_split_distribution("Test", y_test, len(X))

        # 저장
        if self.output_dir:
            self._save_split(X_train, y_train, "train")
            self._save_split(X_val, y_val, "val")
            self._save_split(X_test, y_test, "test")

            # 인덱스 저장
            self._save_indices({
                'train': X_train.index.tolist(),
                'val': X_val.index.tolist(),
                'test': X_test.index.tolist()
            })

            self.logger.info(f"\nSaved splits to: {self.output_dir}")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def create_cv_folds(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_folds: int = 5,
        stratified: bool = True
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Cross-validation folds 생성

        Args:
            X: 피처 DataFrame
            y: 타겟 Series
            n_folds: Fold 개수
            stratified: 층화 여부

        Returns:
            (train_idx, val_idx) 튜플의 리스트
        """
        self.logger.section(f"Creating {n_folds}-Fold CV")
        self.logger.info(f"Stratified: {stratified}")

        # 인덱스 리셋
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)

        # KFold 생성
        if stratified:
            kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.random_state)
        else:
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=self.random_state)

        folds = []

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X, y if stratified else None)):
            self.logger.info(f"\nFold {fold_idx + 1}:")
            self.logger.info(f"  Train: {len(train_idx)} samples")
            self.logger.info(f"  Val: {len(val_idx)} samples")

            # 분포 확인
            if stratified:
                train_dist = y.iloc[train_idx].value_counts()
                val_dist = y.iloc[val_idx].value_counts()

                self.logger.info(f"  Train distribution: {train_dist.to_dict()}")
                self.logger.info(f"  Val distribution: {val_dist.to_dict()}")

            folds.append((train_idx, val_idx))

        # 저장
        if self.output_dir:
            fold_indices = {}
            for fold_idx, (train_idx, val_idx) in enumerate(folds):
                fold_indices[f'fold_{fold_idx + 1}'] = {
                    'train': train_idx.tolist(),
                    'val': val_idx.tolist()
                }

            self._save_indices(fold_indices, filename='cv_folds.json')
            self.logger.info(f"\nSaved CV folds to: {self.output_dir}")

        return folds

    def _log_split_distribution(self, split_name: str, y: pd.Series, total_samples: int):
        """
        분할 분포 로깅

        Args:
            split_name: 분할 이름
            y: 타겟 Series
            total_samples: 전체 샘플 수
        """
        dist = y.value_counts()
        pct_of_total = len(y) / total_samples * 100

        self.logger.info(f"\n{split_name} set: {len(y)} samples ({pct_of_total:.1f}%)")

        for val, count in dist.items():
            pct = count / len(y) * 100
            self.logger.info(f"  Class {val}: {count} ({pct:.1f}%)")

    def _save_split(self, X: pd.DataFrame, y: pd.Series, split_name: str):
        """
        분할 데이터 저장

        Args:
            X: 피처 DataFrame
            y: 타겟 Series
            split_name: 분할 이름 (train, val, test)
        """
        X.to_parquet(self.output_dir / f"{split_name}_X.parquet")
        y.to_frame(name=y.name).to_parquet(self.output_dir / f"{split_name}_y.parquet")

    def _save_indices(self, indices: Dict, filename: str = 'split_indices.json'):
        """
        인덱스 저장

        Args:
            indices: 인덱스 딕셔너리
            filename: 저장 파일명
        """
        import json

        with open(self.output_dir / filename, 'w', encoding='utf-8') as f:
            json.dump(indices, f, indent=2)

    def load_split(
        self,
        split_dir: Path,
        split_name: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        저장된 분할 데이터 로드

        Args:
            split_dir: 분할 데이터 디렉토리
            split_name: 분할 이름 (train, val, test)

        Returns:
            (X, y)
        """
        X = pd.read_parquet(split_dir / f"{split_name}_X.parquet")
        y = pd.read_parquet(split_dir / f"{split_name}_y.parquet").iloc[:, 0]

        self.logger.info(f"Loaded {split_name} split: X={X.shape}, y={y.shape}")

        return X, y

    def load_cv_folds(self, split_dir: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        저장된 CV folds 로드

        Args:
            split_dir: 분할 데이터 디렉토리

        Returns:
            (train_idx, val_idx) 튜플의 리스트
        """
        import json

        with open(split_dir / 'cv_folds.json', 'r', encoding='utf-8') as f:
            fold_indices = json.load(f)

        folds = []
        for fold_name in sorted(fold_indices.keys()):
            train_idx = np.array(fold_indices[fold_name]['train'])
            val_idx = np.array(fold_indices[fold_name]['val'])
            folds.append((train_idx, val_idx))

        self.logger.info(f"Loaded {len(folds)} CV folds from {split_dir}")

        return folds

    def balance_dataset(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        strategy: str = 'undersample',
        ratio: Optional[float] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        클래스 불균형 처리

        Args:
            X: 피처 DataFrame
            y: 타겟 Series
            strategy: 전략 ('undersample', 'oversample')
            ratio: 목표 비율 (소수 클래스 / 다수 클래스)

        Returns:
            (X_balanced, y_balanced)
        """
        self.logger.section(f"Balancing Dataset ({strategy})")

        # 현재 분포
        dist = y.value_counts()
        self.logger.info(f"Original distribution: {dist.to_dict()}")

        majority_class = dist.idxmax()
        minority_class = dist.idxmin()

        majority_count = dist[majority_class]
        minority_count = dist[minority_class]

        self.logger.info(f"Majority class: {majority_class} ({majority_count})")
        self.logger.info(f"Minority class: {minority_class} ({minority_count})")

        if strategy == 'undersample':
            # 다수 클래스 언더샘플링
            if ratio is None:
                target_majority_count = minority_count
            else:
                target_majority_count = int(minority_count / ratio)

            # 다수 클래스 샘플링
            majority_idx = y[y == majority_class].index
            sampled_majority_idx = np.random.choice(
                majority_idx,
                size=min(target_majority_count, len(majority_idx)),
                replace=False
            )

            # 소수 클래스와 합치기
            minority_idx = y[y == minority_class].index
            balanced_idx = np.concatenate([sampled_majority_idx, minority_idx])

            X_balanced = X.loc[balanced_idx]
            y_balanced = y.loc[balanced_idx]

        elif strategy == 'oversample':
            # 소수 클래스 오버샘플링
            if ratio is None:
                target_minority_count = majority_count
            else:
                target_minority_count = int(majority_count * ratio)

            # 소수 클래스 샘플링 (중복 허용)
            minority_idx = y[y == minority_class].index
            sampled_minority_idx = np.random.choice(
                minority_idx,
                size=target_minority_count,
                replace=True
            )

            # 다수 클래스와 합치기
            majority_idx = y[y == majority_class].index
            balanced_idx = np.concatenate([majority_idx, sampled_minority_idx])

            X_balanced = X.loc[balanced_idx]
            y_balanced = y.loc[balanced_idx]

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # 결과 분포
        dist_balanced = y_balanced.value_counts()
        self.logger.info(f"\nBalanced distribution: {dist_balanced.to_dict()}")
        self.logger.info(f"Total samples: {len(X)} -> {len(X_balanced)}")

        return X_balanced, y_balanced


# ============================================================================
# Standalone Functions for Selection Split (3-Split Mode)
# ============================================================================

def selection_split(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    val_ratio: float = 0.15,
    random_state: int = 42,
    stratify: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Dev (train+val) 데이터를 train'과 sel-val로 분할.

    Data leakage 방지를 위한 3-split 모드에서 사용:
    - train': 모델 학습용
    - sel-val: SHAP ranking, Ablation sweep 등 선택용
    - (Test는 이미 분리되어 있음 - 최종 보고용)

    Args:
        X_dev: Dev 데이터 (train + val 합쳐진 상태)
        y_dev: Dev 타겟 (numpy array)
        val_ratio: sel-val 비율 (default: 0.15)
        random_state: 랜덤 시드
        stratify: 층화 샘플링 여부

    Returns:
        Tuple of (X_train_prime, X_sel_val, y_train_prime, y_sel_val)
    """
    # 인덱스 리셋
    X_dev = X_dev.reset_index(drop=True)
    if isinstance(y_dev, pd.Series):
        y_dev = y_dev.reset_index(drop=True).values

    # 층화 분할
    stratify_arr = y_dev if stratify else None

    X_train_prime, X_sel_val, y_train_prime, y_sel_val = train_test_split(
        X_dev, y_dev,
        test_size=val_ratio,
        random_state=random_state,
        stratify=stratify_arr
    )

    return X_train_prime, X_sel_val, y_train_prime, y_sel_val


def selection_split_multi_seed(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    seeds: List[int],
    val_ratio: float = 0.15,
    stratify: bool = True
) -> Dict[int, Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]]:
    """
    여러 시드로 selection split 수행.

    Args:
        X_dev: Dev 데이터
        y_dev: Dev 타겟
        seeds: 시드 리스트 (예: [41, 42, 43, 44, 45])
        val_ratio: sel-val 비율
        stratify: 층화 샘플링 여부

    Returns:
        Dict mapping seed to (X_train_prime, X_sel_val, y_train_prime, y_sel_val)
    """
    results = {}

    for seed in seeds:
        results[seed] = selection_split(
            X_dev, y_dev,
            val_ratio=val_ratio,
            random_state=seed,
            stratify=stratify
        )

    return results

