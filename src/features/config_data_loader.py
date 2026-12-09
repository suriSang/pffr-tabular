"""
Config 기반 데이터 로더
여러 parquet 조인, 블랙리스트 필터링, 타깃 로드
"""

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from ..utils.logger import get_logger
from .order_utils import apply_canonical_order, compute_feature_order_hash, log_feature_order_info


# ============================================================================
# Standalone Helper Functions
# ============================================================================

def get_feature_columns_preview(
    feature_config: Dict[str, Any],
    base_dir: Path = None,
    logger=None
) -> List[str]:
    """
    데이터 로딩 없이 feature_set의 컬럼 목록만 미리 조회.

    parquet 스키마만 읽어서 빠르게 컬럼명 확인.
    whitelist/blacklist 필터링도 적용.

    Args:
        feature_config: Features config dict (data.features 섹션)
        base_dir: 경로 기준 디렉토리 (기본: cwd)
        logger: Optional logger instance

    Returns:
        필터링 후 컬럼명 리스트
    """
    if base_dir is None:
        base_dir = Path.cwd()

    sources = feature_config.get('sources', [])
    if not sources:
        return []

    # 모든 소스에서 컬럼명 수집 (스키마만 읽기 - 빠름)
    all_columns = set()
    id_key = 'no'  # Default ID key

    for source in sources:
        source_path = base_dir / source['path']
        if not source_path.exists():
            if logger:
                logger.warning(f"Source not found: {source_path}")
            continue

        # PyArrow로 스키마만 읽기 (데이터 로딩 없음)
        schema = pq.read_schema(source_path)
        cols = schema.names
        all_columns.update(cols)

    # ID/hash 컬럼 제거
    exclude_prefixes = ['row_hash', 'participants_id']
    columns = [
        col for col in all_columns
        if col != id_key
        and not any(col.startswith(prefix) for prefix in exclude_prefixes)
    ]

    # whitelist/blacklist 적용
    whitelist = feature_config.get('whitelist', [])
    blacklist = feature_config.get('blacklist', [])

    if whitelist:
        # 화이트리스트: 존재하는 것만 유지
        columns = [col for col in whitelist if col in columns]
    elif blacklist:
        # 블랙리스트: 제거
        columns = [col for col in columns if col not in blacklist]

    return sorted(columns)


class ConfigDataLoader:
    """Config 기반 데이터 로더 클래스"""

    def __init__(self, config: Union[Path, str, Dict]):
        """
        Args:
            config: 실험 config (파일 경로 또는 dict)
        """
        self.logger = get_logger("ConfigDataLoader")

        # Config 로드 (경로 또는 딕셔너리)
        if isinstance(config, dict):
            # 이미 로드된 config dict
            self.config = config
            self.config_path = None
            self.base_dir = Path.cwd()  # 프로젝트 루트
        else:
            # 파일 경로
            self.config_path = Path(config)
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            self.base_dir = self.config_path.parent.parent.parent  # project root

        self.id_key = self.config['id']['key']
        self.logger.info(f"Loaded config: {self.config['experiment']['name']}")

    def load_all(self) -> Tuple[pd.DataFrame, Dict[str, pd.Series], Dict[str, pd.Series], Optional[pd.Series]]:
        """
        전체 데이터 로드

        Returns:
            (features, continuous_targets, middle_labels, final_label)
        """
        self.logger.section("Loading All Data")

        # Features
        features = self.load_features()

        # Store feature order hash in config metadata
        feature_order_hash = compute_feature_order_hash(list(features.columns))
        if 'metadata' not in self.config:
            self.config['metadata'] = {}
        self.config['metadata']['feature_order_hash'] = feature_order_hash
        self.config['metadata']['feature_order_applied'] = 'canonical'
        self.config['metadata']['n_features'] = len(features.columns)

        # Targets
        continuous_targets = self.load_continuous_targets()
        middle_labels = self.load_middle_labels()
        final_label = self.load_final_label()

        self.logger.info(f"\nLoaded:")
        self.logger.info(f"  Features: {features.shape}")
        self.logger.info(f"  Continuous targets: {len(continuous_targets)}")
        self.logger.info(f"  Middle labels: {len(middle_labels)}")
        self.logger.info(f"  Final label: {'Yes' if final_label is not None else 'No'}")

        # 환자 제외 처리
        features, continuous_targets, middle_labels, final_label = self.exclude_patients(
            features, continuous_targets, middle_labels, final_label
        )

        return features, continuous_targets, middle_labels, final_label

    def load_features(self) -> pd.DataFrame:
        """
        피처 로드 (여러 parquet 조인 + 블랙리스트 필터링)

        Returns:
            피처 DataFrame
        """
        self.logger.info("Loading features from multiple sources...")

        features_config = self.config['data']['features']
        sources = features_config['sources']
        join_type = features_config['join']

        # 첫 번째 파일 로드
        first_source = sources[0]
        first_path = self.base_dir / first_source['path']

        if not first_path.exists():
            raise FileNotFoundError(f"Feature source not found: {first_path}")

        df = pd.read_parquet(first_path)
        self.logger.info(f"  Loaded {first_path.name}: {df.shape}")

        # 나머지 파일 조인
        for source in sources[1:]:
            source_path = self.base_dir / source['path']

            if not source_path.exists():
                self.logger.warning(f"  Skipping missing file: {source_path}")
                continue

            df_source = pd.read_parquet(source_path)
            self.logger.info(f"  Loaded {source_path.name}: {df_source.shape}")

            # 조인
            df = df.merge(df_source, on=self.id_key, how=join_type)

        self.logger.info(f"\nMerged shape: {df.shape}")

        # ID 컬럼 제거 (학습에 사용 안함)
        id_cols = [self.id_key]
        if 'participants_id' in df.columns:
            id_cols.append('participants_id')

        # row_hash 컬럼들 제거
        hash_cols = [col for col in df.columns if col.startswith('row_hash')]
        id_cols.extend(hash_cols)

        df = df.drop(columns=[col for col in id_cols if col in df.columns])

        # 블랙리스트/화이트리스트 적용
        df = self.apply_filtering(df)

        # 캐노니컬 순서 적용
        # XGBoost colsample_bytree 민감성 문제 해결을 위해
        # 모든 피처를 일관된 순서로 정렬
        df = apply_canonical_order(df, id_column=None, warn_unknown=False)
        self.logger.info(f"Applied canonical feature ordering")

        # 피처 순서 정보 로깅
        log_feature_order_info(df, id_column=None)

        self.logger.info(f"Final features shape: {df.shape}")

        return df

    def apply_filtering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        블랙리스트/화이트리스트 필터링 (정확한 컬럼명 매칭)

        Args:
            df: DataFrame

        Returns:
            필터링된 DataFrame
        """
        features_config = self.config['data']['features']
        blacklist = features_config.get('blacklist', [])
        whitelist = features_config.get('whitelist', [])

        original_cols = set(df.columns.tolist())

        # 화이트리스트 우선 (있으면 화이트리스트만 사용)
        if whitelist:
            self.logger.info("Applying whitelist (exact column names)...")
            # 존재하는 컬럼만 유지
            keep_cols = [col for col in whitelist if col in original_cols]
            missing_cols = [col for col in whitelist if col not in original_cols]

            if missing_cols:
                self.logger.warning(f"  Missing columns in whitelist: {missing_cols[:10]}{'...' if len(missing_cols) > 10 else ''}")

            df = df[keep_cols]
            self.logger.info(f"  Kept {len(keep_cols)} / {len(original_cols)} columns")
            return df

        # 블랙리스트 적용
        if blacklist:
            self.logger.info("Applying blacklist (exact column names)...")
            # 존재하는 컬럼만 제거
            drop_cols = [col for col in blacklist if col in original_cols]
            missing_cols = [col for col in blacklist if col not in original_cols]

            if missing_cols:
                self.logger.warning(f"  Missing columns in blacklist: {missing_cols[:10]}{'...' if len(missing_cols) > 10 else ''}")

            if drop_cols:
                df = df.drop(columns=drop_cols)
                self.logger.info(f"  Removed {len(drop_cols)} columns")

            self.logger.info(f"  Remaining: {len(df.columns)} columns")

        return df

    def load_continuous_targets(self) -> Dict[str, pd.Series]:
        """
        연속 타깃 로드

        Returns:
            {target_name: Series} 딕셔너리
        """
        self.logger.info("\nLoading continuous targets...")

        continuous_config = self.config['data']['targets']['continuous']
        targets = {}

        for target_name, target_config in continuous_config.items():
            target_path = self.base_dir / target_config['path']
            target_col = target_config['column']

            if not target_path.exists():
                raise FileNotFoundError(f"Continuous target not found: {target_path}")

            df = pd.read_parquet(target_path)

            if target_col not in df.columns:
                raise ValueError(f"Column '{target_col}' not found in {target_path.name}")

            targets[target_name] = df[target_col]
            self.logger.info(f"  {target_name}: {target_col} from {target_path.name}")

        return targets

    def load_middle_labels(self) -> Dict[str, pd.Series]:
        """
        Middle 이진 라벨 로드

        Returns:
            {label_name: Series} 딕셔너리
        """
        self.logger.info("\nLoading middle labels...")

        middle_config = self.config['data']['targets']['middle_labels']
        labels = {}

        for label_name, label_config in middle_config.items():
            label_path = self.base_dir / label_config['path']
            label_col = label_config['column']

            if not label_path.exists():
                raise FileNotFoundError(f"Middle label not found: {label_path}")

            df = pd.read_parquet(label_path)

            if label_col not in df.columns:
                raise ValueError(f"Column '{label_col}' not found in {label_path.name}")

            labels[label_name] = df[label_col]
            self.logger.info(f"  {label_name}: {label_col} from {label_path.name}")

        return labels

    def load_final_label(self) -> Optional[pd.Series]:
        """
        Final PF 라벨 로드 또는 계산

        Returns:
            Final label Series (enabled=False면 None)
        """
        target_config = self.config['data']['targets']
        target_type = target_config.get('type', 'hierarchical')
        final_config = target_config['final_label']

        # pf_direct/direct의 경우 final_label이 필수
        if target_type in ['pf_direct', 'direct']:
            if not final_config.get('enabled', False):
                raise ValueError(
                    f"{target_type} pipeline requires final_label.enabled=True"
                )

            # enabled=True인데 path/column도 없고 fallback도 없으면 에러
            has_file = bool(final_config.get('path') and final_config.get('column'))
            has_fallback = bool(final_config.get('fallback', {}).get('enabled'))

            if not has_file and not has_fallback:
                raise ValueError(
                    f"{target_type} pipeline requires either:\n"
                    f"  (1) final_label.path + column, OR\n"
                    f"  (2) final_label.fallback.enabled=True"
                )

        if not final_config.get('enabled', False):
            self.logger.info("\nFinal label: Disabled")
            return None

        self.logger.info(f"\nLoading final label (type={target_type})...")

        # 제공된 파일이 있으면 로드
        if final_config.get('path') and final_config.get('column'):
            label_path = self.base_dir / final_config['path']
            label_col = final_config['column']

            if label_path.exists():
                df = pd.read_parquet(label_path)

                if label_col in df.columns:
                    self.logger.info(f"  Loaded from file: {label_path.name}")
                    return df[label_col]

        # Fallback: 논리식 계산
        if final_config['fallback']['enabled']:
            self.logger.info("  Computing from logical combination...")
            middle_labels = self.load_middle_labels()
            final_label = self.compute_logical_combination(middle_labels, final_config['fallback'])
            return final_label

        return None

    def compute_logical_combination(
        self,
        middle_labels: Dict[str, pd.Series],
        fallback_config: Dict
    ) -> pd.Series:
        """
        논리식으로 final label 계산

        Args:
            middle_labels: Middle label 딕셔너리
            fallback_config: Fallback 설정

        Returns:
            Final label Series
        """
        rule = fallback_config['rule']
        inputs = fallback_config['inputs']

        self.logger.info(f"  Rule: {rule}")
        self.logger.info(f"  Inputs: {inputs}")

        # 입력 라벨들 가져오기
        label_arrays = []
        for key in inputs:
            if key not in middle_labels:
                raise ValueError(f"Middle label '{key}' not found for logical combination")
            label_arrays.append(middle_labels[key].values)

        # 논리 연산
        if rule == 'OR':
            result = np.any(label_arrays, axis=0).astype(int)
        elif rule == 'AND':
            result = np.all(label_arrays, axis=0).astype(int)
        elif rule == 'at_least':
            min_on = fallback_config['min_on']
            result = (np.sum(label_arrays, axis=0) >= min_on).astype(int)
            self.logger.info(f"  Min on: {min_on}")
        else:
            raise ValueError(f"Unknown rule: {rule}")

        # Series로 변환 (첫 번째 라벨의 인덱스 사용)
        final_label = pd.Series(result, index=middle_labels[inputs[0]].index, name='PF')

        # 분포 출력
        dist = final_label.value_counts()
        self.logger.info(f"  Distribution: {dist.to_dict()}")

        return final_label

    def get_config(self) -> Dict:
        """Config 반환"""
        return self.config

    def exclude_patients(
        self,
        features: pd.DataFrame,
        continuous_targets: Dict[str, pd.Series],
        middle_labels: Dict[str, pd.Series],
        final_label: Optional[pd.Series]
    ) -> Tuple[pd.DataFrame, Dict[str, pd.Series], Dict[str, pd.Series], Optional[pd.Series]]:
        """
        특정 환자 제외

        Args:
            features: 피처 DataFrame
            continuous_targets: 연속 타깃 딕셔너리
            middle_labels: Middle 라벨 딕셔너리
            final_label: Final 라벨 Series

        Returns:
            필터링된 (features, continuous_targets, middle_labels, final_label)
        """
        exclude_list = self.config.get('exclude_patients', [])

        if not exclude_list:
            self.logger.info("\nNo participants to exclude")
            return features, continuous_targets, middle_labels, final_label

        self.logger.info(f"\nExcluding participants: {exclude_list}")

        # 원본 파일에서 ID 로드 (features는 이미 ID 컬럼 제거됨)
        # 첫 번째 소스 파일에서 ID 가져오기
        first_source = self.config['data']['features']['sources'][0]
        first_path = self.base_dir / first_source['path']
        df_with_id = pd.read_parquet(first_path)

        # ID 컬럼이 있는지 확인
        if self.id_key not in df_with_id.columns:
            self.logger.warning(f"ID key '{self.id_key}' not found in source file. Cannot exclude participants.")
            return features, continuous_targets, middle_labels, final_label

        # 제외할 인덱스 찾기
        exclude_mask = df_with_id[self.id_key].isin(exclude_list)
        exclude_indices = df_with_id[exclude_mask].index

        if len(exclude_indices) == 0:
            self.logger.warning(f"No matching participants found in data: {exclude_list}")
            return features, continuous_targets, middle_labels, final_label

        # 실제 제외된 환자 번호
        excluded_patients = df_with_id.loc[exclude_indices, self.id_key].tolist()
        self.logger.info(f"  Found and excluding {len(excluded_patients)} participants: {excluded_patients}")

        # 인덱스 기준으로 제외
        valid_indices = features.index.difference(exclude_indices)

        # 필터링
        features = features.loc[valid_indices]

        continuous_targets = {
            name: target.loc[target.index.intersection(valid_indices)]
            for name, target in continuous_targets.items()
        }

        middle_labels = {
            name: label.loc[label.index.intersection(valid_indices)]
            for name, label in middle_labels.items()
        }

        if final_label is not None:
            final_label = final_label.loc[final_label.index.intersection(valid_indices)]

        self.logger.info(f"  Remaining samples: {len(features)}")

        # Config에 제외된 환자 정보 저장 (실험 스크립트에서 사용)
        self.config['_excluded_patients'] = {
            'count': len(excluded_patients),
            'list': excluded_patients
        }

        return features, continuous_targets, middle_labels, final_label

    def align_data(
        self,
        features: pd.DataFrame,
        continuous_targets: Dict[str, pd.Series],
        middle_labels: Dict[str, pd.Series],
        final_label: Optional[pd.Series]
    ) -> Tuple[pd.DataFrame, Dict[str, pd.Series], Dict[str, pd.Series], Optional[pd.Series]]:
        """
        모든 데이터를 인덱스 기준으로 정렬

        Args:
            features: 피처 DataFrame
            continuous_targets: 연속 타깃 딕셔너리
            middle_labels: Middle 라벨 딕셔너리
            final_label: Final 라벨 Series

        Returns:
            정렬된 (features, continuous_targets, middle_labels, final_label)
        """
        self.logger.info("\nAligning data by index...")

        # 모든 인덱스 수집
        all_indices = [features.index]

        for target in continuous_targets.values():
            all_indices.append(target.index)

        for label in middle_labels.values():
            all_indices.append(label.index)

        if final_label is not None:
            all_indices.append(final_label.index)

        # 공통 인덱스 찾기
        common_idx = all_indices[0]
        for idx in all_indices[1:]:
            common_idx = common_idx.intersection(idx)

        self.logger.info(f"  Original samples: {len(features)}")
        self.logger.info(f"  Common samples: {len(common_idx)}")

        # 정렬
        features = features.loc[common_idx]

        continuous_targets = {
            name: target.loc[common_idx]
            for name, target in continuous_targets.items()
        }

        middle_labels = {
            name: label.loc[common_idx]
            for name, label in middle_labels.items()
        }

        if final_label is not None:
            final_label = final_label.loc[common_idx]

        return features, continuous_targets, middle_labels, final_label

