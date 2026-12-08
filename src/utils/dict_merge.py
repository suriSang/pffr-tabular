"""
Dictionary Merge Utilities
중첩된 딕셔너리 병합 유틸리티
"""

from copy import deepcopy
from typing import Any, Dict, Mapping, MutableMapping


def deep_update(
    base: MutableMapping[str, Any],
    updates: Mapping[str, Any],
    inplace: bool = True
) -> MutableMapping[str, Any]:
    """
    중첩된 dict에 대해 재귀적으로 update 수행

    Args:
        base: 기본 딕셔너리
        updates: 업데이트할 딕셔너리
        inplace: True면 base를 직접 수정, False면 복사본 생성

    Returns:
        업데이트된 딕셔너리 (inplace=True면 base와 동일 객체)

    Example:
        >>> base = {"a": {"b": 1, "c": 2}, "d": 3}
        >>> updates = {"a": {"b": 10, "e": 4}, "f": 5}
        >>> deep_update(base, updates, inplace=False)
        {'a': {'b': 10, 'c': 2, 'e': 4}, 'd': 3, 'f': 5}
    """
    if not inplace:
        base = deepcopy(base)

    for key, value in updates.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            # 재귀적으로 merge
            deep_update(base[key], value, inplace=True)
        else:
            # 값 덮어쓰기 (dict가 아니면 deepcopy)
            base[key] = deepcopy(value)

    return base


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """
    여러 config 딕셔너리를 순서대로 deep merge

    Args:
        *configs: 병합할 config 딕셔너리들 (나중 것이 우선순위 높음)

    Returns:
        병합된 config 딕셔너리

    Example:
        >>> base = {"a": 1, "b": {"c": 2}}
        >>> override = {"b": {"d": 3}, "e": 4}
        >>> merge_configs(base, override)
        {'a': 1, 'b': {'c': 2, 'd': 3}, 'e': 4}
    """
    result = {}
    for config in configs:
        deep_update(result, config, inplace=True)
    return result

