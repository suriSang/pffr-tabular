"""
간단한 로깅 유틸리티
파일 및 콘솔 로깅 지원
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


class SimpleLogger:
    """간단한 로거 클래스"""

    def __init__(self, name: str, log_dir: Optional[Path] = None, level: int = logging.INFO):
        """
        Args:
            name: 로거 이름
            log_dir: 로그 파일 저장 디렉토리 (None이면 파일 저장 안 함)
            level: 로깅 레벨
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.propagate = False  # 중복 방지

        # 기존 핸들러 제거
        if self.logger.hasHandlers():
            self.logger.handlers.clear()

        # 포맷터
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # 콘솔 핸들러
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # 파일 핸들러 (옵션)
        if log_dir is not None:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = log_dir / f"{name}_{timestamp}.log"

            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

            self.log_file = log_file
        else:
            self.log_file = None

    def info(self, message: str):
        """정보 로깅"""
        self.logger.info(message)

    def warning(self, message: str):
        """경고 로깅"""
        self.logger.warning(message)

    def error(self, message: str):
        """에러 로깅"""
        self.logger.error(message)

    def debug(self, message: str):
        """디버그 로깅"""
        self.logger.debug(message)

    def section(self, title: str, width: int = 80):
        """섹션 헤더 출력"""
        self.logger.info("=" * width)
        self.logger.info(title.center(width))
        self.logger.info("=" * width)


def get_logger(name: str, log_dir: Optional[Path] = None, level: int = logging.INFO) -> SimpleLogger:
    """
    로거 생성 헬퍼 함수

    Args:
        name: 로거 이름
        log_dir: 로그 디렉토리
        level: 로깅 레벨

    Returns:
        SimpleLogger 인스턴스
    """
    return SimpleLogger(name, log_dir, level)

