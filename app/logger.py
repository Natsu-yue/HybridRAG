"""统一日志。"""
from __future__ import annotations

import logging
import sys

from .config import get_settings

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        level = getattr(logging, get_settings().log_level.upper(), logging.INFO)
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s",
            datefmt="%H:%M:%S",
            stream=sys.stdout,
            force=True,
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        # jieba 在模块导入时会把自己的 logger 重设为 DEBUG，
        # 必须在它导入之后设置级别，否则每次分词都会刷字典构建日志。
        try:
            import jieba

            jieba.setLogLevel(logging.WARNING)
        except Exception:
            logging.getLogger("jieba").setLevel(logging.WARNING)
        _CONFIGURED = True
    return logging.getLogger(name)
