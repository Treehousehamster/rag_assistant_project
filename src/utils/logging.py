"""
最小日志工具：各模块统一用 get_logger(__name__)，便于看到步骤和失败信息。
不做复杂兜底，出错时清晰打印，方便排查。
"""

from __future__ import annotations

import logging
import sys
from typing import Optional, TextIO


def get_logger(
    name: str,
    level: int = logging.INFO,
    stream: Optional[TextIO] = None,
) -> logging.Logger:
    """
    获取一个按模块命名的 logger，默认输出到控制台。

    name: 一般传 __name__，例如 "src.data_loader"
    level: 默认 INFO；调试时可改为 logging.DEBUG
    stream: 默认 sys.stderr；一般不传
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    h = logging.StreamHandler(stream or sys.stderr)
    h.setLevel(level)
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    h.setFormatter(fmt)
    logger.addHandler(h)
    return logger
