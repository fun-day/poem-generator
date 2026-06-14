from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .utils import load_json


def project_root() -> Path:
    """根据当前源码文件位置返回项目根目录。"""
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    """将配置中的相对路径解析为项目根目录下的绝对路径。"""
    path = Path(path)
    return path if path.is_absolute() else project_root() / path


def load_config(path: str | Path) -> dict[str, Any]:
    """读取 JSON 配置文件，支持项目根目录相对路径。"""
    return load_json(resolve_path(path))


def parse_config_arg(default: str) -> argparse.Namespace:
    """解析所有可运行脚本通用的 --config 参数。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=default, help="Path to JSON config.")
    return parser.parse_args()
