from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

CHINESE_CHAR_PATTERN = re.compile(r"^[\u4e00-\u9fff]$")


def ensure_parent(path: str | Path) -> None:
    """写文件前确保父目录已经存在。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: str | Path) -> None:
    """确保目录存在，不存在则创建。"""
    Path(path).mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def set_seed(seed: int) -> None:
    """固定 Python、NumPy 和 PyTorch 的随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    """将配置中的设备名称转为 torch.device，auto 会优先选择 CUDA。"""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_ppl(loss: float) -> float:
    """计算困惑度，并截断过大的 loss 以避免指数溢出。"""
    return float(math.exp(min(float(loss), 20.0)))


def is_chinese_char(text: str) -> bool:
    return bool(CHINESE_CHAR_PATTERN.fullmatch(text or ""))


def read_text_auto(path: str | Path) -> str:
    """用多种常见中文编码尝试读取原始诗歌文本。"""
    data = Path(path).read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8", errors="ignore")
