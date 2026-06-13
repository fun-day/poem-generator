from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .utils import load_json


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root() / path


def load_config(path: str | Path) -> dict[str, Any]:
    return load_json(resolve_path(path))


def parse_config_arg(default: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=default, help="Path to JSON config.")
    return parser.parse_args()
