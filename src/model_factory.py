from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.config import resolve_path
from src.model_gru import GRULanguageModel
from src.model_lstm import LSTMLanguageModel
from src.model_transformer import TransformerLanguageModel
from src.utils import get_device, load_json
from src.vocab import CharVocab


def infer_model_type(config: dict[str, Any], checkpoint_path: str | Path | None = None) -> str:
    """根据配置或 checkpoint 路径推断模型类型。"""
    model_type = config.get("model_type")
    if model_type:
        return str(model_type).lower()
    name = str(config.get("experiment_name", "")).lower()
    path = str(checkpoint_path or "").lower()
    text = f"{name} {path}"
    if "transformer" in text:
        return "transformer"
    if "lstm" in text:
        return "lstm"
    return "gru"


def build_model(model_type: str, model_cfg: dict[str, Any], vocab: CharVocab) -> torch.nn.Module:
    """按照模型类型和配置构建对应的神经网络。"""
    model_type = model_type.lower()
    if model_type == "gru":
        return GRULanguageModel(
            len(vocab),
            int(model_cfg["embedding_dim"]),
            int(model_cfg["hidden_dim"]),
            int(model_cfg["num_layers"]),
            float(model_cfg["dropout"]),
            vocab.pad_id,
        )
    if model_type == "lstm":
        return LSTMLanguageModel(
            len(vocab),
            int(model_cfg["embedding_dim"]),
            int(model_cfg["hidden_dim"]),
            int(model_cfg["num_layers"]),
            float(model_cfg["dropout"]),
            vocab.pad_id,
        )
    if model_type == "transformer":
        return TransformerLanguageModel(
            len(vocab),
            int(model_cfg["d_model"]),
            int(model_cfg["num_heads"]),
            int(model_cfg["num_layers"]),
            int(model_cfg["dim_feedforward"]),
            float(model_cfg["dropout"]),
            vocab.pad_id,
            int(model_cfg.get("max_seq_len", 128)),
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def load_checkpoint_model(checkpoint_path: str | Path, vocab_path: str | Path, device_name: str):
    """统一加载 checkpoint、词表、模型权重和推理设备。"""
    device = get_device(device_name)
    vocab = CharVocab.from_dict(load_json(resolve_path(vocab_path)))
    checkpoint = torch.load(resolve_path(checkpoint_path), map_location=device)
    cfg = checkpoint["config"]
    model_type = infer_model_type(cfg, checkpoint_path)
    model = build_model(model_type, cfg["model"], vocab)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, vocab, device, model_type, checkpoint
