from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import torch

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import load_config, parse_config_arg, resolve_path
from src.metrics import (
    is_valid_chinese_condition,
    is_valid_qiyan_jueju,
    satisfies_acrostic_condition,
    satisfies_continue_condition,
)
from src.model_gru import GRULanguageModel
from src.utils import ensure_parent, get_device, is_chinese_char, load_json, save_json
from src.vocab import CharVocab

CHINESE_RE = re.compile(r"^[\u4e00-\u9fff]$")


def sample_next_token(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None) -> int:
    logits = logits.float() / max(float(temperature), 1e-6)
    if top_k is not None and top_k > 0:
        values, indices = torch.topk(logits, min(top_k, logits.numel()))
        probs = torch.softmax(values, dim=-1)
        return indices[torch.multinomial(probs, 1).item()].item()
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()


def _mask_to_chinese_tokens(logits: torch.Tensor, vocab: CharVocab) -> torch.Tensor:
    masked = torch.full_like(logits, -float("inf"))
    for token_id, token in enumerate(vocab.id_to_token):
        if is_chinese_char(token):
            masked[token_id] = logits[token_id]
    return masked


def _condition_ids(condition: str, vocab: CharVocab) -> list[int]:
    return [vocab.token_id(ch) for ch in condition]


@torch.no_grad()
def _sample_chinese_char(
    model: GRULanguageModel,
    vocab: CharVocab,
    device: torch.device,
    ids: list[int],
    temperature: float,
    top_k: int | None,
) -> tuple[str, int]:
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    logits = _mask_to_chinese_tokens(model(input_ids)[0, -1], vocab)
    next_id = sample_next_token(logits, temperature, top_k)
    return vocab.id_to_token[next_id], next_id


def format_poem(chars: list[str]) -> list[str]:
    chars = chars[:28]
    return ["".join(chars[i : i + 7]) for i in range(0, 28, 7)]


def build_model_from_checkpoint(checkpoint: dict, vocab: CharVocab, device: torch.device) -> GRULanguageModel:
    model_cfg = checkpoint["config"]["model"]
    model = GRULanguageModel(len(vocab), model_cfg["embedding_dim"], model_cfg["hidden_dim"], model_cfg["num_layers"], model_cfg["dropout"], vocab.pad_id)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def generate_one(model: GRULanguageModel, vocab: CharVocab, device: torch.device, max_chars: int = 28, temperature: float = 1.0, top_k: int | None = 20) -> list[str]:
    ids = [vocab.bos_id]
    chars: list[str] = []
    blocked = {vocab.pad_id, vocab.bos_id, vocab.unk_id}
    for _ in range(max_chars * 8):
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(input_ids)[0, -1].clone()
        for token_id in blocked:
            logits[token_id] = -float("inf")
        next_id = sample_next_token(logits, temperature, top_k)
        ids.append(next_id)
        if next_id == vocab.eos_id:
            continue
        token = vocab.id_to_token[next_id]
        if CHINESE_RE.fullmatch(token):
            chars.append(token)
            if len(chars) >= max_chars:
                break
    if len(chars) < max_chars:
        chinese_vocab = [t for t in vocab.id_to_token if CHINESE_RE.fullmatch(t)]
        chars.extend(chinese_vocab[: max_chars - len(chars)])
    return format_poem(chars)


@torch.no_grad()
def generate_continue(
    model: GRULanguageModel,
    vocab: CharVocab,
    device: torch.device,
    first_line: str,
    temperature: float = 1.0,
    top_k: int | None = 20,
) -> list[str]:
    if not is_valid_chinese_condition(first_line, 7):
        raise ValueError("continue mode requires condition to be exactly 7 Chinese characters.")

    ids = [vocab.bos_id] + _condition_ids(first_line, vocab) + [vocab.sep_id]
    lines = [first_line]
    for line_index in range(1, 4):
        chars: list[str] = []
        for _ in range(7):
            token, token_id = _sample_chinese_char(model, vocab, device, ids, temperature, top_k)
            chars.append(token)
            ids.append(token_id)
        lines.append("".join(chars))
        if line_index != 3:
            ids.append(vocab.sep_id)
    return lines


@torch.no_grad()
def generate_acrostic(
    model: GRULanguageModel,
    vocab: CharVocab,
    device: torch.device,
    heads: str,
    temperature: float = 1.0,
    top_k: int | None = 20,
) -> list[str]:
    if not is_valid_chinese_condition(heads, 4):
        raise ValueError("acrostic mode requires condition to be exactly 4 Chinese characters.")

    ids = [vocab.bos_id]
    lines: list[str] = []
    for line_index, head in enumerate(heads):
        chars = [head]
        ids.append(vocab.token_id(head))
        for _ in range(6):
            token, token_id = _sample_chinese_char(model, vocab, device, ids, temperature, top_k)
            chars.append(token)
            ids.append(token_id)
        lines.append("".join(chars))
        if line_index != 3:
            ids.append(vocab.sep_id)
    return lines


def load_model_and_vocab(checkpoint_path: str | Path, vocab_path: str | Path, device_name: str):
    device = get_device(device_name)
    vocab = CharVocab.from_dict(load_json(resolve_path(vocab_path)))
    checkpoint = torch.load(resolve_path(checkpoint_path), map_location=device)
    return build_model_from_checkpoint(checkpoint, vocab, device), vocab, device


def generate_by_mode(
    model: GRULanguageModel,
    vocab: CharVocab,
    device: torch.device,
    cfg: dict[str, Any],
) -> list[str]:
    mode = cfg.get("mode", "free")
    temperature = cfg.get("temperature", 1.0)
    top_k = cfg.get("top_k", 20)
    condition = cfg.get("condition", "")
    if mode == "continue":
        return generate_continue(model, vocab, device, condition, temperature, top_k)
    if mode == "acrostic":
        return generate_acrostic(model, vocab, device, condition, temperature, top_k)
    return generate_one(model, vocab, device, cfg.get("max_chars", 28), temperature, top_k)


def _condition_satisfied(mode: str, poem: list[str], condition: str) -> bool:
    if mode == "continue":
        return satisfies_continue_condition(poem, condition)
    if mode == "acrostic":
        return satisfies_acrostic_condition(poem, condition)
    return is_valid_qiyan_jueju(poem)


def _sample_record(index: int, cfg: dict[str, Any], poem: list[str]) -> dict[str, Any]:
    mode = cfg.get("mode", "free")
    condition = cfg.get("condition", "")
    return {
        "index": index,
        "mode": mode,
        "condition": condition,
        "poem": poem,
        "format_valid": is_valid_qiyan_jueju(poem),
        "condition_satisfied": _condition_satisfied(mode, poem, condition),
        "temperature": cfg.get("temperature", 1.0),
        "top_k": cfg.get("top_k", 20),
    }


def save_sample_records(records: list[dict[str, Any]], txt_path: str | Path, json_path: str | Path | None = None) -> None:
    txt_path = resolve_path(txt_path)
    ensure_parent(txt_path)
    with txt_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(f"#{record['index']}\n")
            f.write(f"mode: {record['mode']}\n")
            f.write(f"condition: {record['condition']}\n")
            f.write(f"temperature: {record['temperature']}\n")
            f.write(f"top_k: {record['top_k']}\n")
            f.write(f"format_valid: {record['format_valid']}\n")
            f.write(f"condition_satisfied: {record['condition_satisfied']}\n")
            f.write("\n".join(record["poem"]))
            f.write("\n\n")
    if json_path is not None:
        save_json(records, resolve_path(json_path))


def main() -> None:
    args = parse_config_arg("configs/generate_gru.json")
    cfg = load_config(args.config)
    model, vocab, device = load_model_and_vocab(cfg["checkpoint_path"], cfg["vocab_path"], cfg["device"])
    records = [_sample_record(i, cfg, generate_by_mode(model, vocab, device, cfg)) for i in range(1, cfg["num_samples"] + 1)]
    output_txt_path = cfg.get("output_txt_path", cfg.get("output_path"))
    output_json_path = cfg.get("output_json_path")
    save_sample_records(records, output_txt_path, output_json_path)
    print(f"Saved {len(records)} samples to {resolve_path(output_txt_path)}")
    if output_json_path:
        print(f"Saved JSON records to {resolve_path(output_json_path)}")


if __name__ == "__main__":
    main()
