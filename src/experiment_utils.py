from __future__ import annotations

import csv
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import resolve_path
from src.dataset import PoemDataset, collate_batch
from src.generation_utils import generate_acrostic, generate_continue, generate_free
from src.metrics import (
    bigram_repetition_rate,
    check_acrostic_condition,
    check_continue_condition,
    format_compliance_rate,
    unique_char_ratio,
)
from src.utils import ensure_parent, load_json, safe_ppl, save_json


@torch.no_grad()
def evaluate_loss(model, poems: list[list[str]], vocab, device: torch.device, batch_size: int = 128) -> float:
    """在指定数据集上评估 next-token 平均交叉熵。"""
    loader = DataLoader(PoemDataset(poems, vocab), batch_size=batch_size, shuffle=False, collate_fn=partial(collate_batch, pad_id=vocab.pad_id))
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for inputs, targets in tqdm(loader, desc="test", leave=True):
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        tokens = (targets != vocab.pad_id).sum().item()
        total_loss += loss.item() * tokens
        total_tokens += tokens
    return total_loss / max(total_tokens, 1)


def write_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    """写出实验结果 CSV，并保留所有结果行中出现过的字段。"""
    path = resolve_path(path)
    ensure_parent(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_generation_suite(
    model,
    vocab,
    device,
    num_samples: int,
    temperature: float,
    top_k: int | None,
    continue_condition: str,
    acrostic_condition: str,
    strategy: str = "sample",
    progress_prefix: str = "",
) -> tuple[dict[str, float], dict[str, Any]]:
    """生成无条件、首句续写和藏头诗样例，并汇总自动评测指标。"""
    prefix = f"{progress_prefix} " if progress_prefix else ""
    free_poems = [
        generate_free(model, vocab, device, temperature=temperature, top_k=top_k, strategy=strategy)
        for _ in tqdm(range(num_samples), desc=f"{prefix}free", leave=True)
    ]
    continue_poems = [
        generate_continue(model, vocab, device, continue_condition, temperature=temperature, top_k=top_k, strategy=strategy)
        for _ in tqdm(range(num_samples), desc=f"{prefix}continue", leave=True)
    ]
    acrostic_poems = [
        generate_acrostic(model, vocab, device, acrostic_condition, temperature=temperature, top_k=top_k, strategy=strategy)
        for _ in tqdm(range(num_samples), desc=f"{prefix}acrostic", leave=True)
    ]
    format_rate, _ = format_compliance_rate(free_poems)
    metrics = {
        "format_compliance_rate": format_rate,
        "continue_success_rate": sum(check_continue_condition(p, continue_condition) for p in continue_poems) / max(num_samples, 1),
        "acrostic_success_rate": sum(check_acrostic_condition(p, acrostic_condition) for p in acrostic_poems) / max(num_samples, 1),
        "repetition_rate": sum(bigram_repetition_rate(p) for p in free_poems) / max(num_samples, 1),
        "unique_char_ratio": sum(unique_char_ratio(p) for p in free_poems) / max(num_samples, 1),
    }
    samples = {"free": free_poems[:10], "continue": continue_poems[:10], "acrostic": acrostic_poems[:10]}
    return metrics, samples


def load_poems(path: str | Path) -> list[list[str]]:
    return load_json(resolve_path(path))


def save_samples(obj: Any, path: str | Path) -> None:
    save_json(obj, resolve_path(path))
