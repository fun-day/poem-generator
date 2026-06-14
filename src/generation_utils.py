from __future__ import annotations

from typing import Any

import torch

from src.metrics import is_valid_chinese_condition
from src.utils import is_chinese_char
from src.vocab import CharVocab


def sample_token(
    logits: torch.Tensor,
    strategy: str = "sample",
    temperature: float = 1.0,
    top_k: int | None = 20,
    top_p: float | None = None,
) -> int:
    """根据 greedy、temperature、top-k 或 top-p 策略从 logits 中采样一个 token。"""
    strategy = strategy.lower()
    if strategy == "greedy":
        return int(torch.argmax(logits).item())
    logits = logits.float() / max(float(temperature), 1e-6)
    if top_k is not None and top_k > 0:
        values, indices = torch.topk(logits, min(int(top_k), logits.numel()))
        probs = torch.softmax(values, dim=-1)
        return int(indices[torch.multinomial(probs, 1).item()].item())
    if top_p is not None and 0 < float(top_p) < 1:
        # 核采样保留累计概率达到 p 的最小高概率候选集合。
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        keep_mask = cumulative_probs <= float(top_p)
        keep_mask[1:] = keep_mask[:-1].clone()
        keep_mask[0] = True
        values = sorted_logits[keep_mask]
        indices = sorted_indices[keep_mask]
        probs = torch.softmax(values, dim=-1)
        return int(indices[torch.multinomial(probs, 1).item()].item())
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1).item())


def mask_logits(logits: torch.Tensor, vocab: CharVocab, chinese_only: bool = True, block_special: bool = True) -> torch.Tensor:
    """采样前屏蔽非法 logits，用于强制只生成中文字符。"""
    masked = logits.clone()
    if block_special:
        for token_id in (vocab.pad_id, vocab.bos_id, vocab.unk_id):
            masked[token_id] = -float("inf")
    if chinese_only:
        chinese_masked = torch.full_like(masked, -float("inf"))
        for token_id, token in enumerate(vocab.id_to_token):
            if is_chinese_char(token):
                chinese_masked[token_id] = masked[token_id]
        return chinese_masked
    return masked


@torch.no_grad()
def next_token(
    model: torch.nn.Module,
    vocab: CharVocab,
    device: torch.device,
    ids: list[int],
    strategy: str = "sample",
    temperature: float = 1.0,
    top_k: int | None = 20,
    top_p: float | None = None,
    chinese_only: bool = True,
    block_special: bool = True,
) -> tuple[str, int]:
    """基于当前前缀运行模型，并采样下一个 token。"""
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(input_ids)[0, -1]
    logits = mask_logits(logits, vocab, chinese_only=chinese_only, block_special=block_special)
    token_id = sample_token(logits, strategy=strategy, temperature=temperature, top_k=top_k, top_p=top_p)
    return vocab.id_to_token[token_id], token_id


def format_tokens(tokens: list[str], line_len: int = 7, num_lines: int = 4) -> list[str]:
    """将一维 token 列表整理成固定长度的诗句。"""
    needed = line_len * num_lines
    tokens = tokens[:needed]
    return ["".join(tokens[i : i + line_len]) for i in range(0, needed, line_len)]


@torch.no_grad()
def generate_free(
    model: torch.nn.Module,
    vocab: CharVocab,
    device: torch.device,
    temperature: float = 1.0,
    top_k: int | None = 20,
    top_p: float | None = None,
    strategy: str = "sample",
    chinese_only: bool = True,
    force_length: bool = True,
    block_special: bool = True,
    max_chars: int = 28,
) -> list[str]:
    """生成无条件四句诗，可选择是否强制总长度。"""
    ids = [vocab.bos_id]
    tokens: list[str] = []
    max_steps = max_chars if force_length else max_chars * 4
    for _ in range(max_steps):
        token, token_id = next_token(model, vocab, device, ids, strategy, temperature, top_k, top_p, chinese_only, block_special)
        ids.append(token_id)
        if not force_length and token_id == vocab.eos_id:
            break
        tokens.append(token)
        if force_length and len(tokens) >= max_chars:
            break
    return format_tokens(tokens)


@torch.no_grad()
def generate_continue(
    model: torch.nn.Module,
    vocab: CharVocab,
    device: torch.device,
    first_line: str,
    temperature: float = 1.0,
    top_k: int | None = 20,
    top_p: float | None = None,
    strategy: str = "sample",
    chinese_only: bool = True,
    force_condition: bool = True,
    force_length: bool = True,
    block_special: bool = True,
) -> list[str]:
    """生成首句由用户固定的续写诗。"""
    if force_condition and not is_valid_chinese_condition(first_line, 7):
        raise ValueError("continue mode requires condition to be exactly 7 Chinese characters.")
    ids = [vocab.bos_id]
    lines: list[str] = []
    if force_condition:
        ids.extend(vocab.token_id(ch) for ch in first_line)
        ids.append(vocab.sep_id)
        lines.append(first_line)
        start_line = 1
    else:
        start_line = 0
    for line_index in range(start_line, 4):
        tokens: list[str] = []
        for _ in range(7 if force_length else 28):
            token, token_id = next_token(model, vocab, device, ids, strategy, temperature, top_k, top_p, chinese_only, block_special)
            ids.append(token_id)
            if not force_length and token_id == vocab.eos_id:
                break
            tokens.append(token)
            if len(tokens) >= 7:
                break
        lines.append("".join(tokens))
        if line_index != 3:
            ids.append(vocab.sep_id)
    return lines[:4]


@torch.no_grad()
def generate_acrostic(
    model: torch.nn.Module,
    vocab: CharVocab,
    device: torch.device,
    heads: str,
    temperature: float = 1.0,
    top_k: int | None = 20,
    top_p: float | None = None,
    strategy: str = "sample",
    chinese_only: bool = True,
    force_condition: bool = True,
    force_length: bool = True,
    block_special: bool = True,
) -> list[str]:
    """生成四句句首字由用户固定的藏头诗。"""
    if force_condition and not is_valid_chinese_condition(heads, 4):
        raise ValueError("acrostic mode requires condition to be exactly 4 Chinese characters.")
    ids = [vocab.bos_id]
    lines: list[str] = []
    for line_index in range(4):
        tokens: list[str] = []
        if force_condition:
            head = heads[line_index]
            tokens.append(head)
            ids.append(vocab.token_id(head))
        for _ in range(6 if force_condition and force_length else 7):
            token, token_id = next_token(model, vocab, device, ids, strategy, temperature, top_k, top_p, chinese_only, block_special)
            ids.append(token_id)
            if not force_length and token_id == vocab.eos_id:
                break
            tokens.append(token)
            if len(tokens) >= 7:
                break
        lines.append("".join(tokens))
        if line_index != 3:
            ids.append(vocab.sep_id)
    return lines


def generate_by_mode(model, vocab, device, mode: str, condition: str = "", **kwargs: Any) -> list[str]:
    """根据前端或实验配置中的模式名称分发到对应生成函数。"""
    if mode == "continue":
        return generate_continue(model, vocab, device, condition, **kwargs)
    if mode == "acrostic":
        return generate_acrostic(model, vocab, device, condition, **kwargs)
    return generate_free(model, vocab, device, **kwargs)
