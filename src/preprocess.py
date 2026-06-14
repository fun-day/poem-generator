from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import load_config, parse_config_arg, resolve_path
from src.utils import read_text_auto, save_json, set_seed
from src.vocab import build_vocab

CHINESE_RE = re.compile(r"[\u4e00-\u9fff]+")
SPLIT_RE = re.compile(r"[，。！？；、,.!?;\s]+")


def clean_sentence(text: str) -> str:
    """从原始句子片段中只保留中文字符。"""
    return "".join(CHINESE_RE.findall(text))


def extract_sentences_from_obj(obj: Any) -> list[str]:
    """递归解析常见诗歌 JSON 字段，并收集清洗后的句子片段。"""
    sentences: list[str] = []
    if isinstance(obj, dict):
        for key in ("paragraphs", "content", "poem", "text", "sentences"):
            if key in obj:
                sentences.extend(extract_sentences_from_obj(obj[key]))
    elif isinstance(obj, list):
        for item in obj:
            sentences.extend(extract_sentences_from_obj(item))
    elif isinstance(obj, str):
        for part in SPLIT_RE.split(obj):
            sent = clean_sentence(part)
            if sent:
                sentences.append(sent)
    return sentences


def split_sentences(text: str) -> list[str]:
    """按标点和空白切分原始文本，并保留非空中文句子。"""
    sentences: list[str] = []
    for part in SPLIT_RE.split(text.strip()):
        sent = clean_sentence(part)
        if sent:
            sentences.append(sent)
    return sentences


def sentences_to_qiyan_jueju(sentences: list[str]) -> list[str] | None:
    """只有恰好四句且每句七个中文字符时，才返回一首七言绝句。"""
    if len(sentences) == 4 and all(len(line) == 7 for line in sentences):
        return sentences
    return None


def extract_poems_from_obj(obj: Any) -> list[list[str]]:
    """从嵌套的 JSON、列表或字符串中提取七言绝句。"""
    poems: list[list[str]] = []
    if isinstance(obj, dict):
        for key in ("paragraphs", "content", "poem", "text", "sentences"):
            if key not in obj:
                continue
            value = obj[key]
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                poem = sentences_to_qiyan_jueju([clean_sentence(item) for item in value])
                if poem:
                    poems.append(poem)
            elif isinstance(value, str):
                poem = sentences_to_qiyan_jueju(split_sentences(value))
                if poem:
                    poems.append(poem)
            else:
                poems.extend(extract_poems_from_obj(value))
    elif isinstance(obj, list):
        for item in obj:
            poems.extend(extract_poems_from_obj(item))
    elif isinstance(obj, str):
        poem = sentences_to_qiyan_jueju(split_sentences(obj))
        if poem:
            poems.append(poem)
    return poems


def try_parse_json_text(text: str) -> list[list[str]]:
    """同时尝试整文件 JSON 和 JSON Lines 解析，以兼容不同原始数据格式。"""
    poems: list[list[str]] = []
    try:
        obj = json.loads(text)
        poems.extend(extract_poems_from_obj(obj))
    except json.JSONDecodeError:
        pass

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        poems.extend(extract_poems_from_obj(obj))
    return poems


def extract_text_poems(text: str) -> list[list[str]]:
    """从普通文本中提取诗歌，假设每行可能包含一首完整诗。"""
    poems: list[list[str]] = []
    for raw_line in text.splitlines():
        if not CHINESE_RE.search(raw_line):
            continue
        poem = sentences_to_qiyan_jueju(split_sentences(raw_line))
        if poem:
            poems.append(poem)
    return poems


def group_qiyan(sentences: list[str]) -> list[list[str]]:
    """将连续的七字句按四句一组组合为候选七言绝句。"""
    candidates: list[list[str]] = []
    clean = [s for s in sentences if len(s) == 7]
    for i in range(0, len(clean) - 3, 4):
        poem = clean[i : i + 4]
        if all(len(line) == 7 for line in poem):
            candidates.append(poem)
    return candidates


def deduplicate(poems: list[list[str]]) -> list[list[str]]:
    """去除重复诗歌，同时保留首次出现的顺序。"""
    seen: set[tuple[str, ...]] = set()
    result: list[list[str]] = []
    for poem in poems:
        key = tuple(poem)
        if key not in seen:
            seen.add(key)
            result.append(poem)
    return result


def split_data(poems: list[list[str]], train_ratio: float, valid_ratio: float, seed: int) -> tuple[list, list, list]:
    """用固定随机种子打乱一次，并划分训练集、验证集和测试集。"""
    rng = random.Random(seed)
    poems = list(poems)
    rng.shuffle(poems)
    n = len(poems)
    train_end = int(n * train_ratio)
    valid_end = train_end + int(n * valid_ratio)
    return poems[:train_end], poems[train_end:valid_end], poems[valid_end:]


def main() -> None:
    args = parse_config_arg("configs/preprocess.json")
    cfg = load_config(args.config)
    set_seed(int(cfg["random_seed"]))

    raw_path = resolve_path(cfg["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data not found: {raw_path}. Please put chinese_poem.txt here first.")

    text = read_text_auto(raw_path)
    # 优先按结构化数据解析，再回退到普通文本行解析。
    poems = try_parse_json_text(text)
    poems.extend(extract_text_poems(text))
    poems = deduplicate(poems)
    if not poems:
        raise ValueError("No valid seven-character quatrains found. Please check raw data format.")

    train, valid, test = split_data(poems, cfg["train_ratio"], cfg["valid_ratio"], cfg["random_seed"])
    vocab = build_vocab(train, min_freq=int(cfg["min_freq"]))

    save_json(poems, resolve_path(cfg["qiyan_path"]))
    save_json(train, resolve_path(cfg["train_path"]))
    save_json(valid, resolve_path(cfg["valid_path"]))
    save_json(test, resolve_path(cfg["test_path"]))
    save_json(vocab.to_dict(), resolve_path(cfg["vocab_path"]))
    save_json(
        {
            "num_total": len(poems),
            "num_train": len(train),
            "num_valid": len(valid),
            "num_test": len(test),
            "vocab_size": len(vocab),
            "raw_path": str(Path(cfg["raw_path"])),
        },
        resolve_path(cfg["meta_path"]),
    )
    print(f"Saved {len(poems)} poems. Train/valid/test = {len(train)}/{len(valid)}/{len(test)}")


if __name__ == "__main__":
    main()
