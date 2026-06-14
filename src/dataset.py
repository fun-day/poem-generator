from __future__ import annotations

from typing import Sequence

import torch
from torch.utils.data import Dataset

from .vocab import CharVocab


class PoemDataset(Dataset):
    """面向“预测下一个 token”任务的古诗数据集。"""

    def __init__(self, poems: list[list[str]], vocab: CharVocab):
        self.examples = [vocab.encode_poem(poem) for poem in poems]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        # 语言模型训练目标是将同一序列整体左移一位，预测下一个 token。
        ids = self.examples[index]
        return torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(ids[1:], dtype=torch.long)


def collate_batch(batch: Sequence[tuple[torch.Tensor, torch.Tensor]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """将不同长度的编码诗歌 padding 成同一个 batch。"""
    inputs, targets = zip(*batch)
    max_len = max(x.numel() for x in inputs)
    input_batch = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    target_batch = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    for i, (x, y) in enumerate(zip(inputs, targets)):
        input_batch[i, : x.numel()] = x
        target_batch[i, : y.numel()] = y
    return input_batch, target_batch
