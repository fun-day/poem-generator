from __future__ import annotations

import torch
from torch import nn


class LSTMLanguageModel(nn.Module):
    """基于 LSTM 的字符级自回归语言模型。"""

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, num_layers: int, dropout: float, pad_id: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        # 返回每个时间步的 logits，供交叉熵逐 token 预测下一个字符。
        x = self.embedding(input_ids)
        output, _ = self.lstm(x)
        return self.fc(self.dropout(output))
