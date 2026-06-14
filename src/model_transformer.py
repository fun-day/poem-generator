from __future__ import annotations

import math

import torch
from torch import nn


class TransformerLanguageModel(nn.Module):
    """通过因果掩码实现“仅解码器”行为的 Transformer 语言模型。"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        pad_id: int,
        max_seq_len: int = 128,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        x = self.dropout(x + self.position_embedding(positions))
        # 上三角因果掩码阻止当前位置看到未来 token。
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.bool), diagonal=1)
        padding_mask = input_ids.eq(self.pad_id)
        output = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        return self.fc(output)
