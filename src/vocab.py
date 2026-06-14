from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SEP>"]


@dataclass
class CharVocab:
    """字符级词表，固定保存特殊 token 的编号。"""

    token_to_id: dict[str, int]
    id_to_token: list[str]

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<PAD>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<BOS>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<EOS>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<UNK>"]

    @property
    def sep_id(self) -> int:
        return self.token_to_id["<SEP>"]

    def __len__(self) -> int:
        return len(self.id_to_token)

    def token_id(self, token: str) -> int:
        return self.token_to_id.get(token, self.unk_id)

    def encode_poem(self, poem: list[str]) -> list[int]:
        """将四句诗编码为 BOS + 句间 SEP + EOS 的 token 序列。"""
        ids = [self.bos_id]
        for i, line in enumerate(poem):
            ids.extend(self.token_id(ch) for ch in line)
            if i != len(poem) - 1:
                ids.append(self.sep_id)
        ids.append(self.eos_id)
        return ids

    def decode_ids(self, ids: Iterable[int]) -> list[str]:
        return [self.id_to_token[i] if 0 <= i < len(self.id_to_token) else "<UNK>" for i in ids]

    def to_dict(self) -> dict:
        return {"special_tokens": SPECIAL_TOKENS, "token_to_id": self.token_to_id, "id_to_token": self.id_to_token}

    @classmethod
    def from_dict(cls, data: dict) -> "CharVocab":
        return cls(token_to_id=dict(data["token_to_id"]), id_to_token=list(data["id_to_token"]))


def build_vocab(poems: list[list[str]], min_freq: int = 1) -> CharVocab:
    """只根据训练集诗歌构建字符级词表。"""
    counter: Counter[str] = Counter()
    for poem in poems:
        for line in poem:
            counter.update(line)
    chars = sorted(ch for ch, freq in counter.items() if freq >= min_freq)
    id_to_token = SPECIAL_TOKENS + [ch for ch in chars if ch not in SPECIAL_TOKENS]
    return CharVocab({token: i for i, token in enumerate(id_to_token)}, id_to_token)
