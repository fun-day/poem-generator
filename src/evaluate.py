from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import load_config, parse_config_arg, resolve_path
from src.dataset import PoemDataset, collate_batch
from src.generate import generate_one, load_model_and_vocab
from src.metrics import format_compliance_rate
from src.utils import get_device, load_json, safe_ppl, save_json
from src.vocab import CharVocab


@torch.no_grad()
def evaluate_loss(model, loader, pad_id: int, device: torch.device) -> float:
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for inputs, targets in tqdm(loader, desc="test", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        tokens = (targets != pad_id).sum().item()
        total_loss += loss.item() * tokens
        total_tokens += tokens
    return total_loss / max(total_tokens, 1)


def main() -> None:
    args = parse_config_arg("configs/evaluate_gru.json")
    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    vocab = CharVocab.from_dict(load_json(resolve_path(cfg["vocab_path"])))
    model, vocab, device = load_model_and_vocab(cfg["checkpoint_path"], cfg["vocab_path"], cfg["device"])
    test_poems = load_json(resolve_path(cfg["test_path"]))
    loader = DataLoader(PoemDataset(test_poems, vocab), batch_size=128, shuffle=False, collate_fn=partial(collate_batch, pad_id=vocab.pad_id))
    test_loss = evaluate_loss(model, loader, vocab.pad_id, device)
    generated = [generate_one(model, vocab, device, 28, cfg["temperature"], cfg["top_k"]) for _ in range(cfg["num_generate_samples"])]
    rate, valid_count = format_compliance_rate(generated)
    save_json(
        {
            "test_loss": test_loss,
            "test_ppl": safe_ppl(test_loss),
            "format_compliance_rate": rate,
            "num_generated": cfg["num_generate_samples"],
            "num_valid_format": valid_count,
        },
        resolve_path(cfg["metrics_path"]),
    )
    print(f"test_loss={test_loss:.4f} test_ppl={safe_ppl(test_loss):.2f} format_rate={rate:.4f}")


if __name__ == "__main__":
    main()
