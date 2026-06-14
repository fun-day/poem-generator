from __future__ import annotations

import csv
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
from src.model_gru import GRULanguageModel
from src.utils import ensure_dir, ensure_parent, get_device, load_json, safe_ppl, set_seed
from src.vocab import CharVocab

def run_epoch(model, loader, criterion, device, optimizer=None, grad_clip: float = 1.0) -> float:
    """执行一轮训练或验证，并返回按有效 token 加权的平均 loss。"""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_tokens = 0
    with torch.set_grad_enabled(is_train):
        for inputs, targets in tqdm(loader, desc="train" if is_train else "valid", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if is_train:
                # 循环神经网络训练中容易出现梯度过大，裁剪可以提升稳定性。
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            tokens = (targets != criterion.ignore_index).sum().item()
            total_loss += loss.item() * tokens
            total_tokens += tokens
    return total_loss / max(total_tokens, 1)


def save_loss_curve(rows: list[dict], path: Path) -> None:
    """保存训练集和验证集 loss 曲线，供实验报告引用。"""
    ensure_parent(path)
    try:
        import matplotlib.pyplot as plt

        epochs = [r["epoch"] for r in rows]
        plt.figure(figsize=(7, 4))
        plt.plot(epochs, [r["train_loss"] for r in rows], label="train_loss")
        plt.plot(epochs, [r["valid_loss"] for r in rows], label="valid_loss")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
    except Exception as exc:
        print(f"Failed to save loss curve: {exc}")


def main() -> None:
    args = parse_config_arg("configs/train_gru.json")
    cfg = load_config(args.config)
    train_cfg = cfg["train"]
    set_seed(int(train_cfg["random_seed"]))
    device = get_device(train_cfg["device"])

    train_poems = load_json(resolve_path(cfg["train_path"]))
    valid_poems = load_json(resolve_path(cfg["valid_path"]))
    vocab = CharVocab.from_dict(load_json(resolve_path(cfg["vocab_path"])))

    train_loader = DataLoader(
        PoemDataset(train_poems, vocab),
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        collate_fn=partial(collate_batch, pad_id=vocab.pad_id),
    )
    valid_loader = DataLoader(
        PoemDataset(valid_poems, vocab),
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        collate_fn=partial(collate_batch, pad_id=vocab.pad_id),
    )

    model_cfg = cfg["model"]
    model = GRULanguageModel(len(vocab), model_cfg["embedding_dim"], model_cfg["hidden_dim"], model_cfg["num_layers"], model_cfg["dropout"], vocab.pad_id).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])

    ensure_dir(resolve_path(cfg["checkpoint_dir"]))
    rows: list[dict] = []
    best_loss = float("inf")
    bad_epochs = 0
    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer, float(train_cfg["grad_clip"]))
        valid_loss = run_epoch(model, valid_loader, criterion, device)
        valid_ppl = safe_ppl(valid_loss)
        row = {"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss, "valid_ppl": valid_ppl}
        rows.append(row)
        print(f"epoch={epoch} train_loss={train_loss:.4f} valid_loss={valid_loss:.4f} valid_ppl={valid_ppl:.2f}")

        if valid_loss < best_loss:
            # 只保存验证集 loss 最低的 checkpoint，后续评测和生成都使用该版本。
            best_loss = valid_loss
            bad_epochs = 0
            ckpt_path = resolve_path(cfg["best_checkpoint_path"])
            ensure_parent(ckpt_path)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "vocab": vocab.to_dict(),
                    "epoch": epoch,
                    "valid_loss": valid_loss,
                    "valid_ppl": valid_ppl,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= int(train_cfg["early_stop_patience"]):
                print("Early stopping triggered.")
                break

    log_path = resolve_path(cfg["log_path"])
    ensure_parent(log_path)
    with log_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "valid_loss", "valid_ppl"])
        writer.writeheader()
        writer.writerows(rows)
    save_loss_curve(rows, resolve_path(cfg["loss_curve_path"]))


if __name__ == "__main__":
    main()
