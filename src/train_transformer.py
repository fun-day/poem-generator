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
from src.model_transformer import TransformerLanguageModel
from src.train_gru import save_loss_curve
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
                # Transformer 训练前期 loss 可能波动较大，梯度裁剪可以减少不稳定更新。
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            tokens = (targets != criterion.ignore_index).sum().item()
            total_loss += loss.item() * tokens
            total_tokens += tokens
    return total_loss / max(total_tokens, 1)


def update_hparam_results(cfg: dict, rows: list[dict]) -> None:
    """更新 Transformer 超参数对比表，便于横向比较不同模型规模。"""
    path = resolve_path(cfg["hparam_results_path"])
    ensure_parent(path)
    best = min(rows, key=lambda row: row["valid_loss"])
    result = {
        "experiment_name": cfg["experiment_name"],
        "checkpoint_path": cfg["best_checkpoint_path"],
        "d_model": cfg["model"]["d_model"],
        "num_heads": cfg["model"]["num_heads"],
        "num_layers": cfg["model"]["num_layers"],
        "dim_feedforward": cfg["model"]["dim_feedforward"],
        "dropout": cfg["model"]["dropout"],
        "learning_rate": cfg["train"]["learning_rate"],
        "best_epoch": best["epoch"],
        "best_valid_loss": best["valid_loss"],
        "best_valid_ppl": best["valid_ppl"],
    }
    existing: list[dict] = []
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))
    # 如果同名实验重复运行，则替换旧行；其他 Transformer 实验结果保留。
    existing = [row for row in existing if row.get("experiment_name") != cfg["experiment_name"]]
    existing.append(result)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        writer.writeheader()
        writer.writerows(existing)


def main() -> None:
    args = parse_config_arg("configs/train_transformer_small.json")
    cfg = load_config(args.config)
    cfg["model_type"] = "transformer"
    train_cfg = cfg["train"]
    set_seed(int(train_cfg["random_seed"]))
    device = get_device(train_cfg["device"])
    print(f"Using device: {device}")

    train_poems = load_json(resolve_path(cfg["train_path"]))
    valid_poems = load_json(resolve_path(cfg["valid_path"]))
    vocab = CharVocab.from_dict(load_json(resolve_path(cfg["vocab_path"])))

    train_loader = DataLoader(PoemDataset(train_poems, vocab), batch_size=train_cfg["batch_size"], shuffle=True, collate_fn=partial(collate_batch, pad_id=vocab.pad_id))
    valid_loader = DataLoader(PoemDataset(valid_poems, vocab), batch_size=train_cfg["batch_size"], shuffle=False, collate_fn=partial(collate_batch, pad_id=vocab.pad_id))

    model_cfg = cfg["model"]
    model = TransformerLanguageModel(
        len(vocab),
        model_cfg["d_model"],
        model_cfg["num_heads"],
        model_cfg["num_layers"],
        model_cfg["dim_feedforward"],
        model_cfg["dropout"],
        vocab.pad_id,
        model_cfg.get("max_seq_len", 128),
    ).to(device)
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
            # 保存验证集最优 checkpoint，避免后续脚本依赖完整训练过程。
            best_loss = valid_loss
            bad_epochs = 0
            ckpt_path = resolve_path(cfg["best_checkpoint_path"])
            ensure_parent(ckpt_path)
            torch.save({"model_state_dict": model.state_dict(), "config": cfg, "vocab": vocab.to_dict(), "epoch": epoch, "valid_loss": valid_loss, "valid_ppl": valid_ppl}, ckpt_path)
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
    update_hparam_results(cfg, rows)


if __name__ == "__main__":
    main()
