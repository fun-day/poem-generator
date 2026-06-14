from __future__ import annotations

import sys
from pathlib import Path

import torch
from tqdm import tqdm

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import load_config, parse_config_arg, resolve_path
from src.experiment_utils import evaluate_loss
from src.generation_utils import generate_free
from src.metrics import format_compliance_rate
from src.model_factory import load_checkpoint_model
from src.utils import load_json, safe_ppl, save_json


def main() -> None:
    args = parse_config_arg("configs/evaluate_gru.json")
    cfg = load_config(args.config)
    print(f"Loading checkpoint: {resolve_path(cfg['checkpoint_path'])}", flush=True)
    model, vocab, device, model_type, checkpoint = load_checkpoint_model(cfg["checkpoint_path"], cfg["vocab_path"], cfg["device"])
    print(f"Loaded model_type={model_type}, device={device}, checkpoint_epoch={checkpoint.get('epoch')}", flush=True)
    print(f"Loading test data: {resolve_path(cfg['test_path'])}", flush=True)
    test_poems = load_json(resolve_path(cfg["test_path"]))
    print(f"Evaluating PPL on {len(test_poems)} test poems...", flush=True)
    test_loss = evaluate_loss(model, test_poems, vocab, device, int(cfg.get("batch_size", 128)))
    print(f"Generating {cfg['num_generate_samples']} poems for format compliance...", flush=True)
    # 测试集 PPL 衡量语言建模能力，生成样例的格式合规率衡量解码结果质量。
    generated = [
        generate_free(model, vocab, device, temperature=cfg["temperature"], top_k=cfg["top_k"])
        for _ in tqdm(range(cfg["num_generate_samples"]), desc="generate", leave=True)
    ]
    rate, valid_count = format_compliance_rate(generated)
    save_json(
        {
            "model_type": model_type,
            "checkpoint_path": cfg["checkpoint_path"],
            "checkpoint_epoch": checkpoint.get("epoch"),
            "test_loss": test_loss,
            "test_ppl": safe_ppl(test_loss),
            "format_compliance_rate": rate,
            "num_generated": cfg["num_generate_samples"],
            "num_valid_format": valid_count,
        },
        resolve_path(cfg["metrics_path"]),
    )
    print(f"Saved metrics to {resolve_path(cfg['metrics_path'])}", flush=True)
    print(f"model={model_type} test_loss={test_loss:.4f} test_ppl={safe_ppl(test_loss):.2f} format_rate={rate:.4f}")


if __name__ == "__main__":
    main()
