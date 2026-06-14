from __future__ import annotations

import sys
from pathlib import Path

from tqdm import tqdm

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import load_config, parse_config_arg, resolve_path
from src.experiment_utils import save_samples, write_csv
from src.generation_utils import generate_acrostic, generate_continue, generate_free
from src.metrics import (
    bigram_repetition_rate,
    check_acrostic_condition,
    check_continue_condition,
    format_compliance_rate,
    unique_char_ratio,
)
from src.model_factory import load_checkpoint_model


def main() -> None:
    args = parse_config_arg("configs/experiment_sampling_transformer.json")
    cfg = load_config(args.config)
    ckpt_path = resolve_path(cfg["checkpoint_path"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing Transformer checkpoint: {ckpt_path}")
    print(f"Loading checkpoint: {ckpt_path}", flush=True)
    model, vocab, device, model_type, _ = load_checkpoint_model(ckpt_path, cfg["vocab_path"], cfg["device"])
    print(f"Loaded model_type={model_type}, device={device}", flush=True)
    if model_type != "transformer":
        print(f"Warning: loaded model_type={model_type}, expected transformer.")

    rows: list[dict] = []
    all_samples: dict = {}
    num_samples = int(cfg["num_samples"])
    for strategy_cfg in cfg["strategies"]:
        # 每种采样策略都评测无条件、首句续写、藏头诗三种生成模式。
        name = strategy_cfg["name"]
        strategy = strategy_cfg.get("strategy", "sample")
        temperature = float(strategy_cfg.get("temperature", 1.0))
        top_k = strategy_cfg.get("top_k")
        top_p = strategy_cfg.get("top_p")
        print(f"\n=== {name} ===", flush=True)
        free_poems = [
            generate_free(model, vocab, device, temperature=temperature, top_k=top_k, top_p=top_p, strategy=strategy)
            for _ in tqdm(range(num_samples), desc=f"{name} free", leave=True)
        ]
        continue_poems = [
            generate_continue(
                model,
                vocab,
                device,
                cfg["continue_condition"],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                strategy=strategy,
            )
            for _ in tqdm(range(num_samples), desc=f"{name} continue", leave=True)
        ]
        acrostic_poems = [
            generate_acrostic(
                model,
                vocab,
                device,
                cfg["acrostic_condition"],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                strategy=strategy,
            )
            for _ in tqdm(range(num_samples), desc=f"{name} acrostic", leave=True)
        ]
        format_rate, _ = format_compliance_rate(free_poems)
        # 保存可控性指标和多样性指标，便于比较不同采样策略的取舍。
        row = {
            "strategy": name,
            "decoder": strategy,
            "temperature": temperature,
            "top_k": "" if top_k is None else top_k,
            "top_p": "" if top_p is None else top_p,
            "num_samples": num_samples,
            "free_format_compliance_rate": format_rate,
            "continue_success_rate": sum(check_continue_condition(p, cfg["continue_condition"]) for p in continue_poems) / num_samples,
            "acrostic_success_rate": sum(check_acrostic_condition(p, cfg["acrostic_condition"]) for p in acrostic_poems) / num_samples,
            "repetition_rate": sum(bigram_repetition_rate(p) for p in free_poems) / num_samples,
            "unique_char_ratio": sum(unique_char_ratio(p) for p in free_poems) / num_samples,
        }
        rows.append(row)
        all_samples[name] = {"free": free_poems[:10], "continue": continue_poems[:10], "acrostic": acrostic_poems[:10]}
        print(f"{name}: free_format={format_rate:.4f}")

    write_csv(rows, cfg["output_csv_path"])
    save_samples(all_samples, cfg["output_samples_path"])
    print(f"Saved metrics to {resolve_path(cfg['output_csv_path'])}")


if __name__ == "__main__":
    main()
