from __future__ import annotations

import sys
from pathlib import Path

from tqdm import tqdm

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import load_config, parse_config_arg, resolve_path
from src.experiment_utils import save_samples, write_csv
from src.generation_utils import generate_acrostic, generate_continue, next_token
from src.metrics import (
    check_acrostic_condition,
    check_continue_condition,
    format_compliance_rate,
    invalid_token_rate,
    unique_char_ratio,
)
from src.model_factory import load_checkpoint_model


def generate_raw_unconstrained(model, vocab, device, *, temperature: float, top_k: int | None, strategy: str, max_steps: int) -> list[str]:
    """无约束生成：允许模型自由产生特殊 token 或非中文字符。"""
    ids = [vocab.bos_id]
    tokens: list[str] = []
    for _ in range(max_steps):
        token, token_id = next_token(
            model,
            vocab,
            device,
            ids,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            chinese_only=False,
            block_special=False,
        )
        ids.append(token_id)
        tokens.append(token)
        if token_id == vocab.eos_id:
            break
    return ["".join(tokens)]


def generate_length_only(model, vocab, device, *, temperature: float, top_k: int | None, strategy: str, max_chars: int = 28) -> list[str]:
    """仅长度约束：强制输出 28 个 token，但不约束条件和非法字符。"""
    ids = [vocab.bos_id]
    tokens: list[str] = []
    for _ in range(max_chars):
        token, token_id = next_token(
            model,
            vocab,
            device,
            ids,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            chinese_only=False,
            block_special=False,
        )
        ids.append(token_id)
        tokens.append(token)
    return ["".join(tokens[i : i + 7]) for i in range(0, max_chars, 7)]


def generate_ablation_poem(model, vocab, device, mode: str, condition: str, variant: dict, cfg: dict) -> list[str]:
    """根据消融配置组合长度约束、条件约束和非法字符过滤。"""
    temperature = float(cfg["temperature"])
    top_k = cfg["top_k"]
    strategy = cfg.get("strategy", "sample")
    force_length = bool(variant["force_length"])
    force_condition = bool(variant["force_condition"])
    filter_invalid = bool(variant["filter_invalid"])

    if not force_length and not force_condition:
        return generate_raw_unconstrained(model, vocab, device, temperature=temperature, top_k=top_k, strategy=strategy, max_steps=int(cfg.get("raw_max_steps", 40)))
    if force_length and not force_condition:
        return generate_length_only(model, vocab, device, temperature=temperature, top_k=top_k, strategy=strategy)
    kwargs = {
        "temperature": temperature,
        "top_k": top_k,
        "strategy": strategy,
        "force_length": force_length,
        "force_condition": force_condition,
        "chinese_only": filter_invalid,
        "block_special": filter_invalid,
    }
    if mode == "continue":
        return generate_continue(model, vocab, device, condition, **kwargs)
    return generate_acrostic(model, vocab, device, condition, **kwargs)


def main() -> None:
    args = parse_config_arg("configs/experiment_constraint_ablation.json")
    cfg = load_config(args.config)
    ckpt_path = resolve_path(cfg["checkpoint_path"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    model, vocab, device, model_type, _ = load_checkpoint_model(ckpt_path, cfg["vocab_path"], cfg["device"])
    print(f"Loaded {model_type} from {ckpt_path}")

    rows: list[dict] = []
    all_samples: dict = {}
    num_samples = int(cfg["num_samples"])
    for variant in cfg["variants"]:
        # 同一组约束同时测试首句续写和藏头诗，观察约束对两类任务的影响。
        name = variant["name"]
        print(f"\n=== {name}: {variant['description']} ===", flush=True)
        continue_poems = [
            generate_ablation_poem(model, vocab, device, "continue", cfg["continue_condition"], variant, cfg)
            for _ in tqdm(range(num_samples), desc=f"{name} continue", leave=True)
        ]
        acrostic_poems = [
            generate_ablation_poem(model, vocab, device, "acrostic", cfg["acrostic_condition"], variant, cfg)
            for _ in tqdm(range(num_samples), desc=f"{name} acrostic", leave=True)
        ]
        all_poems = continue_poems + acrostic_poems
        format_rate, _ = format_compliance_rate(all_poems)
        row = {
            "variant": name,
            "description": variant["description"],
            "num_samples_per_mode": num_samples,
            "continue_success_rate": sum(check_continue_condition(p, cfg["continue_condition"]) for p in continue_poems) / num_samples,
            "acrostic_success_rate": sum(check_acrostic_condition(p, cfg["acrostic_condition"]) for p in acrostic_poems) / num_samples,
            "format_compliance_rate": format_rate,
            "invalid_token_rate": sum(invalid_token_rate(p) for p in all_poems) / max(len(all_poems), 1),
            "unique_char_ratio": sum(unique_char_ratio(p) for p in all_poems) / max(len(all_poems), 1),
        }
        rows.append(row)
        all_samples[name] = {"continue": continue_poems[:10], "acrostic": acrostic_poems[:10]}
        print(f"{name}: format={format_rate:.4f} continue={row['continue_success_rate']:.4f} acrostic={row['acrostic_success_rate']:.4f}")

    write_csv(rows, cfg["output_csv_path"])
    save_samples(all_samples, cfg["output_samples_path"])
    print(f"Saved metrics to {resolve_path(cfg['output_csv_path'])}")


if __name__ == "__main__":
    main()
