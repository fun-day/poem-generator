from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import load_config, parse_config_arg, resolve_path
from src.experiment_utils import evaluate_generation_suite, evaluate_loss, load_poems, save_samples, write_csv
from src.model_factory import load_checkpoint_model
from src.utils import safe_ppl


def main() -> None:
    args = parse_config_arg("configs/experiment_model_compare.json")
    cfg = load_config(args.config)
    print(f"Loading test data: {resolve_path(cfg['test_path'])}", flush=True)
    test_poems = load_poems(cfg["test_path"])
    print(f"Loaded {len(test_poems)} test poems.", flush=True)
    rows: list[dict] = []
    all_samples: dict = {}

    for model_cfg in cfg["models"]:
        # 每个模型使用相同测试集、相同采样参数和相同任务条件，保证对比公平。
        ckpt_path = resolve_path(model_cfg["checkpoint_path"])
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint for {model_cfg['name']}: {ckpt_path}")
        print(f"\n=== {model_cfg['name']} ===", flush=True)
        print(f"Loading checkpoint: {ckpt_path}", flush=True)
        model, vocab, device, model_type, _ = load_checkpoint_model(ckpt_path, cfg["vocab_path"], cfg["device"])
        print(f"Evaluating PPL on {len(test_poems)} test poems...", flush=True)
        test_loss = evaluate_loss(model, test_poems, vocab, device, int(cfg["batch_size"]))
        print(f"Generating samples: num_samples={cfg['num_samples']} temperature={cfg['temperature']} top_k={cfg['top_k']}", flush=True)
        gen_metrics, samples = evaluate_generation_suite(
            model,
            vocab,
            device,
            int(cfg["num_samples"]),
            float(cfg["temperature"]),
            cfg["top_k"],
            cfg["continue_condition"],
            cfg["acrostic_condition"],
            progress_prefix=model_cfg["name"],
        )
        row = {
            # 同时记录 PPL、格式合规、条件成功率和多样性指标。
            "model": model_cfg["name"],
            "model_type": model_type,
            "checkpoint_path": model_cfg["checkpoint_path"],
            "test_loss": test_loss,
            "test_ppl": safe_ppl(test_loss),
            **gen_metrics,
        }
        rows.append(row)
        all_samples[model_cfg["name"]] = samples
        print(f"{model_cfg['name']} test_ppl={row['test_ppl']:.2f} format={row['format_compliance_rate']:.4f}")

    write_csv(rows, cfg["output_csv_path"])
    save_samples(all_samples, cfg["output_samples_path"])
    print(f"Saved metrics to {resolve_path(cfg['output_csv_path'])}")
    print(f"Saved samples to {resolve_path(cfg['output_samples_path'])}")


if __name__ == "__main__":
    main()
