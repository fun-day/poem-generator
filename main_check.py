from __future__ import annotations

from pathlib import Path

from src.config import project_root, resolve_path
from src.metrics import is_valid_qiyan_jueju


def report(path: Path, label: str) -> bool:
    ok = path.exists()
    print(f"[{'OK' if ok else 'MISSING'}] {label}: {path}")
    return ok


def main() -> None:
    root = project_root()
    raw_ok = report(root / "data/raw/chinese_poem.txt", "raw data")
    processed_files = [
        root / "data/processed/qiyan_jueju.json",
        root / "data/processed/train.json",
        root / "data/processed/valid.json",
        root / "data/processed/test.json",
    ]
    processed_results = [report(path, path.name) for path in processed_files]
    processed_ok = all(processed_results)
    vocab_ok = report(root / "data/processed/vocab.json", "vocab")
    ckpt_ok = report(root / "checkpoints/gru_best.pt", "checkpoint")

    print("\nSummary:")
    print(f"raw={raw_ok}, processed={processed_ok}, vocab={vocab_ok}, checkpoint={ckpt_ok}")
    if not ckpt_ok or not vocab_ok:
        print("\nModel or vocab is missing. Run preprocessing and training first. This script will not retrain automatically.")
        return

    from src.generate import generate_one, load_model_and_vocab

    print("\nGenerated samples:")
    model, vocab, device = load_model_and_vocab("checkpoints/gru_best.pt", "data/processed/vocab.json", "auto")
    for i in range(1, 4):
        poem = generate_one(model, vocab, device, max_chars=28, temperature=1.0, top_k=20)
        print(f"\n#{i}")
        print("\n".join(poem))
        print(f"valid_format={is_valid_qiyan_jueju(poem)}")


if __name__ == "__main__":
    main()
