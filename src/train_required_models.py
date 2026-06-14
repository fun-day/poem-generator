from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import load_config, resolve_path
from src.utils import load_json


def parse_args() -> argparse.Namespace:
    """解析批量训练脚本的命令行参数。"""
    parser = argparse.ArgumentParser(description="Train all required models for stage-3 experiments.")
    parser.add_argument("--config", default="configs/train_required_models.json", help="Path to batch training config.")
    parser.add_argument("--force", action="store_true", help="Retrain even if the target checkpoint already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    return parser.parse_args()


def load_checkpoint_path(config_path: str | Path) -> Path:
    """从单个训练配置中读取最佳 checkpoint 路径。"""
    cfg = load_json(resolve_path(config_path))
    return resolve_path(cfg["best_checkpoint_path"])


def run_task(task: dict[str, Any], force: bool, dry_run: bool) -> bool:
    """执行一个训练任务；如果 checkpoint 已存在且未强制重训，则跳过。"""
    name = task["name"]
    script = resolve_path(task["script"])
    config_path = task["config"]
    checkpoint_path = load_checkpoint_path(config_path)

    if checkpoint_path.exists() and checkpoint_path.stat().st_size > 0 and not force:
        print(f"[SKIP] {name}: checkpoint exists -> {checkpoint_path}")
        return True

    command = [sys.executable, str(script), "--config", str(resolve_path(config_path))]
    print(f"[RUN ] {name}")
    print("       " + " ".join(command))
    if dry_run:
        return True

    start = time.time()
    result = subprocess.run(command, cwd=resolve_path("."), check=False)
    elapsed = time.time() - start
    if result.returncode != 0:
        if checkpoint_path.exists() and checkpoint_path.stat().st_size > 0:
            print(f"[WARN] {name}: process returned {result.returncode}, but checkpoint exists -> {checkpoint_path}")
            print(f"[ OK ] {name}: treating as completed, elapsed={elapsed:.1f}s")
            return True
        print(f"[FAIL] {name}: exit_code={result.returncode}, elapsed={elapsed:.1f}s")
        print(f"       Retry this task alone:")
        print(f"       {sys.executable} {script} --config {resolve_path(config_path)}")
        return False
    print(f"[ OK ] {name}: elapsed={elapsed:.1f}s")
    return True


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    tasks = cfg["tasks"]
    print(f"Python: {sys.executable}")
    print(f"Tasks: {len(tasks)}")
    print(f"force={args.force} dry_run={args.dry_run}")

    failed: list[str] = []
    for task in tasks:
        ok = run_task(task, force=args.force, dry_run=args.dry_run)
        if not ok:
            failed.append(task["name"])
            if bool(cfg.get("stop_on_failure", True)):
                break

    if failed:
        names = ", ".join(failed)
        print(f"Training batch failed: {names}")
        print("Fix the failed task above, then rerun this script. Completed checkpoints will be skipped.")
        return
    print("All requested training tasks completed.")


if __name__ == "__main__":
    main()
