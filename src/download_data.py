from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import project_root
from src.utils import ensure_parent

DATA_URLS = [
    "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/%E5%85%A8%E5%94%90%E8%AF%97/poet.tang.0.json"
]


def main() -> None:
    target = project_root() / "data/raw/chinese_poem.txt"
    ensure_parent(target)
    if target.exists() and target.stat().st_size > 0:
        print(f"Data already exists: {target}")
        return

    try:
        import requests

        for url in DATA_URLS:
            print(f"Trying download: {url}")
            resp = requests.get(url, timeout=30)
            if resp.ok and resp.text.strip():
                target.write_text(resp.text, encoding="utf-8")
                print(f"Downloaded data to {target}")
                return
    except Exception as exc:
        print(f"Automatic download failed: {exc}")

    print("Please manually place chinese_poem.txt at:")
    print(target)


if __name__ == "__main__":
    main()
