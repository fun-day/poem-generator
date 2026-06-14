from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import project_root
from src.utils import ensure_parent

DATASET_PAGE_URL = "https://dicalab-scu.github.io/nlp/post/ancient-poems-dataset/"
GOOGLE_DRIVE_FILE_ID = "1YcP6B28KsOwacr7C_j1tcstkA-QtPd61"
GOOGLE_DRIVE_DOWNLOAD_URL = "https://drive.google.com/uc?export=download"


def _google_drive_confirm_token(response) -> str | None:
    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            return value
    return None


def download_from_google_drive(file_id: str, target: Path) -> bool:
    import requests

    with requests.Session() as session:
        params = {"id": file_id}
        response = session.get(GOOGLE_DRIVE_DOWNLOAD_URL, params=params, timeout=30)
        print(f"Google Drive response: HTTP {response.status_code}, content-type={response.headers.get('content-type', 'unknown')}")
        token = _google_drive_confirm_token(response)
        if token:
            params["confirm"] = token
            response = session.get(GOOGLE_DRIVE_DOWNLOAD_URL, params=params, timeout=30)
            print(f"Google Drive confirmed response: HTTP {response.status_code}, content-type={response.headers.get('content-type', 'unknown')}")
        if response.ok and response.content.strip():
            if b"<html" in response.content[:1024].lower():
                print("Google Drive returned an HTML page instead of the dataset file.")
                return False
            target.write_bytes(response.content)
            return True
    return False


def main() -> None:
    target = project_root() / "data/raw/chinese_poem.txt"
    ensure_parent(target)
    if target.exists() and target.stat().st_size > 0:
        print(f"Data already exists: {target}")
        return

    try:
        print(f"Dataset page: {DATASET_PAGE_URL}")
        print(f"Trying download from Google Drive file id: {GOOGLE_DRIVE_FILE_ID}")
        if download_from_google_drive(GOOGLE_DRIVE_FILE_ID, target):
            print(f"Downloaded data to {target}")
            return
    except Exception as exc:
        print(f"Automatic download failed: {exc}")

    print("Please download chinese_poem.txt from:")
    print(DATASET_PAGE_URL)
    print("Then manually place it at:")
    print(target)


if __name__ == "__main__":
    main()
