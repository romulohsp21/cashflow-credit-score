"""Download the original PKDD'99 "financial" (Berka) files.

The original host (sorry.vse.cz) no longer resolves, so we use a public GitHub
mirror of the *original* semicolon-separated .asc files, pinned to a commit so
the download is reproducible. After download we verify the row counts against
the official dataset documentation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import requests

MIRROR_REPO = "jlacko/berka-dataset"
MIRROR_COMMIT = "77e9972a1ead107e5f42a91dd989d587bff055a4"
BASE_URL = f"https://raw.githubusercontent.com/{MIRROR_REPO}/{MIRROR_COMMIT}/"

FILES = ["account.asc", "card.asc", "client.asc", "disp.asc", "district.asc",
         "loan.asc", "order.asc", "trans.asc"]

# Row counts given in the official dataset description (berka.htm).
EXPECTED_ROWS = {
    "account.asc": 4500,
    "card.asc": 892,
    "client.asc": 5369,
    "disp.asc": 5369,
    "district.asc": 77,
    "loan.asc": 682,
    "order.asc": 6471,
    "trans.asc": 1056320,
}

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


def count_rows(path: Path) -> int:
    with open(path, "rb") as f:
        n = sum(1 for line in f if line.strip())
    return n - 1  # header


def download(force: bool = False) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {"source": BASE_URL, "files": {}}
    for name in FILES:
        dest = RAW / name
        if force or not dest.exists():
            print(f"  downloading {name} ...", flush=True)
            r = requests.get(BASE_URL + name, timeout=300)
            r.raise_for_status()
            dest.write_bytes(r.content)
        rows = count_rows(dest)
        if rows != EXPECTED_ROWS[name]:
            raise RuntimeError(f"{name}: {rows} rows, documentation says {EXPECTED_ROWS[name]}")
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        manifest["files"][name] = {"rows": rows, "sha256": sha}
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("  row counts match the official documentation.")
    return manifest


if __name__ == "__main__":
    download()
