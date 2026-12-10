"""Public marketing A/B dataset: download, verify, split.

The file is NOT redistributed in this repo (its licence is unclear). `fetch` downloads it from a public GitHub
release and checks the SHA-256 recorded in data/UPSTREAM.json."""
from __future__ import annotations

import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

UPSTREAM = Path("data/UPSTREAM.json")
CACHE = Path("data/cache")
SPLIT_SEED = 20261210


def fetch(force: bool = False) -> Path:
    meta = json.loads(UPSTREAM.read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / meta["filename"]
    if dest.exists() and not force and sha256(dest) == meta["sha256"]:
        return dest
    req = urllib.request.Request(meta["url"], headers={"User-Agent": "abtest-lab"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dest.write_bytes(r.read())
    got = sha256(dest)
    if got != meta["sha256"]:
        dest.unlink()
        raise SystemExit(f"Checksum mismatch for {meta['filename']}: expected {meta['sha256']}, got {got}")
    return dest


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_half(user_ids, seed: int = SPLIT_SEED) -> np.ndarray:
    """Deterministic 50/50 split by user id (splitmix-style hash). 0 = exploration, 1 = confirmatory."""
    x = (np.asarray(user_ids, dtype=np.uint64) + np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(29)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(32)
    return ((x >> np.uint64(7)) & np.uint64(1)).astype(int)


def load(path=None) -> pd.DataFrame:
    path = path or fetch()
    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as fh:
        df = pd.read_csv(fh)
    df["half"] = assign_half(df["user_id"].to_numpy())
    return df


def exploration(df: pd.DataFrame) -> pd.DataFrame:
    """The only frame exploration code may see: confirmatory rows are dropped, not just hidden."""
    return df[df["half"] == 0].drop(columns="half").reset_index(drop=True)
