"""
Download the cached encoder logits and embeddings that back the appendix
analyses on alternative escalation gates and forwarded-slice characterization.

Those analyses score examples in representation space (kNN novelty, Mahalanobis
distance, a learned router over confidence features), which needs the full
probability vectors and CLS embeddings — 94 MB across three encoder seeds. That
is too large to carry in git for a repository whose point is a light clone, so
it ships as a release asset instead. Everything else the paper needs is already
committed under data/cache/.

The archive is verified file-by-file against data/cache/encoder/MANIFEST.json,
so a truncated or tampered download fails loudly rather than silently changing
a number.

Alternatively, regenerate the same arrays from the training checkpoints with
    uv run python scripts/rebuttal_cache_encoder_outputs.py

Usage:
    uv run python scripts/fetch_encoder_cache.py
    uv run python scripts/fetch_encoder_cache.py --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from selective_routing.paths import CACHE_ROOT

DEST = CACHE_ROOT / "encoder"
MANIFEST = DEST / "MANIFEST.json"
RELEASE_URL = (
    "https://github.com/tikhomirovd/selective-emotion-classification"
    "/releases/download/v1.0.0/encoder-cache-v1.tar.gz"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(manifest: dict) -> list[str]:
    """Return a list of human-readable problems; empty means the cache is good."""
    problems = []
    for entry in manifest["files"]:
        p = DEST / entry["path"]
        if not p.exists():
            problems.append(f"missing: {entry['path']}")
        elif p.stat().st_size != entry["bytes"]:
            problems.append(
                f"wrong size: {entry['path']} "
                f"({p.stat().st_size} bytes, expected {entry['bytes']})"
            )
        elif sha256(p) != entry["sha256"]:
            problems.append(f"checksum mismatch: {entry['path']}")
    return problems


def download(url: str, dest: Path) -> None:
    print(f"downloading {url}")
    try:
        with urllib.request.urlopen(url) as response, open(dest, "wb") as out:
            shutil.copyfileobj(response, out)
    except urllib.error.HTTPError as exc:
        raise SystemExit(
            f"download failed ({exc.code} {exc.reason}).\n"
            f"Fetch {url} by hand and extract it into {DEST}, or regenerate the "
            "arrays with scripts/rebuttal_cache_encoder_outputs.py."
        ) from exc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=RELEASE_URL, help="release asset to download")
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="check an existing cache against the manifest without downloading",
    )
    args = ap.parse_args()

    if not MANIFEST.exists():
        raise SystemExit(f"manifest not found: {MANIFEST}")
    manifest = json.loads(MANIFEST.read_text())

    if not args.verify_only:
        problems = verify(manifest)
        if not problems:
            print(f"encoder cache already complete in {DEST} — nothing to do")
            return
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "encoder-cache.tar.gz"
            download(args.url, archive)
            print(f"extracting into {DEST}")
            DEST.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive) as tf:
                tf.extractall(DEST, filter="data")

    problems = verify(manifest)
    if problems:
        for line in problems[:10]:
            print(f"  {line}", file=sys.stderr)
        if len(problems) > 10:
            print(f"  ... and {len(problems) - 10} more", file=sys.stderr)
        raise SystemExit(f"{len(problems)} of {manifest['n_files']} files bad")

    total_mb = manifest["total_bytes"] / 1048576
    print(f"verified {manifest['n_files']} files ({total_mb:.1f} MB) in {DEST}")


if __name__ == "__main__":
    main()
