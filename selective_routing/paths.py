"""Filesystem roots and the cache-resolution rule shared by every analysis.

Analyses read per-example predictions from one of two places. A local
``experiments/`` tree, when present, holds the full outputs of the training and
inference runs — checkpoints, search logs, resume journals — and wins. Only the
subset those analyses actually consume is committed under ``data/cache/``, so a
fresh clone reproduces every table in the paper without a GPU, a local model
server, or an API key.

Resolution is "local run first, committed snapshot second" everywhere, which is
what makes the two modes interchangeable: re-running a stage overwrites nothing
and changes no number, it just moves the read one directory over.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "REPO_ROOT",
    "EXPERIMENTS_ROOT",
    "CACHE_ROOT",
    "resolve",
    "run_artifact",
    "ladder_cache",
    "agnews_artifact",
    "encoder_cache",
    "relpath",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_ROOT = REPO_ROOT / "experiments"
CACHE_ROOT = REPO_ROOT / "data" / "cache"


def resolve(*candidates: Path) -> Path:
    """First candidate that exists, else the last one.

    Handing back the final missing path rather than raising leaves the caller's
    own error message in charge of saying what to do about it.
    """
    for path in candidates:
        if path.exists():
            return path
    return candidates[-1]


def relpath(path: Path) -> str:
    """Repo-relative string for provenance fields written into result files.

    Result tables are committed and read by people who are not us, so an
    absolute path from the machine that produced them is both noise and a
    small privacy leak. Paths outside the repository are returned unchanged.
    """
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def run_artifact(rel: str) -> Path:
    """A per-seed router output, e.g. ``multiseed/seed42_llm_all/test_per_sample.json``."""
    return resolve(EXPERIMENTS_ROOT / rel, CACHE_ROOT / "runs" / rel)


def ladder_cache(name: str) -> Path:
    """A verifier size-ladder prediction cache, by file name."""
    return resolve(EXPERIMENTS_ROOT / "rebuttal_cache" / name, CACHE_ROOT / "ladder" / name)


def agnews_artifact(rel: str) -> Path:
    """An AG News encoder logit dump or zero-shot cache (the cross-task control)."""
    return resolve(EXPERIMENTS_ROOT / "rebuttal_agnews" / rel, CACHE_ROOT / "agnews" / rel)


def encoder_cache(rel: str) -> Path:
    """A cached encoder logit/embedding array, e.g. ``seed42/test_embeds.npy``.

    These total 93 MB and are distributed as a release asset rather than
    committed; see ``scripts/fetch_encoder_cache.py``.
    """
    return resolve(EXPERIMENTS_ROOT / "rebuttal_cache" / rel, CACHE_ROOT / "encoder" / rel)
