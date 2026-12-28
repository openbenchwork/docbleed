"""Deterministic synthetic documents and fixture loading."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "fixtures"


def tokens_for(seed: int, length: int, vocab_size: int = 64) -> list[int]:
    """Deterministic token IDs in [1, vocab_size-1] (0 reserved for pad)."""
    if length <= 0:
        raise ValueError("length must be positive")
    if vocab_size <= 2:
        raise ValueError("vocab_size must be > 2")
    rng = random.Random(int(seed))
    return [rng.randrange(1, int(vocab_size)) for _ in range(int(length))]


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def case_docs(case: dict[str, Any]) -> tuple[list[int], list[int]]:
    vocab = int(case.get("vocab_size", 64))
    lengths = case.get("lengths", [8, 6])
    doc_seeds = case.get("doc_seeds", [int(case.get("seed", 0)), int(case.get("seed", 0)) + 1000])
    return (
        tokens_for(int(doc_seeds[0]), int(lengths[0]), vocab),
        tokens_for(int(doc_seeds[1]), int(lengths[1]), vocab),
    )


def fixture_bytes() -> int:
    if not FIXTURES.is_dir():
        return 0
    return sum(p.stat().st_size for p in FIXTURES.rglob("*") if p.is_file())
