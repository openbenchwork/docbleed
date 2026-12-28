#!/usr/bin/env python3
"""Run inside a fresh offline container: verify boundary-safe fix vs unpacked loss."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docbleed.cases import case_docs  # noqa: E402
from docbleed.fix import (  # noqa: E402
    boundary_safe_packed_loss,
    naive_packed_loss,
    unpacked_loss,
)
from docbleed.specs import build_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--family", required=True)
    args = parser.parse_args()
    specs = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    spec = next(s for s in specs if s["family"] == args.family)
    model = build_model(
        spec["family"],
        num_layers=int(spec.get("num_layers", 2)),
        vocab_size=int(spec.get("vocab_size", 64)),
        model_seed=int(spec.get("model_seed", 0)),
        overrides=spec.get("overrides"),
    )
    a, b = case_docs(spec)
    ids = a + b
    boundaries = [len(a)]
    unpacked = unpacked_loss(model, [a, b])
    naive = naive_packed_loss(model, ids)
    fixed = boundary_safe_packed_loss(model, ids, boundaries)
    denom = max(abs(unpacked), 1e-12)
    result = {
        "id": spec["id"],
        "family": spec["family"],
        "doc_lengths": [len(a), len(b)],
        "unpacked_loss": unpacked,
        "naive_packed_loss": naive,
        "fixed_packed_loss": fixed,
        "naive_rel_error": abs(naive - unpacked) / denom,
        "rel_error": abs(fixed - unpacked) / denom,
        "fix_within_1e5": bool(abs(fixed - unpacked) / denom <= 1e-5),
        "probe_torch": __import__("torch").__version__,
        "probe_transformers": __import__("transformers").__version__,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["fix_within_1e5"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
