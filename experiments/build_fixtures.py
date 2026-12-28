#!/usr/bin/env python3
"""Generate deterministic docbleed fixture JSON files under fixtures/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docbleed.specs import COVERAGE_FAMILIES, RELEASES  # noqa: E402

FIXTURES = ROOT / "fixtures"

ATTENTION_FAMILIES = [
    "llama",
    "qwen2",
    "qwen3",
    "mistral",
    "gpt_neox",
    "gpt2",
    "gemma",
    "gemma2",
    "phi3",
]
HYBRID_FAMILIES = [
    "mamba",
    "mamba2",
    "falcon_h1",
    "lfm2",
    "nemotron_h",
    "qwen3_next",
    "qwen3_5_text",
]
LENGTH_PAIRS = [(8, 6), (10, 5), (7, 7), (9, 4), (6, 8)]


def write(name: str, payload: object) -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / name).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def repro_specs() -> list[dict]:
    return [
        {
            "id": "repro-50419",
            "issue": "transformers-50419",
            "release": "5.27.1",
            "family": "llama",
            "model_seed": 0,
            "vocab_size": 64,
            "lengths": [8, 6],
            "doc_seeds": [11, 12],
        },
        {
            "id": "repro-rlinf-2045",
            "issue": "rlinf-2045",
            "release": "5.27.1",
            "family": "qwen3_5_text",
            "model_seed": 0,
            "vocab_size": 64,
            "lengths": [10, 6],
            "doc_seeds": [21, 22],
        },
        {
            "id": "repro-9618",
            "issue": "ms-swift-9618",
            "release": "5.27.1",
            "family": "qwen3_next",
            "model_seed": 0,
            "vocab_size": 64,
            "lengths": [10, 6],
            "doc_seeds": [31, 32],
        },
        {
            "id": "repro-48256",
            "issue": "transformers-48256",
            "release": "5.27.1",
            "family": "nemotron_h",
            "model_seed": 0,
            "vocab_size": 64,
            "lengths": [5, 9],
            "doc_seeds": [41, 42],
        },
    ]


def mutants() -> list[dict]:
    cases: list[dict] = []
    spec_list: list[tuple[str, str, list[str], bool, int]] = [
        ("packed_no_boundary", "cache_empty_attention", ATTENTION_FAMILIES, True, 1000),
        ("packed_no_boundary", "cache_empty_hybrid", HYBRID_FAMILIES, True, 2000),
        ("packed_no_boundary", "state_leak_hybrid", HYBRID_FAMILIES, False, 3000),
        ("packed_continuous", "continuous_pos_attention", ATTENTION_FAMILIES, False, 4000),
        ("packed_causal_4d", "causal_4d_attention", ATTENTION_FAMILIES, False, 5000),
        ("cache_reuse", "cache_reuse_attention", ATTENTION_FAMILIES, False, 6000),
        ("right_pad_cache", "right_pad_nemotron", ["nemotron_h"], False, 7000),
        ("right_pad_cache", "right_pad_nemotron_alt", ["nemotron_h"], False, 8000),
    ]
    for mode, label, families, use_cache, seed_base in spec_list:
        for i in range(15):
            family = families[i % len(families)]
            la, lb = LENGTH_PAIRS[i % len(LENGTH_PAIRS)]
            if mode == "right_pad_cache":
                la = 3 + (i % 4)
                lb = la + 4 + (i % 3)
            seed = seed_base + i * 37 + 7
            cases.append(
                {
                    "id": f"mut-{label}-{i:02d}",
                    "family": family,
                    "mode": mode,
                    "seed": seed,
                    "doc_seeds": [seed, seed + 1000],
                    "vocab_size": 64,
                    "lengths": [la, lb],
                    "use_cache": use_cache,
                    "model_seed": 0,
                    "expected_fault": True,
                }
            )
    assert len(cases) == 120
    return cases


def controls() -> list[dict]:
    cases: list[dict] = []
    # 32 safe controls: independent per-document forward (no boundary sharing)
    for i in range(32):
        family = COVERAGE_FAMILIES[i % len(COVERAGE_FAMILIES)]
        la, lb = LENGTH_PAIRS[i % len(LENGTH_PAIRS)]
        seed = 9000 + i * 53
        cases.append(
            {
                "id": f"ctl-separate-{i:02d}",
                "family": family,
                "mode": "separate_forward",
                "seed": seed,
                "doc_seeds": [seed, seed + 1000],
                "vocab_size": 64,
                "lengths": [la, lb],
                "use_cache": False,
                "model_seed": 0,
                "expected_fault": False,
            }
        )
    # 28 safe controls: explicit block-diagonal 4D mask on attention-only families
    for i in range(28):
        family = ATTENTION_FAMILIES[i % len(ATTENTION_FAMILIES)]
        la, lb = LENGTH_PAIRS[i % len(LENGTH_PAIRS)]
        seed = 12000 + i * 71
        cases.append(
            {
                "id": f"ctl-blockmask-{i:02d}",
                "family": family,
                "mode": "block_mask",
                "seed": seed,
                "doc_seeds": [seed, seed + 1000],
                "vocab_size": 64,
                "lengths": [la, lb],
                "use_cache": False,
                "model_seed": 0,
                "expected_fault": False,
            }
        )
    assert len(cases) == 60
    return cases


def coverage_spec() -> dict:
    return {
        "releases": list(RELEASES),
        "families": list(COVERAGE_FAMILIES),
        "seed": 20261228,
        "lengths": [8, 6],
        "mode": "packed_no_boundary",
        "use_cache": False,
        "model_seed": 0,
        "vocab_size": 64,
        "unknown_probe": {
            "family": "qwen3_5_text",
            "mode": "cuda_only_boundary",
            "seed": 20261229,
            "lengths": [10, 6],
            "use_cache": False,
        },
    }


def repair_specs() -> list[dict]:
    return [
        {
            "id": "repair-qwen3_5_text",
            "family": "qwen3_5_text",
            "model_seed": 0,
            "vocab_size": 64,
            "lengths": [8, 6],
            "doc_seeds": [301, 302],
        },
        {
            "id": "repair-falcon_h1",
            "family": "falcon_h1",
            "model_seed": 0,
            "vocab_size": 64,
            "lengths": [8, 6],
            "doc_seeds": [311, 312],
        },
        {
            "id": "repair-nemotron_h",
            "family": "nemotron_h",
            "model_seed": 0,
            "vocab_size": 64,
            "lengths": [8, 6],
            "doc_seeds": [321, 322],
        },
    ]


def determinism_cases() -> list[dict]:
    m = mutants()
    c = controls()
    selected = [m[0], m[15], m[30], m[45], m[60], m[75], m[90], m[105],
                c[0], c[10], c[32], c[40]]
    return selected


def main() -> int:
    write("repro_specs.json", repro_specs())
    write("mutants.json", mutants())
    write("controls.json", controls())
    write("coverage_spec.json", coverage_spec())
    write("repair_specs.json", repair_specs())
    write("determinism_cases.json", determinism_cases())
    total = sum(p.stat().st_size for p in FIXTURES.rglob("*") if p.is_file())
    files = sorted(p.name for p in FIXTURES.iterdir() if p.is_file())
    print(json.dumps({"fixtures_bytes": total, "files": files}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
