"""Live tests using tiny random-init Transformers models."""

from __future__ import annotations

import pytest

from docbleed.cases import load_fixture
from docbleed.fix import (
    boundary_safe_packed_loss,
    naive_packed_loss,
    unpacked_loss,
)
from docbleed.probes import run_case, run_repro_task
from docbleed.specs import build_model

pytestmark = pytest.mark.live


def test_all_four_reproductions_leak_with_safe_controls() -> None:
    specs = load_fixture("repro_specs.json")
    results = [run_repro_task(spec) for spec in specs]
    assert len(results) == 4
    for result in results:
        assert result.get("error") is None, result
        assert result["leak"] is True, result
        assert result["control_leak"] is False, result
    assert sum(1 for r in results if r["leak"] and not r["control_leak"]) == 4


def test_packed_leak_blockmask_safe_and_separate_safe() -> None:
    model = build_model("llama", model_seed=0, vocab_size=64)
    base = {
        "family": "llama",
        "seed": 123,
        "doc_seeds": [123, 1123],
        "vocab_size": 64,
        "lengths": [8, 6],
        "model_seed": 0,
    }
    leak_case = dict(
        base, id="live-leak", family="llama", mode="packed_no_boundary", use_cache=True
    )
    safe_block = dict(
        base, id="live-safe-block", family="llama", mode="block_mask", use_cache=False
    )
    safe_sep = dict(
        base, id="live-safe-sep", family="llama", mode="separate_forward", use_cache=False
    )
    assert run_case(model, leak_case)["verdict"] == "LEAK"
    assert run_case(model, safe_block)["verdict"] == "SAFE"
    assert run_case(model, safe_sep)["verdict"] == "SAFE"


def test_boundary_safe_fix_matches_unpacked_loss() -> None:
    model = build_model("qwen3_5_text", model_seed=0, vocab_size=64)
    a = [3, 7, 11, 13, 17, 19, 23, 29]
    b = [5, 9, 15, 21, 25, 27]
    unpacked = unpacked_loss(model, [a, b])
    naive = naive_packed_loss(model, a + b)
    fixed = boundary_safe_packed_loss(model, a + b, [len(a)])
    rel = abs(fixed - unpacked) / max(abs(unpacked), 1e-12)
    assert rel <= 1e-5
    assert abs(naive - unpacked) > 0.0


def test_cuda_only_path_is_explicit_unknown() -> None:
    model = build_model("qwen3_5_text", model_seed=0, vocab_size=64)
    case = {
        "id": "live-cuda-only",
        "family": "qwen3_5_text",
        "mode": "cuda_only_boundary",
        "seed": 555,
        "doc_seeds": [555, 1555],
        "vocab_size": 64,
        "lengths": [10, 6],
        "model_seed": 0,
    }
    result = run_case(model, case)
    assert result["verdict"] == "UNKNOWN"
    assert "CUDA-only" in (result.get("error") or "")


def test_cli_check_runs_probe(capsys) -> None:
    from docbleed.cli import main

    assert main(["check", "--family", "llama", "--mode", "separate_forward"]) == 0
    out = capsys.readouterr().out
    assert '"verdict": "SAFE"' in out
