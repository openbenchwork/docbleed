"""Offline unit tests for specs, deterministic cases, fixtures and fix slicing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docbleed.cases import case_docs, fixture_bytes, load_fixture, tokens_for
from docbleed.cli import main as cli_main
from docbleed.fix import _slice_docs
from docbleed.probes import LEAK_THRESHOLD
from docbleed.specs import (
    COVERAGE_FAMILIES,
    EXTRA,
    GENERIC,
    RELEASES,
    UnsupportedFamilyError,
    model_config_dict,
    model_key,
)

ROOT = Path(__file__).resolve().parent.parent


def test_tokens_for_is_deterministic_and_bounded() -> None:
    a = tokens_for(123, 8, 64)
    b = tokens_for(123, 8, 64)
    assert a == b
    assert len(a) == 8
    assert all(1 <= x < 64 for x in a)
    assert tokens_for(124, 8, 64) != a
    with pytest.raises(ValueError):
        tokens_for(1, 0, 64)
    with pytest.raises(ValueError):
        tokens_for(1, 3, 2)


def test_model_config_dict_and_key_deterministic() -> None:
    cfg = model_config_dict("qwen3_next", num_layers=3, vocab_size=128)
    assert cfg["vocab_size"] == 128
    assert cfg["num_hidden_layers"] == 3
    assert cfg["layer_types"] == [
        "full_attention",
        "linear_attention",
        "full_attention",
    ]
    assert model_key("llama", overrides={"a": 1}) == model_key("llama", overrides={"a": 1})
    assert GENERIC["vocab_size"] == 64
    assert "mamba2" in EXTRA
    assert LEAK_THRESHOLD == 1e-5
    assert len(COVERAGE_FAMILIES) >= 16
    assert len(RELEASES) >= 3
    from docbleed.specs import build_model

    with pytest.raises(UnsupportedFamilyError):
        build_model("definitely_not_a_family")


def test_fixtures_are_complete_small_and_deterministic() -> None:
    repro = load_fixture("repro_specs.json")
    mutants = load_fixture("mutants.json")
    controls = load_fixture("controls.json")
    coverage = load_fixture("coverage_spec.json")
    repairs = load_fixture("repair_specs.json")
    det = load_fixture("determinism_cases.json")

    assert len(repro) == 4
    assert {r["issue"] for r in repro} == {
        "transformers-50419",
        "rlinf-2045",
        "ms-swift-9618",
        "transformers-48256",
    }
    assert len(mutants) == 120
    assert all(c["expected_fault"] is True for c in mutants)
    assert len(controls) == 60
    assert all(c["expected_fault"] is False for c in controls)
    ids = [c["id"] for c in mutants + controls]
    assert len(ids) == len(set(ids))
    assert len(coverage["families"]) >= 12
    assert len(coverage["releases"]) >= 3
    assert coverage["unknown_probe"]["mode"] == "cuda_only_boundary"
    assert len(repairs) >= 3
    assert len({r["family"] for r in repairs}) >= 3
    assert len(det) >= 1
    assert fixture_bytes() <= 5 * 1024 * 1024
    # fixture files must be valid JSON with no local absolute paths
    for path in (ROOT / "fixtures").glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text


def test_case_docs_and_fix_slicing() -> None:
    case = {
        "seed": 5,
        "vocab_size": 32,
        "lengths": [4, 3],
        "doc_seeds": [7, 8],
    }
    a, b = case_docs(case)
    assert len(a) == 4 and len(b) == 3
    assert all(1 <= x < 32 for x in a + b)
    assert _slice_docs(a + b, [len(a)]) == [a, b]
    assert _slice_docs([1, 2, 3, 4], [2, 3]) == [[1, 2], [3], [4]]


def test_cli_version_and_families(capsys) -> None:
    assert cli_main(["version"]) == 0
    assert capsys.readouterr().out.strip() == "0.1.0"
    assert cli_main(["families", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "llama" in payload["families"]
    assert "nemotron_h" in payload["families"]
    assert cli_main(["families"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert "qwen3_next" in lines
