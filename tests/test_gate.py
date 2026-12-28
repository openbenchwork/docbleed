"""Offline tests for checked-in evidence and pre-registered docbleed gate."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
EVIDENCE = [
    "repro.json",
    "mutants.json",
    "controls.json",
    "coverage.json",
    "repairs.json",
    "perf.json",
    "determinism.json",
]


def _load_gate_module() -> ModuleType:
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("docbleed_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_reports(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in EVIDENCE + ["gate.json"]:
        shutil.copy2(REPORTS / name, tmp_path / name)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_gate_fresh_and_passed() -> None:
    module = _load_gate_module()
    gate = module.build_gate()
    assert module.render_gate(gate) == (REPORTS / "gate.json").read_text(encoding="utf-8")
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert all(c["passed"] for c in gate["criteria"])
    assert all(not k["triggered"] for k in gate["kill_criteria"])
    assert module.main(["--check"]) == 0


def test_reports_present_and_path_free() -> None:
    for name in EVIDENCE + ["gate.json"]:
        path = REPORTS / name
        assert path.is_file(), name
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text
        assert "/workspaces/" not in text
        assert 0 < len(text)


def test_tampered_repro_fails_s1_and_k1(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    repro = _read(tmp_path / "repro.json")
    for row in repro["repro"][:3]:
        row["leak"] = False
    _write(tmp_path / "repro.json", repro)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S1"]["passed"] is False
    assert kills["K1"]["triggered"] is True


def test_tampered_mutants_fails_s2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    mutants = _read(tmp_path / "mutants.json")
    for row in mutants["cases"][:5]:
        row["verdict"] = "SAFE"
    _write(tmp_path / "mutants.json", mutants)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S2"]["passed"] is False


def test_tampered_controls_fails_s3_and_k2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    controls = _read(tmp_path / "controls.json")
    for row in controls["cases"][:4]:
        row["verdict"] = "LEAK"
    _write(tmp_path / "controls.json", controls)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S3"]["passed"] is False
    assert kills["K2"]["triggered"] is True


def test_tampered_coverage_fails_s4_and_k3(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    coverage = _read(tmp_path / "coverage.json")
    rows = []
    for row in coverage["matrix"]:
        if row["family"] in {"llama", "qwen2", "qwen3", "mistral", "gpt2", "gpt_neox", "gemma"}:
            row2 = dict(row)
            row2["verdict"] = "UNKNOWN"
            rows.append(row2)
    coverage["matrix"] = rows
    _write(tmp_path / "coverage.json", coverage)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S4"]["passed"] is False
    assert kills["K3"]["triggered"] is True


def test_tampered_repairs_fails_s5(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    repairs = _read(tmp_path / "repairs.json")
    repairs["repairs"][0]["rel_error"] = 1e-3
    _write(tmp_path / "repairs.json", repairs)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S5"]["passed"] is False


def test_tampered_perf_and_determinism_fails_s6(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    perf = _read(tmp_path / "perf.json")
    perf["checks"][0]["wall_s"] = 121.0
    _write(tmp_path / "perf.json", perf)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S6"]["passed"] is False

    _copy_reports(tmp_path)
    det = _read(tmp_path / "determinism.json")
    det["verdict_sha256_run2"] = "0" * 64
    _write(tmp_path / "determinism.json", det)
    gate2 = module.build_gate()
    assert gate2["gate_passed"] is False
    crit2 = {c["id"]: c for c in gate2["criteria"]}
    assert crit2["S6"]["passed"] is False


def test_missing_reports_fail_closed(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    assert gate["kill_triggered"] is True
    assert all(not c["passed"] for c in gate["criteria"])
