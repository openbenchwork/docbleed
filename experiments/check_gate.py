#!/usr/bin/env python3
"""Evaluate the pre-registered docbleed gate from checked-in reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
FIXTURES = PROJECT_ROOT / "fixtures"
EVIDENCE_FILES = [
    "repro.json",
    "mutants.json",
    "controls.json",
    "coverage.json",
    "repairs.json",
    "perf.json",
    "determinism.json",
]
REQUIRED_ISSUES = (
    "transformers-50419",
    "rlinf-2045",
    "ms-swift-9618",
    "transformers-48256",
)
REQUIRED_PERF_CHECKS = (
    "run_repro.py",
    "run_mutants.py",
    "run_controls.py",
    "run_coverage.py",
    "run_repairs.py",
    "run_determinism.py",
)
WALL_LIMIT_S = 120.0
RSS_LIMIT_BYTES = 4 * 1024 * 1024 * 1024
FIXTURE_LIMIT_BYTES = 5 * 1024 * 1024
REPAIR_LIMIT = 1e-5


def _load(name: str) -> dict[str, Any] | None:
    path = REPORTS / name
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _evaluate_s1(repro: dict[str, Any] | None) -> tuple[bool, dict[str, Any], int]:
    if repro is None:
        return False, {"missing": "reports/repro.json"}, 0
    rows = repro.get("repro")
    if not isinstance(rows, list):
        rows = []
    row_list = [r for r in rows if isinstance(r, dict)]
    issues_seen = {str(r.get("issue")) for r in row_list if r.get("issue") is not None}
    valid_rows = [
        r
        for r in row_list
        if isinstance(r.get("leak"), bool)
        and isinstance(r.get("control_leak"), bool)
        and r.get("issue") in REQUIRED_ISSUES
    ]
    reproduced = sorted(
        str(r.get("issue"))
        for r in valid_rows
        if r.get("leak") is True and r.get("control_leak") is False
    )
    # De-duplicate issue IDs while requiring every row's evidence.
    reproduced_unique = sorted(set(reproduced))
    missing_issues = sorted(set(REQUIRED_ISSUES) - issues_seen)
    observed = {
        "issues_present": sorted(issues_seen),
        "missing_issues": missing_issues,
        "valid_rows": len(valid_rows),
        "reproduced": len(reproduced_unique),
        "reproduced_issues": reproduced_unique,
        "rows": [
            {
                "id": r.get("id"),
                "issue": r.get("issue"),
                "leak": r.get("leak"),
                "control_leak": r.get("control_leak"),
                "leak_delta": r.get("leak_delta"),
                "control_delta": r.get("control_delta"),
                "error": r.get("error"),
            }
            for r in row_list
        ],
    }
    passed = (
        len(valid_rows) == len(REQUIRED_ISSUES)
        and len(row_list) == len(REQUIRED_ISSUES)
        and not missing_issues
        and len(reproduced_unique) >= 3
    )
    return bool(passed), observed, len(reproduced_unique)


def _evaluate_s2(mutants: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    if mutants is None:
        return False, {"missing": "reports/mutants.json"}
    rows = mutants.get("cases")
    if not isinstance(rows, list):
        rows = []
    cases = [r for r in rows if isinstance(r, dict)]
    expected = sum(1 for r in cases if r.get("expected_fault") is True)
    detected = sum(
        1
        for r in cases
        if r.get("expected_fault") is True and r.get("verdict") == "LEAK"
    )
    total = len(cases)
    rate = (detected / total) if total else 0.0
    summary = mutants.get("mutants")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "total": total,
        "expected_faults": expected,
        "detected": detected,
        "detection_rate": rate,
        "reported_total": summary.get("total"),
        "reported_detected": summary.get("detected"),
        "reported_detection_rate": summary.get("detection_rate"),
        "verdicts": {
            v: sum(1 for r in cases if r.get("verdict") == v)
            for v in sorted({str(r.get("verdict")) for r in cases})
        },
    }
    passed = (
        total >= 100
        and expected == total
        and rate >= 0.98
        and summary.get("total") == total
        and summary.get("detected") == detected
        and isinstance(summary.get("detection_rate"), (int, float))
        and abs(float(summary["detection_rate"]) - rate) <= 1e-12
    )
    return bool(passed), observed


def _evaluate_s3(controls: dict[str, Any] | None) -> tuple[bool, dict[str, Any], float | None]:
    if controls is None:
        return False, {"missing": "reports/controls.json"}, None
    rows = controls.get("cases")
    if not isinstance(rows, list):
        rows = []
    cases = [r for r in rows if isinstance(r, dict)]
    total = len(cases)
    false_positives = sum(
        1
        for r in cases
        if r.get("expected_fault") is False and r.get("verdict") == "LEAK"
    )
    rate = (false_positives / total) if total else None
    summary = controls.get("controls")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "total": total,
        "false_positives": false_positives,
        "false_positive_rate": rate,
        "reported_total": summary.get("total"),
        "reported_false_positives": summary.get("false_positives"),
        "reported_false_positive_rate": summary.get("false_positive_rate"),
        "verdicts": {
            v: sum(1 for r in cases if r.get("verdict") == v)
            for v in sorted({str(r.get("verdict")) for r in cases})
        },
    }
    passed = (
        total >= 60
        and rate is not None
        and rate <= 0.02
        and summary.get("total") == total
        and summary.get("false_positives") == false_positives
        and isinstance(summary.get("false_positive_rate"), (int, float))
        and abs(float(summary["false_positive_rate"]) - rate) <= 1e-12
    )
    return bool(passed), observed, rate


def _evaluate_s4(
    coverage: dict[str, Any] | None,
) -> tuple[bool, dict[str, Any], int]:
    if coverage is None:
        return False, {"missing": "reports/coverage.json"}, 0
    rows = coverage.get("matrix")
    if not isinstance(rows, list):
        rows = []
    cells = [r for r in rows if isinstance(r, dict)]
    definite = [r for r in cells if r.get("verdict") in ("SAFE", "LEAK")]
    families = sorted({str(r.get("family")) for r in definite})
    releases = sorted({str(r.get("release")) for r in definite})
    all_families_run = sorted({str(r.get("family")) for r in cells})
    definite_rate = (len(definite) / len(cells)) if cells else 0.0
    cuda_cells = [r for r in cells if r.get("mode") == "cuda_only_boundary"]
    cuda_unknown = sum(1 for r in cuda_cells if r.get("verdict") == "UNKNOWN")
    summary = coverage.get("coverage")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "families": len(families),
        "family_names": families,
        "releases": len(releases),
        "release_names": releases,
        "cells": len(cells),
        "definite_cells": len(definite),
        "definite_rate": definite_rate,
        "families_run_random_init": len(all_families_run),
        "cuda_only_total": len(cuda_cells),
        "cuda_only_unknown": cuda_unknown,
        "cuda_only_all_unknown": bool(cuda_cells) and cuda_unknown == len(cuda_cells),
        "reported": summary,
    }
    passed = (
        len(families) >= 12
        and len(releases) >= 3
        and definite_rate >= 0.80
        and bool(cuda_cells)
        and cuda_unknown == len(cuda_cells)
        and summary.get("families") == len(families)
        and summary.get("releases") == len(releases)
        and isinstance(summary.get("definite_rate"), (int, float))
        and abs(float(summary["definite_rate"]) - definite_rate) <= 1e-12
        and summary.get("cuda_only_all_unknown") is True
    )
    return bool(passed), observed, len(all_families_run)


def _evaluate_s5(repairs: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    if repairs is None:
        return False, {"missing": "reports/repairs.json"}
    rows = repairs.get("repairs")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    valid: list[dict[str, Any]] = []
    rel_errors: list[float] = []
    details = []
    for row in entries:
        rel = _number(row.get("rel_error"))
        fresh = row.get("fresh_container") is True
        network_off = row.get("network_disabled") is True
        family = row.get("family")
        ok = (
            isinstance(family, str)
            and bool(family)
            and rel is not None
            and rel <= REPAIR_LIMIT
            and fresh
            and network_off
        )
        if ok:
            valid.append(row)
            if rel is not None:
                rel_errors.append(rel)
        details.append(
            {
                "id": row.get("id"),
                "family": family,
                "rel_error": rel,
                "naive_rel_error": _number(row.get("naive_rel_error")),
                "fresh_container": fresh,
                "network_disabled": network_off,
                "returncode": row.get("returncode"),
                "passed": ok,
            }
        )
    observed = {
        "repairs_total": len(entries),
        "passed_repairs": len(valid),
        "families_passed": sorted({str(r.get("family")) for r in valid}),
        "max_rel_error": max(rel_errors) if rel_errors else None,
        "details": details,
    }
    passed = (
        len(valid) >= 3
        and len({str(r.get("family")) for r in valid}) >= 3
        and len(rel_errors) == len(valid)
        and max(rel_errors) <= REPAIR_LIMIT
        and repairs.get("passed_repairs") == len(valid)
    )
    return bool(passed), observed


def _evaluate_s6(
    perf: dict[str, Any] | None, determinism: dict[str, Any] | None
) -> tuple[bool, dict[str, Any]]:
    observed: dict[str, Any] = {}
    perf_ok = False
    if perf is None:
        observed["perf_missing"] = "reports/perf.json"
    else:
        checks = perf.get("checks")
        if not isinstance(checks, list):
            checks = []
        entries = [c for c in checks if isinstance(c, dict)]
        by_name = {str(c.get("name")): c for c in entries}
        check_rows = []
        for name in REQUIRED_PERF_CHECKS:
            c = by_name.get(name)
            if c is None:
                check_rows.append({"name": name, "present": False})
                continue
            wall = _number(c.get("wall_s"))
            rss = c.get("max_rss_bytes")
            ok = (
                wall is not None
                and wall <= WALL_LIMIT_S
                and isinstance(rss, int)
                and rss <= RSS_LIMIT_BYTES
                and c.get("returncode") == 0
            )
            check_rows.append(
                {
                    "name": name,
                    "present": True,
                    "wall_s": wall,
                    "max_rss_bytes": rss,
                    "returncode": c.get("returncode"),
                    "within_limit": ok,
                }
            )
        perf_ok = (
            all(r.get("present") and r.get("within_limit") for r in check_rows)
            and perf.get("all_within_limits") is True
        )
        observed["perf_checks"] = check_rows
        observed["perf_all_within_limits"] = bool(perf_ok)
    det_ok = False
    if determinism is None:
        observed["determinism_missing"] = "reports/determinism.json"
    else:
        h1 = determinism.get("verdict_sha256_run1")
        h2 = determinism.get("verdict_sha256_run2")
        fixtures = determinism.get("fixtures")
        if not isinstance(fixtures, dict):
            fixtures = {}
        actual_fixture_bytes = (
            sum(p.stat().st_size for p in FIXTURES.rglob("*") if p.is_file())
            if FIXTURES.is_dir()
            else 0
        )
        det_ok = (
            isinstance(h1, str)
            and bool(h1)
            and h1 == h2
            and determinism.get("verdict_sha256_identical") is True
            and actual_fixture_bytes <= FIXTURE_LIMIT_BYTES
            and fixtures.get("bytes") == actual_fixture_bytes
            and fixtures.get("within_limit") is True
            and determinism.get("cases", 0) > 0
        )
        observed["determinism"] = {
            "verdict_sha256_run1": h1,
            "verdict_sha256_run2": h2,
            "identical": h1 == h2,
            "cases": determinism.get("cases"),
            "fixtures_bytes": actual_fixture_bytes,
            "fixtures_reported_bytes": fixtures.get("bytes"),
            "fixture_limit_bytes": FIXTURE_LIMIT_BYTES,
            "within_limit": actual_fixture_bytes <= FIXTURE_LIMIT_BYTES,
        }
    passed = bool(perf_ok and det_ok)
    return passed, observed


def build_gate() -> dict[str, Any]:
    repro = _load("repro.json")
    mutants = _load("mutants.json")
    controls = _load("controls.json")
    coverage = _load("coverage.json")
    repairs = _load("repairs.json")
    perf = _load("perf.json")
    determinism = _load("determinism.json")

    s1_pass, s1_obs, reproduced = _evaluate_s1(repro)
    s2_pass, s2_obs = _evaluate_s2(mutants)
    s3_pass, s3_obs, fp_rate = _evaluate_s3(controls)
    s4_pass, s4_obs, families_run = _evaluate_s4(coverage)
    s5_pass, s5_obs = _evaluate_s5(repairs)
    s6_pass, s6_obs = _evaluate_s6(perf, determinism)

    criteria = [
        {
            "id": "S1",
            "description": (
                "reproduce >=3 of 4 cited leaks (Transformers #50419, RLinf #2045, "
                "ms-swift #9618, Transformers #48256), each with clean control"
            ),
            "threshold": "reproduced >= 3 of 4, leak=true and control_leak=false",
            "observed": s1_obs,
            "passed": bool(s1_pass),
        },
        {
            "id": "S2",
            "description": "detect >=98% of 100+ deterministically seeded boundary faults",
            "threshold": "mutants.total>=100 and detected/total>=0.98",
            "observed": s2_obs,
            "passed": bool(s2_pass),
        },
        {
            "id": "S3",
            "description": "<=2% false positives on 60+ isolated controls",
            "threshold": "controls.total>=60 and false_positive_rate<=0.02",
            "observed": s3_obs,
            "passed": bool(s3_pass),
        },
        {
            "id": "S4",
            "description": (
                "cover 12+ model families on 3+ Transformers releases with >=80% definite verdicts"
            ),
            "threshold": "families>=12, releases>=3, definite_rate>=0.80",
            "observed": s4_obs,
            "passed": bool(s4_pass),
        },
        {
            "id": "S5",
            "description": (
                "suggested fix brings packed loss within 1e-5 relative of unpacked for "
                "3+ leaking families in a fresh container"
            ),
            "threshold": "passed_repairs>=3, each fresh_container and rel_error<=1e-5",
            "observed": s5_obs,
            "passed": bool(s5_pass),
        },
        {
            "id": "S6",
            "description": (
                "each check <=120 s and <=4 GB; fixtures <=5 MB; two runs identical verdict hashes"
            ),
            "threshold": (
                "perf checks wall_s<=120 and max_rss_bytes<=4 GiB; fixtures<=5 MiB; "
                "verdict_sha256_run1==run2"
            ),
            "observed": s6_obs,
            "passed": bool(s6_pass),
        },
    ]

    k1_triggered = bool(reproduced < 2)
    k2_triggered = bool(fp_rate is None or fp_rate > 0.05)
    k3_triggered = bool(families_run < 8)
    kill_criteria = [
        {
            "id": "K1",
            "description": "fewer than 2 cited leaks reproduce",
            "observed": {"reproduced": reproduced, "threshold": 2},
            "triggered": k1_triggered,
        },
        {
            "id": "K2",
            "description": "false positives exceed 5%",
            "observed": {"false_positive_rate": fp_rate, "threshold": 0.05},
            "triggered": k2_triggered,
        },
        {
            "id": "K3",
            "description": "fewer than 8 families run with random init",
            "observed": {"families_run_random_init": families_run, "threshold": 8},
            "triggered": k3_triggered,
        },
    ]
    all_success_passed = all(c["passed"] for c in criteria)
    kill_triggered = any(k["triggered"] for k in kill_criteria)
    return {
        "schema": "docbleed.gate/v1",
        "gate_source": "GATE.md (pre-registered, copied from proposals/batch-10-selected.md)",
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": bool(all_success_passed),
        "kill_triggered": bool(kill_triggered),
        "gate_passed": bool(all_success_passed and not kill_triggered),
    }


def render_gate(gate: dict[str, Any]) -> str:
    payload = dict(gate)
    payload["evidence_sha256"] = {
        name: _sha256(REPORTS / name)
        for name in EVIDENCE_FILES
        if (REPORTS / name).is_file()
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    gate = build_gate()
    out = REPORTS / "gate.json"
    text = render_gate(gate)
    if args.check:
        if not out.is_file():
            print("reports/gate.json missing", file=sys.stderr)
            return 1
        if out.read_text(encoding="utf-8") != text:
            print("reports/gate.json is stale relative to reports", file=sys.stderr)
            return 1
        if not gate["gate_passed"]:
            print("gate is fresh but gate_passed=false", file=sys.stderr)
            return 1
        print(json.dumps({"fresh": True, "gate_passed": True}))
        return 0
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_passed": gate["gate_passed"],
                "all_success_passed": gate["all_success_passed"],
                "kill_triggered": gate["kill_triggered"],
            }
        )
    )
    for c in gate["criteria"]:
        observed = json.dumps(c["observed"], sort_keys=True)
        print(f"  {c['id']}: passed={c['passed']} observed={observed}")
    for k in gate["kill_criteria"]:
        observed = json.dumps(k["observed"], sort_keys=True)
        print(f"  {k['id']}: triggered={k['triggered']} observed={observed}")
    return 0 if gate["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
