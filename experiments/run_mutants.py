#!/usr/bin/env python3
"""S2: detect >=98% of 100+ deterministically seeded boundary faults."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import read_fixture, run_worker, write_report  # noqa: E402


def main() -> int:
    cases = read_fixture("mutants.json")
    results = run_worker({"kind": "cases", "cases": cases}, release="5.27.1", tag="mutants")
    by_id = {r["id"]: r for r in results}
    rows: list[dict] = []
    for case in cases:
        res = by_id.get(case["id"], {})
        verdict = res.get("verdict", "MISSING")
        detected = verdict == "LEAK"
        rows.append(
            {
                "id": case["id"],
                "family": case["family"],
                "mode": case["mode"],
                "seed": case["seed"],
                "expected_fault": True,
                "verdict": verdict,
                "leak_delta": res.get("leak_delta"),
                "detected": bool(detected),
                "error": res.get("error"),
            }
        )
    total = len(rows)
    detected_count = sum(1 for r in rows if r["detected"])
    rate = detected_count / total if total else 0.0
    report = {
        "criterion": "S2",
        "description": "detect >=98% of 100+ seeded boundary faults",
        "threshold": {"min_total": 100, "min_detection_rate": 0.98},
        "mutants": {
            "total": total,
            "detected": detected_count,
            "detection_rate": rate,
            "missed": total - detected_count,
        },
        "cases": rows,
    }
    path = write_report("mutants.json", report)
    print(
        json.dumps({"mutants": report["mutants"]}, sort_keys=True)
        + f"\nwrote {path}"
    )
    return 0 if total >= 100 and rate >= 0.98 else 1


if __name__ == "__main__":
    raise SystemExit(main())
