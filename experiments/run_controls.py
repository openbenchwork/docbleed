#!/usr/bin/env python3
"""S3: <=2% false positives on 60+ isolated controls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import read_fixture, run_worker, write_report  # noqa: E402


def main() -> int:
    cases = read_fixture("controls.json")
    results = run_worker({"kind": "cases", "cases": cases}, release="5.27.1", tag="controls")
    by_id = {r["id"]: r for r in results}
    rows: list[dict] = []
    for case in cases:
        res = by_id.get(case["id"], {})
        verdict = res.get("verdict", "MISSING")
        false_positive = verdict == "LEAK"
        rows.append(
            {
                "id": case["id"],
                "family": case["family"],
                "mode": case["mode"],
                "seed": case["seed"],
                "expected_fault": False,
                "verdict": verdict,
                "leak_delta": res.get("leak_delta"),
                "false_positive": bool(false_positive),
                "error": res.get("error"),
            }
        )
    total = len(rows)
    fp = sum(1 for r in rows if r["false_positive"])
    rate = fp / total if total else 1.0
    report = {
        "criterion": "S3",
        "description": "<=2% false positives on 60+ isolated controls",
        "threshold": {"min_total": 60, "max_false_positive_rate": 0.02},
        "controls": {
            "total": total,
            "false_positives": fp,
            "false_positive_rate": rate,
        },
        "cases": rows,
    }
    path = write_report("controls.json", report)
    print(
        json.dumps({"controls": report["controls"]}, sort_keys=True)
        + f"\nwrote {path}"
    )
    return 0 if total >= 60 and rate <= 0.02 else 1


if __name__ == "__main__":
    raise SystemExit(main())
