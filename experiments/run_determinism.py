#!/usr/bin/env python3
"""S6: two independent verdict-suite runs must have identical verdict hashes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import canonical_hash, read_fixture, run_worker, write_report  # noqa: E402

FIXTURE_LIMIT = 5 * 1024 * 1024


def main() -> int:
    cases = read_fixture("determinism_cases.json")
    run1 = run_worker(
        {"kind": "cases", "cases": cases}, release="5.27.1", tag="determinism-run1"
    )
    run2 = run_worker(
        {"kind": "cases", "cases": cases}, release="5.27.1", tag="determinism-run2"
    )
    verdicts1 = sorted(
        ({"id": r.get("id"), "verdict": r.get("verdict")} for r in run1),
        key=lambda x: str(x["id"]),
    )
    verdicts2 = sorted(
        ({"id": r.get("id"), "verdict": r.get("verdict")} for r in run2),
        key=lambda x: str(x["id"]),
    )
    h1 = canonical_hash(verdicts1)
    h2 = canonical_hash(verdicts2)
    evidence1 = canonical_hash(
        sorted(
            (
                {
                    "id": r.get("id"),
                    "verdict": r.get("verdict"),
                    "leak_delta": round(float(r["leak_delta"]), 8)
                    if isinstance(r.get("leak_delta"), (int, float))
                    else None,
                }
                for r in run1
            ),
            key=lambda x: str(x["id"]),
        )
    )
    evidence2 = canonical_hash(
        sorted(
            (
                {
                    "id": r.get("id"),
                    "verdict": r.get("verdict"),
                    "leak_delta": round(float(r["leak_delta"]), 8)
                    if isinstance(r.get("leak_delta"), (int, float))
                    else None,
                }
                for r in run2
            ),
            key=lambda x: str(x["id"]),
        )
    )
    fixtures_dir = ROOT / "fixtures"
    fixture_bytes = (
        sum(p.stat().st_size for p in fixtures_dir.rglob("*") if p.is_file())
        if fixtures_dir.is_dir()
        else 0
    )
    report = {
        "criterion": "S6-determinism",
        "verdict_sha256_run1": h1,
        "verdict_sha256_run2": h2,
        "verdict_sha256_identical": h1 == h2,
        "evidence_sha256_run1": evidence1,
        "evidence_sha256_run2": evidence2,
        "evidence_sha256_identical": evidence1 == evidence2,
        "cases": len(cases),
        "fixtures": {
            "bytes": fixture_bytes,
            "limit_bytes": FIXTURE_LIMIT,
            "within_limit": fixture_bytes <= FIXTURE_LIMIT,
        },
        "results_run1": run1,
        "results_run2": run2,
    }
    path = write_report("determinism.json", report)
    print(
        json.dumps(
            {
                "verdict_sha256_run1": h1,
                "verdict_sha256_run2": h2,
                "identical": h1 == h2,
                "evidence_identical": evidence1 == evidence2,
                "fixture_bytes": fixture_bytes,
                "cases": len(cases),
            },
            sort_keys=True,
        )
        + f"\nwrote {path}"
    )
    ok = h1 == h2 and fixture_bytes <= FIXTURE_LIMIT and len(cases) > 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
