#!/usr/bin/env python3
"""S1: run the four cited reproductions with clean controls in pinned venvs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import read_fixture, run_worker, write_report  # noqa: E402

from docbleed.probes import LEAK_THRESHOLD  # noqa: E402


def main() -> int:
    specs = read_fixture("repro_specs.json")
    by_release: dict[str, list[dict]] = {}
    for spec in specs:
        by_release.setdefault(spec.get("release", "5.27.1"), []).append(spec)
    rows: list[dict] = []
    for release, tasks in sorted(by_release.items()):
        rows.extend(
            run_worker({"kind": "repro", "cases": tasks}, release=release, tag=f"repro-{release}")
        )
    reproduced_issues = sorted(
        r["issue"] for r in rows if r.get("leak") is True and r.get("control_leak") is False
    )
    report = {
        "criterion": "S1",
        "description": "reproduce >=3 of 4 cited leaks, each with a clean control",
        "threshold": {
            "required_reproduced": 3,
            "leak_delta_threshold": LEAK_THRESHOLD,
            "control_rule": "control_leak must be false",
        },
        "issues": [
            "transformers-50419",
            "rlinf-2045",
            "ms-swift-9618",
            "transformers-48256",
        ],
        "reproduced": len(reproduced_issues),
        "reproduced_issues": reproduced_issues,
        "repro": rows,
    }
    path = write_report("repro.json", report)
    print(
        json.dumps(
            {
                "reproduced": report["reproduced"],
                "issues": reproduced_issues,
                "rows": [
                    {
                        "id": r["id"],
                        "leak": r.get("leak"),
                        "control_leak": r.get("control_leak"),
                        "leak_delta": r.get("leak_delta"),
                        "control_delta": r.get("control_delta"),
                    }
                    for r in rows
                ],
            },
            sort_keys=True,
        )
    )
    print(f"wrote {path}")
    return 0 if report["reproduced"] >= 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
