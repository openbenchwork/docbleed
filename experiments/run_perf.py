#!/usr/bin/env python3
"""S6 performance: time each check script under /usr/bin/time -v."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import RUNTIME, write_report  # noqa: E402

WALL_LIMIT_S = 120.0
RSS_LIMIT_BYTES = 4 * 1024 * 1024 * 1024
SCRIPTS = [
    "run_repro.py",
    "run_mutants.py",
    "run_controls.py",
    "run_coverage.py",
    "run_repairs.py",
    "run_determinism.py",
]


def parse_time_log(text: str) -> tuple[float, int]:
    elapsed = None
    rss_kb = None
    m = re.search(r"Elapsed \(wall clock\) time.*?:\s*([0-9:.]+)", text)
    if m:
        parts = m.group(1).split(":")
        if len(parts) == 3:
            h, mi, s = parts
            elapsed = int(h) * 3600 + int(mi) * 60 + float(s)
        elif len(parts) == 2:
            mi, s = parts
            elapsed = int(mi) * 60 + float(s)
        else:
            elapsed = float(parts[0])
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    if m:
        rss_kb = int(m.group(1))
    if elapsed is None or rss_kb is None:
        raise ValueError("could not parse /usr/bin/time -v output")
    return float(elapsed), int(rss_kb)


def main() -> int:
    logs = RUNTIME / "tmp" / "perf"
    logs.mkdir(parents=True, exist_ok=True)
    checks = []
    for script in SCRIPTS:
        log_path = logs / f"{script}.time"
        out_path = logs / f"{script}.out"
        err_path = logs / f"{script}.err"
        if not Path("/usr/bin/time").exists():
            raise SystemExit("/usr/bin/time is required")
        cmd = [
            "/usr/bin/time",
            "-v",
            "-o",
            str(log_path),
            sys.executable,
            str(ROOT / "experiments" / script),
        ]
        with open(out_path, "wb") as out_f, open(err_path, "wb") as err_f:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                stdout=out_f,
                stderr=err_f,
                check=False,
                timeout=300,
            )
        wall_s, rss_kb = parse_time_log(log_path.read_text(encoding="utf-8", errors="replace"))
        rss_bytes = rss_kb * 1024
        checks.append(
            {
                "name": script,
                "wall_s": round(wall_s, 3),
                "max_rss_kb": rss_kb,
                "max_rss_bytes": rss_bytes,
                "returncode": proc.returncode,
                "within_time": wall_s <= WALL_LIMIT_S,
                "within_memory": rss_bytes <= RSS_LIMIT_BYTES,
            }
        )
        print(
            json.dumps(
                {
                    "name": script,
                    "wall_s": round(wall_s, 3),
                    "max_rss_mb": round(rss_bytes / (1024 * 1024), 1),
                    "returncode": proc.returncode,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    passed = all(
        c["within_time"] and c["within_memory"] and c["returncode"] == 0 for c in checks
    )
    report = {
        "criterion": "S6-perf",
        "limits": {
            "wall_s": WALL_LIMIT_S,
            "max_rss_bytes": RSS_LIMIT_BYTES,
        },
        "checks": checks,
        "all_within_limits": passed,
    }
    path = write_report("perf.json", report)
    print(f"wrote {path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
