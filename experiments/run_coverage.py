#!/usr/bin/env python3
"""S4: coverage matrix across 3 pinned Transformers releases and >=12 families."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import read_fixture, run_worker, write_report  # noqa: E402


def main() -> int:
    spec = read_fixture("coverage_spec.json")
    rows: list[dict] = []
    for release in spec["releases"]:
        tasks = []
        for family in spec["families"]:
            tasks.append(
                {
                    "id": f"cov-{release}-{family}",
                    "family": family,
                    "mode": spec["mode"],
                    "seed": spec["seed"],
                    "doc_seeds": [spec["seed"], spec["seed"] + 1000],
                    "vocab_size": spec["vocab_size"],
                    "lengths": spec["lengths"],
                    "use_cache": spec["use_cache"],
                    "model_seed": spec["model_seed"],
                }
            )
        unknown_probe = spec["unknown_probe"]
        tasks.append(
            {
                "id": f"cov-{release}-cuda-only",
                "family": unknown_probe["family"],
                "mode": unknown_probe["mode"],
                "seed": unknown_probe["seed"],
                "doc_seeds": [unknown_probe["seed"], unknown_probe["seed"] + 1000],
                "vocab_size": 64,
                "lengths": unknown_probe["lengths"],
                "use_cache": unknown_probe["use_cache"],
                "model_seed": 0,
            }
        )
        results = run_worker(
            {"kind": "cases", "cases": tasks}, release=release, tag=f"coverage-{release}"
        )
        for res in results:
            rows.append(
                {
                    "id": res.get("id"),
                    "release": release,
                    "family": res.get("family"),
                    "mode": res.get("mode"),
                    "verdict": res.get("verdict"),
                    "leak_delta": res.get("leak_delta"),
                    "error": res.get("error"),
                }
            )
    definite = [r for r in rows if r["verdict"] in ("SAFE", "LEAK")]
    unknown = [r for r in rows if r["verdict"] == "UNKNOWN"]
    families = sorted({str(r["family"]) for r in definite})
    releases = sorted({str(r["release"]) for r in definite})
    families_run = sorted({str(r["family"]) for r in rows})
    cuda_only = [r for r in rows if r["mode"] == "cuda_only_boundary"]
    definite_rate = len(definite) / len(rows) if rows else 0.0
    report = {
        "criterion": "S4",
        "description": "cover >=12 families on >=3 releases with >=80% definite verdicts",
        "threshold": {
            "min_families": 12,
            "min_releases": 3,
            "min_definite_rate": 0.80,
        },
        "coverage": {
            "families": len(families),
            "family_names": families,
            "releases": len(releases),
            "release_names": releases,
            "cells": len(rows),
            "definite_cells": len(definite),
            "unknown_cells": len(unknown),
            "definite_rate": definite_rate,
            "families_run_random_init": len(families_run),
            "families_run_names": families_run,
            "cuda_only_unknown_count": sum(
                1 for r in cuda_only if r["verdict"] == "UNKNOWN"
            ),
            "cuda_only_all_unknown": bool(cuda_only)
            and all(r["verdict"] == "UNKNOWN" for r in cuda_only),
            "cuda_only_total": len(cuda_only),
        },
        "matrix": rows,
    }
    path = write_report("coverage.json", report)
    print(
        json.dumps(
            {
                k: v
                for k, v in report["coverage"].items()
                if k not in ("family_names", "release_names", "families_run_names")
            },
            sort_keys=True,
        )
        + f"\nwrote {path}"
    )
    cov = report["coverage"]
    ok = (
        cov["families"] >= 12
        and cov["releases"] >= 3
        and cov["definite_rate"] >= 0.80
        and cov["cuda_only_all_unknown"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
