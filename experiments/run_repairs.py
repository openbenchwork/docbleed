#!/usr/bin/env python3
"""S5: verify the suggested fix in a fresh offline container for 3+ families."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import read_fixture, write_report  # noqa: E402

DEFAULT_IMAGE = "coldbuffer-runner:tf5.27.1-torch2.9.1"
REL_LIMIT = 1e-5


def _docker_image_id(image: str) -> str:
    proc = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def main() -> int:
    specs = read_fixture("repair_specs.json")
    image = os.environ.get("DOCBLEED_CONTAINER_IMAGE", DEFAULT_IMAGE)
    image_id = _docker_image_id(image)
    repairs: list[dict] = []
    for spec in specs:
        t0 = time.time()
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            "4g",
            "--cpus",
            "2",
            "-v",
            f"{ROOT}:/work:ro",
            "-w",
            "/work",
            "-e",
            "PYTHONPATH=/work/src",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            image,
            "python",
            "experiments/container_repair_probe.py",
            "--spec",
            "fixtures/repair_specs.json",
            "--family",
            str(spec["family"]),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        wall = time.time() - t0
        row: dict = {
            "id": spec["id"],
            "family": spec["family"],
            "fresh_container": True,
            "container_image": image,
            "container_image_id": image_id,
            "network_disabled": True,
            "memory_limit": "4g",
            "wall_s": round(wall, 3),
            "returncode": proc.returncode,
            "rel_error": None,
            "naive_rel_error": None,
            "rel_limit": REL_LIMIT,
            "passed": False,
        }
        try:
            data = json.loads(proc.stdout.strip())
            row.update(
                {
                    "unpacked_loss": data.get("unpacked_loss"),
                    "naive_packed_loss": data.get("naive_packed_loss"),
                    "fixed_packed_loss": data.get("fixed_packed_loss"),
                    "naive_rel_error": data.get("naive_rel_error"),
                    "rel_error": data.get("rel_error"),
                    "probe_torch": data.get("probe_torch"),
                    "probe_transformers": data.get("probe_transformers"),
                }
            )
            rel = data.get("rel_error")
            row["passed"] = bool(
                proc.returncode == 0
                and isinstance(rel, (int, float))
                and rel <= REL_LIMIT
                and data.get("fix_within_1e5") is True
            )
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            if proc.stderr:
                row["stderr_tail"] = proc.stderr[-200:]
        repairs.append(row)

    valid = [r for r in repairs if r["passed"]]
    rel_errors = [r["rel_error"] for r in valid if isinstance(r["rel_error"], (int, float))]
    report = {
        "criterion": "S5",
        "description": (
            "suggested boundary-safe fix brings packed loss within 1e-5 relative of "
            "unpacked for >=3 leaking families in a fresh container"
        ),
        "threshold": {
            "required_repairs": 3,
            "max_rel_error": REL_LIMIT,
            "fresh_container_per_family": True,
        },
        "repairs": repairs,
        "passed_repairs": len(valid),
        "max_rel_error": max(rel_errors) if rel_errors else None,
        "fresh_container_image": image,
        "fresh_container_image_id": image_id,
    }
    path = write_report("repairs.json", report)
    print(
        json.dumps(
            {
                "passed_repairs": len(valid),
                "total": len(repairs),
                "max_rel_error": report["max_rel_error"],
                "families": [
                    {
                        "family": r["family"],
                        "rel_error": r["rel_error"],
                        "naive_rel_error": r["naive_rel_error"],
                        "passed": r["passed"],
                        "returncode": r["returncode"],
                    }
                    for r in repairs
                ],
            },
            sort_keys=True,
        )
        + f"\nwrote {path}"
    )
    return 0 if len(valid) >= 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
