#!/usr/bin/env python3
"""Subprocess worker that executes probe cases in one pinned environment."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

warnings.filterwarnings("ignore")


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: worker.py TASKS_JSON OUT_JSON", file=sys.stderr)
        return 2
    tasks_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    payload = json.loads(tasks_path.read_text(encoding="utf-8"))
    kind = payload.get("kind", "cases")
    items = payload.get("cases", [])

    # Import transformers lazily inside the pinned worker environment.
    from docbleed.probes import run_case, run_repro_task
    from docbleed.specs import build_model

    results: list[dict] = []
    if kind == "repro":
        for item in items:
            results.append(run_repro_task(item, build_model_fn=build_model))
    elif kind == "cases":
        cache: dict[str, object] = {}
        for case in items:
            model_key = json.dumps(
                {
                    "family": case.get("family"),
                    "num_layers": case.get("num_layers", 2),
                    "vocab_size": case.get("vocab_size", 64),
                    "model_seed": case.get("model_seed", 0),
                    "overrides": case.get("overrides") or {},
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            if model_key not in cache:
                try:
                    cache[model_key] = build_model(
                        str(case.get("family")),
                        num_layers=int(case.get("num_layers", 2)),
                        vocab_size=int(case.get("vocab_size", 64)),
                        model_seed=int(case.get("model_seed", 0)),
                        overrides=case.get("overrides"),
                    )
                except Exception as exc:  # noqa: BLE001
                    cache[model_key] = exc
            model = cache[model_key]
            if isinstance(model, Exception):
                results.append(
                    {
                        "id": case.get("id"),
                        "family": case.get("family"),
                        "mode": case.get("mode"),
                        "threshold": None,
                        "verdict": "UNKNOWN",
                        "leak_delta": None,
                        "error": f"{type(model).__name__}: {model}"[:280],
                    }
                )
            else:
                results.append(run_case(model, case))
    else:
        print(f"unknown task kind {kind!r}", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"kind": kind, "results": results}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
