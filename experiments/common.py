"""Shared helpers for docbleed gate experiments."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RUNTIME = ROOT / ".runtime"
REPORTS = ROOT / "reports"
FIXTURES = ROOT / "fixtures"
TMP = RUNTIME / "tmp"

RELEASE_VENV = {
    "4.57.6": "tf-4.57.6",
    "5.3.0": "tf-5.3.0",
    "5.15.1": "tf-5.15.1",
    "5.27.1": "tf-5.27.1",
}


def release_python(release: str) -> Path:
    vendor = RUNTIME / "venvs" / RELEASE_VENV[release] / "bin" / "python"
    if vendor.exists():
        return vendor
    project = ROOT / ".venv" / "bin" / "python"
    if project.exists():
        return project
    return Path(sys.executable)


def read_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def write_report(name: str, payload: Any) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def run_worker(tasks: dict, *, release: str, tag: str, timeout: int = 300) -> list[dict]:
    """Execute worker.py in the pinned venv for ``release`` and return results."""
    TMP.mkdir(parents=True, exist_ok=True)
    task_path = TMP / f"tasks-{tag}.json"
    out_path = TMP / f"out-{tag}.json"
    task_path.write_text(json.dumps(tasks, sort_keys=True), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(SRC)
    python = release_python(release)
    proc = subprocess.run(
        [str(python), str(ROOT / "experiments" / "worker.py"), str(task_path), str(out_path)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"worker failed for release {release} rc={proc.returncode}: "
            f"{proc.stderr[-500:]}"
        )
    data = json.loads(out_path.read_text(encoding="utf-8"))
    return list(data["results"])


def canonical_hash(value: Any) -> str:
    import hashlib

    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
