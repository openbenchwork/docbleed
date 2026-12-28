# AGENTS.md — docbleed

## Project

Detect cross-document leakage in packed/padded causal-LM training batches using
tiny random-init Transformers models; four cited reproductions, seeded fault and
control suites, cross-release family coverage, fresh-container boundary-safe fix
verification, and deterministic CPU evidence. Public repo `openbenchwork/docbleed`
(Apache-2.0), Python 3.12.13.

## Rules

- Work only in this repo. Tiny random-init models only; no downloaded weights,
  GPU, paid APIs, secrets, public listeners, or upstream issue/PR filing.
- Pre-registered gate is `GATE.md` (copied from batch-10-selected). Never weaken
  S1–S6/K1–K3. Reports must come from real runs of `experiments/*.py`; never
  hardcode expected values. `check_gate.py` recomputes rows and fails closed.
- Keep checked-in reports path/timestamp-free; persistent envs/artifacts/temp logs
  live under ignored `.runtime/`. Workers use isolated `.runtime/venvs/tf-<ver>`
  (`5.3.0`, `5.15.1`, `5.27.1`); repair checks run fresh offline Docker containers
  (`DOCBLEED_CONTAINER_IMAGE`, default `coldbuffer-runner:tf5.27.1-torch2.9.1`).
  Never leave containers running; use `--rm`, sequential runs, low priority.
- CUDA-only kernel paths (`causal_conv1d`, `flash-linear-attention`) must remain
  explicitly `UNKNOWN`, never SAFE/LEAK on CPU fallback.

## Commands

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q -m "not live"          # 14 offline tests
uv run --extra probe pytest -q -m live   # 5 live tiny-model tests
uv run --extra probe pytest -q           # 19 tests
uv run python experiments/check_gate.py --check
uv build

# Full evidence (needs .runtime/venvs and repair container image):
bash experiments/setup_venvs.sh
uv run python experiments/build_fixtures.py
for s in run_repro run_mutants run_controls run_coverage run_repairs \
         run_determinism run_perf; do uv run python experiments/$s.py; done
uv run python experiments/check_gate.py
uv run python experiments/check_gate.py --check
```

## Snapshot

S1 4/4 cited leaks with control_leak=false; S2 120/120 mutants; S3 0/60 control
FP; S4 16 families × 3 releases, 48/51 definite (94.12%), 3 CUDA-only UNKNOWN;
S5 3/3 fresh-container repairs rel_error 0.0 (naive 0.13–0.89%); S6 walls
2.16–25.29s / max RSS 971MiB / fixtures 60,832B / identical verdict+evidence
hashes. K1–K3 clear. CI main/tag evidence tracked in workspace ledger after release.
