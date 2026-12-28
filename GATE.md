# docbleed — pre-registered release gate

Copied verbatim from `proposals/batch-10-selected.md` § docbleed on 2026-12-27
before any implementation. Thresholds are not weakened after seeing results.

## Pre-registered gate

### docbleed
- S1: reproduce >=3 of 4: Transformers #50419, RLinf #2045, ms-swift #9618, Transformers #48256, each with clean control (`leak=true`, `control_leak=false`).
- S2: detect >=98% of 100+ seeded boundary faults.
- S3: <=2% false positives on 60+ isolated controls.
- S4: cover 12+ model families on 3+ Transformers releases, >=80% definite verdicts.
- S5: suggested fix brings packed loss within 1e-5 relative of unpacked for 3+ leaking families in a fresh container.
- S6: each check <=120 s and <=4 GB; fixtures <=5 MB; two runs identical verdict hashes.
- Kill: <2 cited leaks reproduce; false positives >5%; <8 families run with random init.
- Tiny random-init models only; no model weights/paid APIs; CUDA-only paths explicitly UNKNOWN.

## Exact automated checks and pinned environment

Primary command (writes `reports/gate.json`, exits nonzero unless every success
criterion passes and no kill criterion triggers):

```bash
uv run python experiments/check_gate.py
```

`experiments/check_gate.py` computes every observed value from checked-in
evidence produced by real CPU runs in pinned isolated virtual environments
under ignored `.runtime/venvs/`:

| Criterion | Evidence artifact | Observed fields |
|---|---|---|
| S1 | `reports/repro.json` | `repro[].leak`, `repro[].control_leak` for the four cited issues (Transformers #50419, RLinf #2045, ms-swift #9618, Transformers #48256) |
| S2 | `reports/mutants.json` | `mutants.detected / mutants.total` over >=100 deterministically seeded boundary faults |
| S3 | `reports/controls.json` | `controls.false_positive_rate` over >=60 isolated controls |
| S4 | `reports/coverage.json` | `coverage.families`, `coverage.releases`, `coverage.definite_rate` (definite = SAFE or LEAK, not UNKNOWN) |
| S5 | `reports/repairs.json` | `repairs[].rel_error` for >=3 leaking families, each measured in a fresh container |
| S6 | `reports/perf.json`, `reports/determinism.json` | `perf.checks[].wall_s`, `perf.checks[].max_rss_bytes`, `fixtures.bytes`, `verdict_sha256` run 1 == run 2 |
| Kill K1 | `reports/repro.json` | count of reproduced cited leaks `>= 2` |
| Kill K2 | `reports/controls.json` | false positive rate `<= 5%` |
| Kill K3 | `reports/coverage.json` | families run with random init `>= 8` |

Pre-registered scope rules: tiny random-init models only (no downloaded
weights), no paid APIs, no GPU; CPU-only pinned Transformers/PyTorch versions
in isolated environments; any CUDA-only path (FlashAttention-2 backend,
`causal_conv1d` / `flash-linear-attention` kernels) is explicitly reported as
`UNKNOWN` and never as passing. Fixtures live under `fixtures/` and stay
<= 5 MB. Two independent runs of the verdict suite must produce identical
`verdict_sha256` values.

## Post-release (not gated)

Distribution, adoption, PyPI publishing, upstream issue/PR filing, stars and
third-party usage are post-release only and never affect `gate_passed`.
