# Changelog

## [0.1.0] - 2026-12-28

Initial public release.

### Added

- Config-only tiny random-init model builder for 16+ Transformers causal-LM
  families across pinned releases 5.3.0 / 5.15.1 / 5.27.1.
- Deterministic document generator and six fixture files (repro specs, 120 seeded
  boundary faults, 60 isolated controls, coverage spec, 3 repair specs, 12
  determinism cases; 60,832 bytes total).
- Boundary probes: packed reset/no-mask (with/without cache), continuous-position
  perturbation, explicit causal 4D mask, block-diagonal mask control, separate
  forward control, cache reuse, left/right padded cache, and explicit CUDA-only
  UNKNOWN path.
- Four cited leak reproduction handlers (Transformers #50419, RLinf #2045,
  ms-swift #9618, Transformers #48256) each with clean control.
- Boundary-safe per-document loss split fix (`boundary_safe_packed_loss`) plus
  unpacked/naive packed loss helpers.
- CLI `docbleed check|families|version` and Python API.
- Pre-registered gate evidence and scripts: 4/4 reproductions (deltas
  0.196/0.0053/0.0085/0.071 with controls <=7.5e-8); 120/120 mutants detected;
  0/60 control false positives; 16 families × 3 releases (48/51 definite, 3
  CUDA-only UNKNOWN); 3/3 fresh-container repairs with relative error 0.0;
  perf walls 2.16–25.29 s and peak RSS 971 MiB; fixtures 60,832 bytes;
  identical verdict/evidence hashes across two runs; K1–K3 clear.
- 19 tests (14 offline + 5 live), docs/methodology, Makefile, pinned setup script,
  CI offline + live jobs.
