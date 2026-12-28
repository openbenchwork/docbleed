# Methodology

## Question

Do packed or padded training batches leak information across document boundaries in a given causal LM family/config, and can a CPU-only tiny-model probe detect this before a GPU training run? The gate covers four cited leak reproductions, seeded boundary fault detection, isolated controls, cross-release family coverage, a boundary-safe fix verified in fresh containers, performance/fixture limits, and determinism.

## Tiny random-init models

- `docbleed.specs` pins three Transformers releases: **5.3.0**, **5.15.1**, **5.27.1** (plus a preinstalled 4.57.6 env not used by the gate scripts), each in an isolated venv under `.runtime/venvs/tf-<version>/` with `torch==2.9.1+cpu` and the matching `transformers`.
- Models are built from `CONFIG_MAPPING` / `MODEL_FOR_CAUSAL_LM_MAPPING` using only config dictionaries: generic vocab 64, hidden 32, intermediate 64, 2 layers, 4/2 attention heads, max positions 128; family-specific tiny state/conv/head dimensions in `EXTRA` (mamba, mamba2, falcon_h1, lfm2, qwen3_next, qwen3_5_text, nemotron_h, etc.). No weights are downloaded; `torch.manual_seed(model_seed)` before constructing the eval-mode model makes initial weights deterministic.
- `layer_types` patterns are repeated/truncated to `num_hidden_layers` for hybrid families. Document tokens are generated with Python `random.Random(seed)` in `[1, vocab-1]` (0 reserved for padding).

## Probes (`src/docbleed/probes.py`)

All probes compare a packed/padded document's logits against an isolated per-document forward reference on the same model. `leak_delta = max(abs(logit_packed - logit_isolated))` over the packed document's sequence and vocab; verdict is `LEAK` if `leak_delta > 1e-5`, `SAFE` otherwise, and `UNKNOWN` on unsupported/CUDA-only paths/errors. Clean controls measured at <=2e-7 in tests/probes.

Probe modes:

- `packed_no_boundary`: concatenates A+B with reset `position_ids` and `attention_mask=None`; `use_cache` true/false. With Transformers 5.x attention families, `use_cache=True` creates an empty cache that disables packed masking (#50419), while `use_cache=False` can still be safe; recurrent/hybrid families leak even without cache because position reset alone does not reset state.
- `packed_continuous`: continuous positions 0..L-1, no mask; runs packed with A and with alternate A' and measures change in B logits (cross-doc causality), isolating boundary leakage from position shift.
- `packed_causal_4d`: reset positions plus an explicit lower-triangular additive causal mask spanning the whole packed row (no document block isolation).
- `block_mask`: explicit block-diagonal additive mask (only within-document causal edges) with reset positions, no cache; used as isolated controls for attention-only families.
- `separate_forward`: independent per-document forward; isolated control for any family.
- `cache_reuse`: run A with `use_cache=True`, then run B using A's cache; compare to isolated B.
- `right_pad_cache` / `left_pad_cache`: batch short doc A padded on the chosen side beside longer doc B with attention mask; get cached next-token logits for A, advance one cached step, compare with the A-alone cache step (#48256).
- `cuda_only_boundary`: if `causal_conv1d`/`fla` kernels are absent, returns `UNKNOWN` with explicit error text; never returns SAFE/LEAK on CPU fallback. If kernels were present, it would run boundary-argument forward.

## Cited reproductions (S1)

`experiments/run_repro.py` runs `fixtures/repro_specs.json` in the pinned 5.27.1 venv via `experiments/worker.py`. Each issue has a clean control:

1. **Transformers #50419** (`transformers-50419`, llama): packed A(8)+B(6) reset positions; leak = `use_cache=True` vs isolated B; control = `use_cache=False` vs isolated B. Observed leak 0.196248, control 5.96e-8.
2. **RLinf #2045** (`rlinf-2045`, qwen3_5_text hybrid full_attention+linear_attention): packed reset positions `use_cache=False` vs isolated; control separate per-doc forward. Observed 0.0052499, control 0.0.
3. **ms-swift #9618** (`ms-swift-9618`, qwen3_next hybrid): same packed-reset probe; control separate forward. Observed 0.0085055, control 0.0.
4. **Transformers #48256** (`transformers-48256`, nemotron_h): right-pad cached step vs clean short-alone cached step; control left-pad cached step. Observed right 0.070978, left 7.45e-8.

Gate requires >=3 rows with `leak=true` and `control_leak=false`; all 4 pass.

## Fixtures and seeded faults/controls (S2/S3)

`experiments/build_fixtures.py` deterministically writes six JSON files (total 60,832 bytes):

- `mutants.json`: 120 seeded boundary faults across 8 labels (15 each): `cache_empty_attention` (attention family, packed reset, use_cache=True), `cache_empty_hybrid`, `state_leak_hybrid` (use_cache=False), `continuous_pos_attention`, `causal_4d_attention`, `cache_reuse_attention`, `right_pad_nemotron`, `right_pad_nemotron_alt` (varied seed ranges/lengths). Each case stores id/family/mode/seed/doc seeds/vocab/lengths/expected_fault=true.
- `controls.json`: 60 isolated controls: 32 `separate_forward` across all 16 families + 28 `block_mask` across 9 attention-only families; expected_fault=false.
- `coverage_spec.json`: releases `[5.3.0, 5.15.1, 5.27.1]`, 16 families, seed 20261228, mode `packed_no_boundary` use_cache=False, lengths [8,6], plus a `cuda_only_boundary` unknown probe for qwen3_5_text.
- `repro_specs.json`, `repair_specs.json` (3 hybrid families), `determinism_cases.json` (12 selected mutant/control cases).

Workers cache built models by `(family, num_layers, vocab_size, model_seed, overrides)` within a process; cases are evaluated with real forward passes (`torch.no_grad`). Verdicts are computed from model outputs, not labels. `run_mutants.py` writes `reports/mutants.json` with `mutants.{total,detected,detection_rate}` and per-case rows; `run_controls.py` writes `reports/controls.json` with `controls.{total,false_positives,false_positive_rate}` and rows. Gate recomputes rates from rows and checks threshold 98% / 2%.

## Cross-release coverage (S4)

`run_coverage.py` launches a worker in each of the three pinned venvs for the 16 families plus one `cuda_only_boundary` cell per release (51 cells total). Definite cells are SAFE/LEAK; UNKNOWN cells are excluded from definite rate but retained in matrix and verified to all be UNKNOWN. Observed 48/51 definite (94.12%), 16 families, 3 releases; per release 9 SAFE + 8/8/7 LEAK + 1 UNKNOWN (`qwen3_5` boundary CUDA-only path). `coverage.families` counts distinct families with definite verdicts (16); `families_run_random_init` counts all families run (16). Gate requires families>=12, releases>=3, definite_rate>=0.80 and all cuda-only cells UNKNOWN. Kill K3 triggers if families run <8.

## Fresh-container fix verification (S5)

`docbleed.fix` provides `unpacked_loss`, `naive_packed_loss`, and `boundary_safe_packed_loss(model, input_ids, boundaries)` which slices packed ids at boundaries, evaluates each document independently with `use_cache=False`, and combines per-token causal LM losses weighted by token count.

`experiments/run_repairs.py` runs `experiments/container_repair_probe.py` once per family (3 specs) using:

```
docker run --rm --network none --memory 4g --cpus 2 \
  -v <project>:/work:ro -w /work -e PYTHONPATH=/work/src \
  -e PYTHONDONTWRITEBYTECODE=1 \
  coldbuffer-runner:tf5.27.1-torch2.9.1 \
  python experiments/container_repair_probe.py \
    --spec fixtures/repair_specs.json --family <family>
```

The pinned image (`sha256:f2e0dac...b90b9`) provides Python 3.12, torch 2.9.1+cpu and Transformers 5.27.1; each `docker run --rm` is a fresh offline container. For families `qwen3_5_text`, `falcon_h1`, `nemotron_h`, probe computes unpacked loss, naive packed loss, and boundary-safe fixed loss, reporting relative errors. Observed fix relative error 0.0 for all 3; naive errors 0.00301 / 0.00132 / 0.00888. Gate requires >=3 passed fresh-container repairs with `rel_error <= 1e-5` and `network_disabled=true`.

## Performance, fixtures, determinism (S6)

- `run_perf.py` runs the six check scripts sequentially under `/usr/bin/time -v` and parses wall seconds/max RSS, writing `reports/perf.json` (`checks[].wall_s`, `max_rss_bytes`, `returncode`, limits 120 s / 4 GiB). Observed walls 2.16–25.29 s; max RSS 971 MiB.
- `run_determinism.py` runs a 12-case verdict suite twice in independent worker subprocesses, hashes sorted `{id, verdict}` records canonically (`verdict_sha256_run1/run2`) and rounded-delta evidence hashes, and measures actual fixture bytes (`fixtures.bytes`) against the 5 MiB limit. Observed hashes equal (`6dfb46be…07449`), evidence hashes equal, fixtures 60,832 bytes.
- `check_gate.py` recomputes all observed metrics from report rows and the actual fixtures directory size, writes `reports/gate.json` with evidence SHA-256s, fails closed on missing/tampered evidence, and supports `--check`. Kills: K1 reproduced<2; K2 FP>5%; K3 families run<8.

## Determinism, environment and limitations

- Deterministic seeds (Python `random.Random` for tokens, `torch.manual_seed` for model init), sorted report JSON, no timestamps/local paths; independent worker subprocesses produce identical verdict hashes.
- Tiny random-init CPU models only (no real model weights, GPU, server, paid APIs). Non-attention/recurrent state and CPU fallback behavior can differ from CUDA kernels; CUDA-only paths are explicitly `UNKNOWN`.
- `repro_specs` issue labels follow the batch-10 proposal context; reproductions measure real behavior on pinned versions, not maintainer-confirmed defect status.
- Full evidence requires isolated `.runtime/venvs` (created by `experiments/setup_venvs.sh`, network download) and the pinned repair container image (or `DOCBLEED_CONTAINER_IMAGE` equivalent), neither committed. CI verifies offline tests, gate freshness/build, and live tests in the project `.venv` with the probe extra; it does not rerun the 4-venv/container matrix.
