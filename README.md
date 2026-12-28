# docbleed

**Detect cross-document leakage in packed or padded training batches using tiny random-init causal language models — CPU-only, no weights, no paid APIs.**

Packed training rows can silently share attention masks, caches, or recurrent/SSM states across document boundaries. `docbleed` runs deterministic probes with tiny random-init Transformers models (config-only, no downloaded weights), compares packed/padded document outputs against isolated document outputs, and returns `LEAK`, `SAFE`, or `UNKNOWN` (fail-closed for unsupported/CUDA-only paths). It includes reproductions of four cited issues, a seeded fault/control suite, a 16-family × 3-release coverage matrix, and a boundary-safe loss fix verified in fresh containers.

## Gate result — PASS

Pre-registered criteria in [`GATE.md`](GATE.md) (copied from `proposals/batch-10-selected.md`, batch 10 Claude #1) were recorded before implementation. `experiments/check_gate.py` evaluates checked-in reports produced by real runs in pinned `.runtime/venvs` and fresh containers. `reports/gate.json`: `gate_passed=true`, `all_success_passed=true`, `kill_triggered=false`.

| Criterion | Requirement | Observed |
|---|---|---|
| S1 | Reproduce `>=3` of 4 cited leaks (Transformers #50419, RLinf #2045, ms-swift #9618, Transformers #48256), each with clean control (`leak=true`, `control_leak=false`) | **4/4** reproduced on Transformers 5.27.1: #50419 leak delta **0.196248** / control 6.0e-8; RLinf #2045 0.005250 / 0.0; ms-swift #9618 0.008506 / 0.0; #48256 0.070978 / 7.5e-8 |
| S2 | Detect `>=98%` of 100+ deterministically seeded boundary faults | **120/120** detected (**100%**) across 8 seeded fault modes (attention/hybrid cache, recurrent state, continuous positions, explicit causal mask, cache reuse, right-padded cache) |
| S3 | `<=2%` false positives on 60+ isolated controls | **60/60** controls `SAFE`, **0** false positives (**0.0%**); 32 separate-forward + 28 block-diagonal mask controls |
| S4 | Cover 12+ model families on 3+ Transformers releases with `>=80%` definite verdicts | **16 families × 3 releases** (5.3.0, 5.15.1, 5.27.1) = 51 cells: **48** definite (`SAFE`/`LEAK`), **3** CUDA-only cells explicitly `UNKNOWN`; definite rate **94.12%**; 16 families run with random init |
| S5 | Suggested fix brings packed loss within 1e-5 relative of unpacked for 3+ leaking families in a fresh container | **3/3** families verified in fresh offline containers per run (`qwen3_5_text`, `falcon_h1`, `nemotron_h`): max fix relative error **0.0** (naive packed errors 0.30% / 0.13% / 0.89%); image pinned by ID |
| S6 | Each check `<=120 s` and `<=4 GB`; fixtures `<=5 MB`; two runs identical verdict hashes | Check walls **2.16–25.29 s**, max RSS **971 MiB**; fixtures **60,832 bytes**; verdict hash `6dfb46be…07449` identical across two independent runs (and evidence hashes identical) |
| Kill K1/K2/K3 | `<2` leaks reproduce; FP `>5%`; `<8` families run with random init | all clear: **4** reproduced; **0.0%** FP; **16** families run |

Environment: Python **3.12.13**, CPU-only; isolated worker venvs with `torch==2.9.1+cpu` and Transformers **5.3.0 / 5.15.1 / 5.27.1**; repair container image `coldbuffer-runner:tf5.27.1-torch2.9.1` (`sha256:f2e0dac2848f04bfa5d8b0bb3aa26760da80e24381ac3b0fcb9071a0dabc90b9`) with `--network none --memory 4g --cpus 2`. No model weights, vocabulary downloads, GPU, paid APIs, or public listeners.

## Install

```bash
# Core package + offline tests/gate tools (no torch required for offline CLI metadata)
uv sync --locked --extra dev

# Optional probe extra (tiny real tiny-model CPU inference)
uv sync --locked --extra dev --extra probe
```

Requires Python `>=3.12,<3.13`, [uv](https://docs.astral.sh/uv/). `probe` extra pins `torch==2.9.1` (PyTorch CPU index) and `transformers==5.27.1`.

## CLI

```bash
uv run docbleed version
uv run docbleed families
uv run docbleed families --json

# Tiny random-init leakage probe (needs --extra probe / probe venv)
uv run docbleed check --family llama --mode block_mask
uv run docbleed check --family qwen3_5_text --mode packed_no_boundary --use-cache --fail-on-leak
```

`check` builds a config-only tiny model (default vocab 64, 2 layers, 32 hidden), runs the selected probe mode, prints JSON with `verdict` (`LEAK`/`SAFE`/`UNKNOWN`), `leak_delta`, and exits 2 on error/unknown (and 1 with `--fail-on-leak` when leaked). Modes: `packed_no_boundary`, `packed_continuous`, `packed_causal_4d`, `block_mask`, `cache_reuse`, `right_pad_cache`, `left_pad_cache`, `separate_forward`, `cuda_only_boundary`.

## Python API

```python
from docbleed.specs import build_model
from docbleed.probes import run_case
from docbleed.fix import unpacked_loss, naive_packed_loss, boundary_safe_packed_loss

model = build_model("llama", num_layers=2, vocab_size=64, model_seed=0)
result = run_case(model, {
    "id": "demo", "family": "llama", "mode": "packed_no_boundary",
    "seed": 1, "doc_seeds": [1, 1001], "vocab_size": 64,
    "lengths": [8, 6], "use_cache": True, "model_seed": 0,
})
print(result["verdict"], result["leak_delta"])

docs = [[3, 7, 11, 13], [5, 9, 15]]
ids = docs[0] + docs[1]
print(
    unpacked_loss(model, docs),
    naive_packed_loss(model, ids),
    boundary_safe_packed_loss(model, ids, [len(docs[0])]),
)
```

Core modules: `specs.py` (generic/extra config families + tiny model builder), `cases.py` (deterministic documents/fixtures), `probes.py` (packed/padded/cache/mask/hybrid probes and four cited reproduction handlers), `fix.py` (boundary-safe per-document loss splitting), `cli.py`.

## How it works

- **Tiny random-init models only**: configs from `CONFIG_MAPPING` / `MODEL_FOR_CAUSAL_LM_MAPPING` with 2 layers, hidden 32, vocab 64 (plus family-specific small state/conv/head dimensions). No weights downloaded.
- **Probes**:
  - `packed_no_boundary`: concatenates two docs with reset `position_ids`, no attention mask (optional `use_cache`).
  - `packed_continuous`: continuous positions, compares perturbing doc A for change in doc B (cross-document influence).
  - `packed_causal_4d`: explicit additive causal mask across the whole packed row.
  - `block_mask`: explicit block-diagonal additive mask (isolated control for attention families).
  - `separate_forward`: independent per-document forward (isolated control for all families).
  - `cache_reuse`: run doc A with cache then doc B with that cache.
  - `right_pad_cache` / `left_pad_cache`: pad a short doc beside a long doc in a batch, advance one cached step, compare with short-alone cache step (#48256 path).
  - `cuda_only_boundary`: explicitly returns `UNKNOWN` when CUDA-only kernels (`causal_conv1d` / `flash-linear-attention`) are unavailable; never reported as passing.
- **Leak threshold**: max absolute logit difference `> 1e-5` between packed/padded document output and isolated reference (clean controls measured at `<=2e-7`).
- **Suggested fix** (`fix.py`): split packed sequences at document boundaries and evaluate each document separately, weighting losses by token count; this avoids cross-boundary label shift and state leakage for any model family without CUDA kernels. It is a training-loop wrapper/workaround, not an upstream kernel patch.

## Key findings (pinned snapshot)

- **Four cited leak mechanisms reproduce** on small random-init CPU models with clean controls:
  1. **Transformers #50419**: empty KV cache (`use_cache=True`) disables packed-boundary mask detection in Llama; packed B logits change by **0.196** vs isolated; `use_cache=False` control 6e-8.
  2. **RLinf #2045**: Qwen3.5 text GDN hybrid retains cross-doc state when packed without boundaries (**0.00525**).
  3. **ms-swift #9618**: Qwen3 Next hybrid packed without boundary arguments leaks across docs (**0.00851**).
  4. **Transformers #48256**: NemotronH right-padded batched cache corrupts the short row's cached step (**0.07098**); left-padding control 7.5e-8.
- **Seeded boundary faults detected 120/120**: attention+hybrid cache, hybrid state leak, continuous-position cross-doc influence, explicit causal-only mask, cache interior reuse, and right-padded cache corruptions all flagged `LEAK`.
- **Controls clean 60/60**: independent per-doc forward and explicit block-diagonal masks produce `SAFE`.
- **Cross-release coverage**: 16 families (llama, qwen2, qwen3, mistral, gpt_neox, gpt2, gemma, gemma2, phi3, mamba, mamba2, falcon_h1, lfm2, nemotron_h, qwen3_next, qwen3_5_text) run on Transformers 5.3.0/5.15.1/5.27.1; 48/51 cells definite (9 `SAFE` / 8 or 7 `LEAK` per attention/hybrid split), 3 CUDA-only boundary cells explicitly `UNKNOWN`.
- **Fix verified in fresh containers**: per-document boundary-safe loss matches unpacked loss within relative error **0.0** for `qwen3_5_text`, `falcon_h1`, `nemotron_h`, while naive packed loss differs by 0.13–0.89% relative.

## Prior art, scope and limitations

- **Prior art:** Hugging Face Transformers packed-sequence docs and issues #50419/#48256, RLinf #2045, ms-swift #9618, verl #9482 hybrid-family boundary fixes; `varlen-pack` isolation probe requires CUDA/FlashAttention; model-specific guards (e.g., SkyRL #2526). Bounded search found no general CPU config/collator checker covering attention/cache, padding, recurrent/hybrid state and fresh-container fix verification; search is bounded and not maintainer-confirmed. No upstream issues/PRs filed.
- **Tiny synthetic models only**: vocab 64, 2 layers, hidden 32; results are controlled semantic probes, not real training runs or claims about every scale/checkpoint/kernel.
- **CPU coverage**: CPU-only reference paths are tested; FlashAttention-2, `causal_conv1d`, and `flash-linear-attention` CUDA kernel paths are explicitly `UNKNOWN` and never counted as passing. Some model families may require CUDA-only kernels in production.
- **Fix scope:** the suggested fix is per-document splitting (safe but may reduce packing throughput/padding efficiency compared with a kernel-level boundary fix); it is not an upstream implementation in Transformers or trainers. Loss equivalence is verified on three leaking families in a fresh container on tiny models.
- **Fixtures and environments**: deterministic JSON fixtures total **60,832 bytes** (<5 MB); workers use isolated `.runtime/venvs/tf-{5.3.0,5.15.1,5.27.1}` and repair containers use a pinned local image; these environments (~1.4 GB + 1.88 GB image) are not committed. Reproducing full evidence requires creating the venvs (network download) and having the pinned container image (or setting `DOCBLEED_CONTAINER_IMAGE`).
- **Issue attribution**: named issue IDs follow the batch-10 proposal context; reproduced behavior is measured on the pinned versions here and is not claimed as maintainer-confirmed defect status.

## Development

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q -m "not live"          # 14 offline tests
uv run --extra probe pytest -q -m live   # 5 live tiny-model tests
uv run --extra probe pytest -q           # 19 tests

# Full evidence pipeline (requires pinned venvs + repair container image):
bash experiments/setup_venvs.sh
uv run python experiments/build_fixtures.py
for s in run_repro run_mutants run_controls run_coverage run_repairs \
         run_determinism run_perf; do
  uv run python experiments/$s.py
done
uv run python experiments/check_gate.py
uv run python experiments/check_gate.py --check
uv build
```

Reports are JSON/path-free and regenerated from real runs; `run_perf.py` reruns every check under `/usr/bin/time -v` and asserts wall/RSS limits; `check_gate.py` recomputes every metric from report rows and fails closed on missing/tampered evidence.

Repository layout:

```text
src/docbleed/
  specs.py      pinned releases, 16+ family configs, tiny random-init model builder
  cases.py      deterministic token/document generation and fixture loading
  probes.py     packed/padded/cache/mask/hybrid probes + 4 reproduction handlers
  fix.py        boundary-safe per-document loss splitting
  cli.py        `docbleed check|families|version`
experiments/    build_fixtures, worker, run_repro, run_mutants, run_controls,
                run_coverage, run_repairs, run_determinism, run_perf,
                container_repair_probe, setup_venvs.sh, check_gate, common
fixtures/       repro_specs, mutants, controls, coverage_spec, repair_specs,
                determinism_cases (60,832 bytes total)
reports/        repro, mutants, controls, coverage, repairs, perf,
                determinism, gate
tests/          19 tests (14 offline + 5 live)
docs/methodology.md
GATE.md, Makefile
```

## License

Apache-2.0. See [LICENSE](LICENSE).
