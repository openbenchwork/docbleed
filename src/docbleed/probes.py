"""Real tiny-model boundary probes and cited reproduction checks."""

from __future__ import annotations

import re
from typing import Any

from .cases import case_docs, tokens_for
from .specs import ROOT, build_model

LEAK_THRESHOLD = 1e-5
CROSS_GRAD_THRESHOLD = 1e-4


def _safe_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\n", " ")
    text = text.replace(str(ROOT), ".")
    text = re.sub(r"/home/[^\s:'\"]+", "<path>", text)
    return text[:280]


def _maxdiff(a, b) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _tensor(seq: list[int]):
    import torch

    return torch.tensor([list(seq)], dtype=torch.long)


def _isolated_logits(model, tokens: list[int]):
    import torch

    ids = _tensor(tokens)
    pos = torch.arange(len(tokens), dtype=torch.long)[None]
    with torch.no_grad():
        out = model(input_ids=ids, position_ids=pos, use_cache=False)
    return out.logits[0]


def _forward(
    model,
    tokens: list[int],
    *,
    positions: list[int] | None = None,
    attention_mask=None,
    use_cache: bool = False,
    past_key_values=None,
):
    import torch

    ids = _tensor(tokens)
    if positions is None:
        positions = list(range(len(tokens)))
    pos = torch.tensor([positions], dtype=torch.long)
    kw: dict[str, Any] = {
        "input_ids": ids,
        "position_ids": pos,
        "use_cache": use_cache,
    }
    if attention_mask is not None:
        kw["attention_mask"] = attention_mask
    if past_key_values is not None:
        kw["past_key_values"] = past_key_values
    with torch.no_grad():
        return model(**kw)


def _block_diag_mask(len_a: int, len_b: int):
    import torch

    total = len_a + len_b
    mask = torch.full(
        (1, 1, total, total), torch.finfo(torch.float32).min, dtype=torch.float32
    )
    for i in range(total):
        for j in range(total):
            if i >= j and ((i < len_a) == (j < len_a)):
                mask[0, 0, i, j] = 0.0
    return mask


def _causal_mask(total: int):
    import torch

    mask = torch.full(
        (1, 1, total, total), torch.finfo(torch.float32).min, dtype=torch.float32
    )
    for i in range(total):
        for j in range(i + 1):
            mask[0, 0, i, j] = 0.0
    return mask


def _pad_cache_delta(model, short: list[int], long: list[int], side: str) -> float:
    import torch

    ls, ll = len(short), len(long)
    if ll <= ls:
        raise ValueError("pad_cache probe requires longer second document")
    with torch.no_grad():
        out_clean = model(
            input_ids=_tensor(short),
            position_ids=torch.arange(ls, dtype=torch.long)[None],
            use_cache=True,
        )
        nxt = int(out_clean.logits[0, -1].argmax().item())
        step_clean = model(
            input_ids=_tensor([nxt]),
            position_ids=torch.tensor([[ls]], dtype=torch.long),
            past_key_values=out_clean.past_key_values,
            use_cache=True,
        )
        ref = step_clean.logits[0, -1].float()

        ids = torch.zeros((2, ll), dtype=torch.long)
        mask = torch.zeros((2, ll), dtype=torch.long)
        if side == "right":
            ids[0, :ls] = torch.tensor(short, dtype=torch.long)
            mask[0, :ls] = 1
        else:
            ids[0, ll - ls :] = torch.tensor(short, dtype=torch.long)
            mask[0, ll - ls :] = 1
        ids[1] = torch.tensor(long, dtype=torch.long)
        mask[1] = 1
        out_batch = model(input_ids=ids, attention_mask=mask, use_cache=True)
        row1_next = int(out_batch.logits[1, -1].argmax().item())
        ext_mask = torch.cat([mask, torch.ones((2, 1), dtype=torch.long)], dim=1)
        step_batch = model(
            input_ids=torch.tensor([[nxt], [row1_next]], dtype=torch.long),
            past_key_values=out_batch.past_key_values,
            attention_mask=ext_mask,
            use_cache=True,
        )
        got = step_batch.logits[0, -1].float()
    return _maxdiff(ref, got)


def _repro_50419(model, case: dict[str, Any]) -> dict[str, Any]:
    a, b = case_docs(case)
    na, nb = len(a), len(b)
    ids = a + b
    pos = list(range(na)) + list(range(nb))
    alone = _isolated_logits(model, b)
    leak_logits = _forward(model, ids, positions=pos, use_cache=True).logits[0, na:]
    control_logits = _forward(model, ids, positions=pos, use_cache=False).logits[0, na:]
    leak_delta = _maxdiff(alone, leak_logits)
    control_delta = _maxdiff(alone, control_logits)
    details = {"mechanism": "empty_kv_cache_disables_packed_mask_detection"}
    return {
        "leak_delta": leak_delta,
        "control_delta": control_delta,
        "control_method": "packed_use_cache_false",
        "details": details,
    }


def _repro_packed_hybrid(model, case: dict[str, Any]) -> dict[str, Any]:
    a, b = case_docs(case)
    na = len(a)
    ids = a + b
    pos = list(range(na)) + list(range(len(b)))
    alone = _isolated_logits(model, b)
    ref = _isolated_logits(model, b)
    packed = _forward(model, ids, positions=pos, use_cache=False).logits[0, na:]
    # Clean control: independent per-document forward (no packed state sharing).
    control_logits = _isolated_logits(model, b)
    return {
        "leak_delta": _maxdiff(alone, packed),
        "control_delta": _maxdiff(ref, control_logits),
        "control_method": "separate_forward_per_document",
        "details": {"mechanism": "packed_boundaries_not_isolated_by_recurrent_state"},
    }


def _repro_48256(model, case: dict[str, Any]) -> dict[str, Any]:
    a, b = case_docs(case)
    # Make sure the second document is longer for padding.
    if len(b) <= len(a):
        b = tokens_for(int(case.get("seed", 0)) + 9000, len(a) + 4, int(case.get("vocab_size", 64)))
    right_delta = _pad_cache_delta(model, a, b, "right")
    left_delta = _pad_cache_delta(model, a, b, "left")
    return {
        "leak_delta": float(right_delta),
        "control_delta": float(left_delta),
        "control_method": "left_padding_cache",
        "details": {"mechanism": "right_padding_corrupts_recurrent_cache"},
    }


REPRO_HANDLERS = {
    "transformers-50419": (_repro_50419, "llama"),
    "rlinf-2045": (_repro_packed_hybrid, "qwen3_5_text"),
    "ms-swift-9618": (_repro_packed_hybrid, "qwen3_next"),
    "transformers-48256": (_repro_48256, "nemotron_h"),
}


def run_repro_task(case: dict[str, Any], build_model_fn=build_model) -> dict[str, Any]:
    issue = str(case["issue"])
    handler_and_family = REPRO_HANDLERS.get(issue)
    base = {
        "id": case.get("id", issue),
        "issue": issue,
        "release": case.get("release", "5.27.1"),
        "family": case.get("family"),
        "leak": False,
        "control_leak": False,
        "threshold": LEAK_THRESHOLD,
    }
    if handler_and_family is None:
        base["error"] = f"unknown issue {issue!r}"
        return base
    handler, default_family = handler_and_family
    family = str(case.get("family", default_family))
    base["family"] = family
    try:
        model = build_model_fn(
            family,
            num_layers=int(case.get("num_layers", 2)),
            vocab_size=int(case.get("vocab_size", 64)),
            model_seed=int(case.get("model_seed", 0)),
            overrides=case.get("overrides"),
        )
        out = handler(model, case)
        leak_delta = float(out["leak_delta"])
        control_delta = float(out["control_delta"])
        base.update(
            {
                "leak_delta": leak_delta,
                "control_delta": control_delta,
                "control_method": out.get("control_method"),
                "details": out.get("details", {}),
                "leak": bool(leak_delta > LEAK_THRESHOLD),
                "control_leak": bool(control_delta > LEAK_THRESHOLD),
            }
        )
    except Exception as exc:  # noqa: BLE001 - fail closed into an error row
        base["error"] = _safe_error(exc)
    return base


def run_case(model, case: dict[str, Any]) -> dict[str, Any]:
    """Run one generic boundary case and return its verdict."""
    a, b = case_docs(case)
    na, nb = len(a), len(b)
    ids = a + b
    pos_reset = list(range(na)) + list(range(nb))
    mode = str(case.get("mode", "packed_no_boundary"))
    base: dict[str, Any] = {
        "id": case.get("id"),
        "family": case.get("family"),
        "mode": mode,
        "threshold": LEAK_THRESHOLD,
        "verdict": "UNKNOWN",
        "leak_delta": None,
        "error": None,
    }
    try:
        if mode == "separate_forward":
            alone = _isolated_logits(model, b)
            again = _isolated_logits(model, b)
            delta = _maxdiff(alone, again)
        elif mode == "block_mask":
            mask = _block_diag_mask(na, nb)
            out = _forward(
                model, ids, positions=pos_reset, attention_mask=mask, use_cache=False
            )
            delta = _maxdiff(_isolated_logits(model, b), out.logits[0, na:])
        elif mode == "packed_no_boundary":
            use_cache = bool(case.get("use_cache", False))
            out = _forward(
                model, ids, positions=pos_reset, use_cache=use_cache
            )
            delta = _maxdiff(_isolated_logits(model, b), out.logits[0, na:])
        elif mode == "packed_continuous":
            positions = list(range(na + nb))
            a_alt = tokens_for(int(case.get("seed", 0)) + 777, na, int(case.get("vocab_size", 64)))
            out1 = _forward(model, a + b, positions=positions, use_cache=False)
            out2 = _forward(model, a_alt + b, positions=positions, use_cache=False)
            delta = _maxdiff(out1.logits[0, na:], out2.logits[0, na:])
        elif mode == "packed_causal_4d":
            mask = _causal_mask(na + nb)
            out = _forward(
                model, ids, positions=pos_reset, attention_mask=mask, use_cache=False
            )
            delta = _maxdiff(_isolated_logits(model, b), out.logits[0, na:])
        elif mode == "cache_reuse":
            out_a = _forward(model, a, use_cache=True)
            out_b = _forward(
                model,
                b,
                positions=list(range(nb)),
                use_cache=True,
                past_key_values=out_a.past_key_values,
            )
            delta = _maxdiff(_isolated_logits(model, b), out_b.logits[0])
        elif mode in ("right_pad_cache", "left_pad_cache"):
            side = "right" if mode == "right_pad_cache" else "left"
            delta = _pad_cache_delta(model, a, b, side)
        elif mode == "cuda_only_boundary":
            # This path is only meaningful with CUDA-only kernels. On CPU-only
            # installs it is explicitly UNKNOWN and never reported as passing.
            import importlib.util

            kernel_available = (
                importlib.util.find_spec("causal_conv1d") is not None
                and importlib.util.find_spec("fla") is not None
            )
            if not kernel_available:
                base["error"] = (
                    "CUDA-only boundary kernels unavailable "
                    "(causal_conv1d/flash-linear-attention not installed)"
                )
                return base
            import torch

            seq_idx = torch.cat(
                [torch.zeros(na), torch.ones(nb)]
            ).to(torch.int32)[None]
            cu = torch.tensor([0, na, na + nb], dtype=torch.int32)
            out = model(
                input_ids=_tensor(ids),
                position_ids=torch.tensor([pos_reset], dtype=torch.long),
                attention_mask=None,
                use_cache=False,
                cu_seq_lens_q=cu,
                seq_idx=seq_idx,
            )
            delta = _maxdiff(_isolated_logits(model, b), out.logits[0, na:])
        else:
            raise ValueError(f"unknown probe mode: {mode}")
        delta = float(delta)
        base["leak_delta"] = delta
        base["verdict"] = "LEAK" if delta > LEAK_THRESHOLD else "SAFE"
    except Exception as exc:  # noqa: BLE001 - unsupported path -> UNKNOWN
        base["verdict"] = "UNKNOWN"
        base["error"] = _safe_error(exc)
    return base


__all__ = [
    "CROSS_GRAD_THRESHOLD",
    "LEAK_THRESHOLD",
    "REPRO_HANDLERS",
    "build_model",
    "run_case",
    "run_repro_task",
]
