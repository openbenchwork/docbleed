"""Boundary-safe loss helpers for packed document sequences.

The suggested fix for leaking packed batches is to split the packed sequence at
document boundaries and evaluate each document independently, then combine the
token losses with token-count weighting.  This preserves exact unpacked loss for
any model (attention, recurrent, or hybrid) without relying on CUDA-only kernels.
"""

from __future__ import annotations

from collections.abc import Sequence


def _slice_docs(input_ids: Sequence[int], boundaries: Sequence[int]) -> list[list[int]]:
    ids = list(input_ids)
    cuts = [0, *[int(x) for x in boundaries], len(ids)]
    cuts = sorted(set(c for c in cuts if 0 <= c <= len(ids)))
    docs = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        if b > a:
            docs.append(ids[a:b])
    return docs


def unpacked_loss(model, docs: Sequence[Sequence[int]]) -> float:
    """Average per-token causal LM loss over each document separately."""
    import torch

    total = 0.0
    tokens = 0
    for doc in docs:
        if len(doc) < 2:
            continue
        ids = torch.tensor([list(doc)], dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=ids, labels=ids, use_cache=False)
        n = len(doc) - 1
        total += float(out.loss.item()) * n
        tokens += n
    if tokens == 0:
        raise ValueError("at least one document with >=2 tokens is required")
    return total / tokens


def naive_packed_loss(model, input_ids: Sequence[int]) -> float:
    """Causal LM loss as normally computed on one packed row (crosses boundaries)."""
    import torch

    ids = torch.tensor([list(input_ids)], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, labels=ids, use_cache=False)
    return float(out.loss.item())


def boundary_safe_packed_loss(
    model, input_ids: Sequence[int], boundaries: Sequence[int]
) -> float:
    """Suggested fix: split a packed row at boundaries and sum token losses."""
    docs = _slice_docs(input_ids, boundaries)
    return unpacked_loss(model, docs)
