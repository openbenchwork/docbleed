"""Pinned model families/configs and tiny random-init model builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

RELEASES: tuple[str, ...] = ("5.3.0", "5.15.1", "5.27.1")
RELEASE_VENVS: dict[str, str] = {
    "5.3.0": "tf-5.3.0",
    "5.15.1": "tf-5.15.1",
    "5.27.1": "tf-5.27.1",
}
DEFAULT_RELEASE = "5.27.1"

COVERAGE_FAMILIES: tuple[str, ...] = (
    "llama",
    "qwen2",
    "qwen3",
    "mistral",
    "gpt_neox",
    "gpt2",
    "gemma",
    "gemma2",
    "phi3",
    "mamba",
    "mamba2",
    "falcon_h1",
    "lfm2",
    "nemotron_h",
    "qwen3_next",
    "qwen3_5_text",
)

GENERIC: dict[str, Any] = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 128,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "bos_token_id": 2,
}

EXTRA: dict[str, dict[str, Any]] = {
    "mamba": {
        "state_size": 8,
        "conv_kernel": 4,
        "expand": 2,
        "time_step_rank": 8,
        "pad_vocab_size_multiple": 1,
    },
    "mamba2": {
        "state_size": 8,
        "conv_kernel": 4,
        "expand": 2,
        "num_heads": 4,
        "head_dim": 16,
        "chunk_size": 16,
        "n_groups": 1,
        "pad_vocab_size_multiple": 1,
    },
    "falcon_h1": {
        "state_size": 8,
        "conv_kernel": 4,
        "expand": 2,
        "num_heads": 4,
        "head_dim": 8,
        "mamba_d_state": 8,
        "mamba_d_conv": 4,
        "mamba_expand": 2,
        "mamba_n_groups": 1,
        "mamba_d_head": 8,
    },
    "lfm2": {
        "conv_dim": 16,
        "conv_kernel_size": 3,
        "layer_types": ["conv", "full_attention"],
    },
    "qwen3_next": {
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["full_attention", "linear_attention"],
    },
    "qwen3_5_text": {
        "layer_types": ["full_attention", "linear_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
    },
    "nemotron_h": {
        "hybrid_override_pattern": "M*",
        "mamba_state_dim": 8,
        "mamba_head_dim": 8,
        "mamba_num_heads": 4,
        "mamba_n_groups": 1,
        "n_groups": 1,
        "conv_kernel": 4,
        "chunk_size": 16,
        "expand": 2,
        "ssm_state_size": 8,
    },
    "falcon_mamba": {
        "state_size": 8,
        "conv_kernel": 4,
        "expand": 2,
        "pad_vocab_size_multiple": 1,
    },
    "jamba": {
        "mamba_d_state": 8,
        "mamba_d_conv": 4,
        "mamba_expand": 2,
        "mamba_dt_rank": 8,
        "attn_layer_offset": 1,
        "attn_layer_period": 2,
        "expert_layer_offset": 1,
        "expert_layer_period": 2,
        "num_experts": 2,
        "num_experts_per_tok": 1,
    },
}


class UnsupportedFamilyError(ValueError):
    """Raised when a requested model family is not available in this release."""


def model_config_dict(
    family: str,
    *,
    num_layers: int = 2,
    vocab_size: int = 64,
    model_seed: int = 0,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the deterministic tiny config dict (pure Python; no torch import)."""
    cfg = dict(GENERIC)
    cfg["vocab_size"] = vocab_size
    cfg["num_hidden_layers"] = num_layers
    cfg.update(EXTRA.get(family, {}))
    if overrides:
        cfg.update(overrides)
    # Make layer_types match num_hidden_layers by repeating the pattern.
    lt = cfg.get("layer_types")
    if isinstance(lt, list) and lt and len(lt) != cfg["num_hidden_layers"]:
        cfg["layer_types"] = [
            lt[i % len(lt)] for i in range(cfg["num_hidden_layers"])
        ]
    return cfg


def model_key(
    family: str,
    *,
    num_layers: int = 2,
    vocab_size: int = 64,
    model_seed: int = 0,
    overrides: dict[str, Any] | None = None,
) -> str:
    return json.dumps(
        {
            "family": family,
            "num_layers": num_layers,
            "vocab_size": vocab_size,
            "model_seed": model_seed,
            "overrides": overrides or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def build_model(
    family: str,
    *,
    num_layers: int = 2,
    vocab_size: int = 64,
    model_seed: int = 0,
    overrides: dict[str, Any] | None = None,
):
    """Build a tiny eval-mode random-init model for ``family``."""
    try:
        import torch
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
    except Exception as exc:  # pragma: no cover - probe dependencies missing
        raise RuntimeError(
            "docbleed probe requires the optional 'probe' dependencies "
            "(torch==2.9.1, transformers==5.27.1); run `uv sync --extra probe`"
        ) from exc
    if family not in CONFIG_MAPPING:
        raise UnsupportedFamilyError(f"unknown Transformers family: {family}")
    cfg_cls = CONFIG_MAPPING[family]
    if cfg_cls not in MODEL_FOR_CAUSAL_LM_MAPPING:
        raise UnsupportedFamilyError(f"family has no causal LM mapping: {family}")
    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[cfg_cls]
    cfg_dict = model_config_dict(
        family,
        num_layers=num_layers,
        vocab_size=vocab_size,
        model_seed=model_seed,
        overrides=overrides,
    )
    try:
        cfg = cfg_cls(**cfg_dict)
    except Exception as exc:
        raise ValueError(f"config build failed: {type(exc).__name__}: {exc}") from exc
    torch.manual_seed(int(model_seed))
    try:
        model = model_cls(cfg).eval()
    except Exception as exc:
        raise ValueError(f"model build failed: {type(exc).__name__}: {exc}") from exc
    return model


def release_versions(release: str) -> dict[str, str]:
    """Read pinned versions from the project's venv metadata if available."""
    return {"release": release, "venv": RELEASE_VENVS.get(release, "")}
