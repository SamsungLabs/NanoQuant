# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility boundary for Hugging Face transformers v4 and v5."""

from __future__ import annotations

import inspect
import re
from functools import lru_cache
from typing import Any

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

_CACHE_KWARG_NAMES = ("past_key_value", "past_key_values", "cache", "layer_past")


def parse_transformers_version(version_str: str | None = None) -> tuple[int, int]:
    """Parse transformers version into a (major, minor) tuple."""
    raw = transformers.__version__ if version_str is None else version_str
    match = re.match(r"^(\d+)\.(\d+)", raw.strip())
    if not match:
        return (0, 0)
    return int(match.group(1)), int(match.group(2))


TRANSFORMERS_VERSION: tuple[int, int] = parse_transformers_version()


def pretrained_dtype_kwargs(dtype: Any, version: tuple[int, int] | None = None) -> dict[str, Any]:
    """Return the non-deprecated dtype keyword argument for from_pretrained."""
    ver = TRANSFORMERS_VERSION if version is None else version
    if ver >= (4, 56):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def resolve_attn_implementation(config: Any, preferred: str = "sdpa") -> str:
    """Return a supported attention implementation for the model config.

    Gemma2 and configs with active ``attn_logit_softcapping`` require ``eager``
    attention to apply softcapping faithfully; transformers v5 explicitly
    rejects ``sdpa`` for them, so mapping ``sdpa`` -> ``eager`` keeps v4 and
    v5 consistent and mathematically faithful.
    """
    if preferred == "sdpa" and config is not None:
        model_type = getattr(config, "model_type", "")
        softcap = getattr(config, "attn_logit_softcapping", None)
        if model_type == "gemma2" or bool(softcap):
            return "eager"
    return preferred


def set_attn_implementation(model: torch.nn.Module, preferred: str = "sdpa") -> str:
    """Apply a compatible attention implementation to a loaded model."""
    impl = resolve_attn_implementation(getattr(model, "config", None), preferred)
    if impl == "sdpa" and getattr(model, "_supports_sdpa", True) is False:
        impl = "eager"
    if hasattr(model, "config"):
        model.config._attn_implementation = impl
    return impl


def load_pretrained_causal_lm(
    model_id: str,
    *,
    dtype: Any,
    attn_implementation: str | None = None,
    config: Any = None,
    **kwargs: Any,
) -> torch.nn.Module:
    """Load an AutoModelForCausalLM across transformers v4 and v5."""
    call_kwargs = dict(kwargs)
    if config is not None:
        call_kwargs["config"] = config
    call_kwargs.update(pretrained_dtype_kwargs(dtype))

    resolved_attn = None
    if attn_implementation is not None:
        probe_config = config
        if probe_config is None and attn_implementation == "sdpa":
            probe_kwargs = {
                k: call_kwargs[k]
                for k in ("trust_remote_code", "token", "revision", "cache_dir", "local_files_only", "subfolder")
                if k in call_kwargs
            }
            try:
                probe_config = AutoConfig.from_pretrained(model_id, **probe_kwargs)
            except (OSError, ValueError, KeyError):
                probe_config = None
        resolved_attn = resolve_attn_implementation(probe_config, attn_implementation)
        call_kwargs["attn_implementation"] = resolved_attn

    try:
        return AutoModelForCausalLM.from_pretrained(model_id, **call_kwargs)
    except ValueError as exc:
        msg = str(exc).lower()
        if resolved_attn == "sdpa" and (
            "scaled_dot_product_attention" in msg or "softcap" in msg or "sdpa" in msg
        ):
            call_kwargs["attn_implementation"] = "eager"
            return AutoModelForCausalLM.from_pretrained(model_id, **call_kwargs)
        raise


def unwrap_layer_output(output: Any) -> torch.Tensor:
    """Extract hidden states from a decoder layer output (tuple in v4, Tensor in v5)."""
    if isinstance(output, tuple):
        return output[0]
    return output


def tree_to(obj: Any, device: Any) -> Any:
    """Recursively move tensors inside nested tuples, lists, and dicts."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(tree_to(x, device) for x in obj)
    if isinstance(obj, list):
        return [tree_to(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: tree_to(v, device) for k, v in obj.items()}
    return obj


def tree_detach(obj: Any) -> Any:
    """Recursively detach tensors inside nested tuples, lists, and dicts."""
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(tree_detach(x) for x in obj)
    if isinstance(obj, list):
        return [tree_detach(x) for x in obj]
    if isinstance(obj, dict):
        return {k: tree_detach(v) for k, v in obj.items()}
    return obj


class LayerKwargs(dict):
    """Dictionary of layer-0 kwargs that also carries per-layer-type overrides.

    Subclasses dict so existing callers doing ``layer(x, **kwargs)`` continue
    to work unchanged while hybrid models (such as Gemma2 and Gemma3 under
    transformers v5) resolve per-layer attention masks and RoPE embeddings.
    """

    def __init__(self, base: dict[str, Any], by_layer_type: dict[str, dict[str, Any]] | None = None):
        super().__init__(base)
        self._by_layer_type: dict[str, dict[str, Any]] = dict(by_layer_type or {})

    def to(self, device: Any) -> LayerKwargs:
        base = {k: tree_to(v, device) for k, v in self.items()}
        by_type = {
            lt: {k: tree_to(v, device) for k, v in kw.items()}
            for lt, kw in self._by_layer_type.items()
        }
        return LayerKwargs(base, by_type)

    def sanitize(self) -> LayerKwargs:
        base = _sanitize_single_layer_kwargs(self)
        by_type = {lt: _sanitize_single_layer_kwargs(kw) for lt, kw in self._by_layer_type.items()}
        return LayerKwargs(base, by_type)

    def for_layer(self, layer_idx: int, model: torch.nn.Module | None = None) -> dict[str, Any]:
        if not self._by_layer_type or model is None:
            return self
        layer_types = getattr(getattr(model, "config", None), "layer_types", None)
        if layer_types and layer_idx < len(layer_types):
            lt = layer_types[layer_idx]
            if lt in self._by_layer_type:
                return self._by_layer_type[lt]
        return self


def _sanitize_single_layer_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    cleaned = {k: tree_detach(v) for k, v in kwargs.items()}
    if "use_cache" in cleaned:
        cleaned["use_cache"] = False
    for key in _CACHE_KWARG_NAMES:
        if key in cleaned:
            cleaned[key] = None
    return cleaned


def sanitize_layer_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Detach cached layer kwargs and disable KV caching across v4 and v5."""
    if isinstance(kwargs, LayerKwargs):
        return kwargs.sanitize()
    return _sanitize_single_layer_kwargs(kwargs)


def resolve_layer_kwargs(kwargs: dict[str, Any], layer_idx: int, model: torch.nn.Module | None = None) -> dict[str, Any]:
    """Resolve the kwargs dictionary for a specific decoder layer index."""
    if isinstance(kwargs, LayerKwargs):
        return kwargs.for_layer(layer_idx, model)
    return kwargs


def _checkpointing_target(model: torch.nn.Module) -> torch.nn.Module:
    """Return the module implementing activation/gradient checkpointing hooks."""
    if any(
        hasattr(model, attr)
        for attr in (
            "activation_checkpointing_enable",
            "gradient_checkpointing_enable",
            "activation_checkpointing_disable",
            "gradient_checkpointing_disable",
        )
    ):
        return model
    inner = getattr(model, "model", None)
    return inner if isinstance(inner, torch.nn.Module) else model


def enable_activation_checkpointing(model: torch.nn.Module, *, use_reentrant: bool = True) -> None:
    """Enable activation/gradient checkpointing across transformers v4 and v5.

    Defaults to ``use_reentrant=True`` so calibration forward hooks execute
    identically on transformers v4 and v5 (``use_reentrant=False`` in v5 skips
    recomputation of frozen trailing linear layers, halving their ``i_norm``).
    """
    target = _checkpointing_target(model)

    if hasattr(target, "activation_checkpointing_enable"):
        try:
            target.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": use_reentrant}
            )
            return
        except TypeError:
            target.activation_checkpointing_enable()
            return

    if hasattr(target, "gradient_checkpointing_enable"):
        try:
            target.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
            )
        except TypeError:
            target.gradient_checkpointing_enable()


def disable_activation_checkpointing(model: torch.nn.Module) -> None:
    """Disable activation/gradient checkpointing across transformers v4 and v5."""
    target = _checkpointing_target(model)
    if hasattr(target, "activation_checkpointing_disable"):
        target.activation_checkpointing_disable()
    elif hasattr(target, "gradient_checkpointing_disable"):
        target.gradient_checkpointing_disable()


def make_static_cache(model: torch.nn.Module, batch_size: int, max_cache_len: int, device: Any, dtype: Any):
    """Construct a transformers StaticCache across v4 and v5 signatures.

    Note: transformers v5 lazily allocates cache tensors on the first forward
    pass (matching input batch_size/device/dtype), so ``device`` and ``dtype``
    are only forwarded to v4 StaticCache constructors.
    """
    from transformers import StaticCache

    params = inspect.signature(StaticCache.__init__).parameters
    if "max_batch_size" in params:
        kwargs: dict[str, Any] = {
            "config": model.config,
            "max_batch_size": batch_size,
            "max_cache_len": max_cache_len,
        }
        if "device" in params:
            kwargs["device"] = device
        if "dtype" in params:
            kwargs["dtype"] = dtype
        if "layer_device_map" in params:
            kwargs["layer_device_map"] = None
        cache = StaticCache(**kwargs)
    elif "batch_size" in params:
        kwargs = {
            "config": model.config,
            "batch_size": batch_size,
            "max_cache_len": max_cache_len,
        }
        if "device" in params:
            kwargs["device"] = device
        if "dtype" in params:
            kwargs["dtype"] = dtype
        if "layer_device_map" in params:
            kwargs["layer_device_map"] = None
        cache = StaticCache(**kwargs)
    else:
        # transformers v5: StaticCache(config, max_cache_len, offloading=False, ...)
        cache = StaticCache(config=model.config, max_cache_len=max_cache_len)

    # Record requested dimensions so reuse checks work consistently across v4 and v5
    cache._nq_max_cache_len = int(max_cache_len)
    cache._nq_batch_size = int(batch_size)
    return cache


def get_static_cache_max_len(cache: Any) -> int:
    """Return the configured maximum length of a StaticCache across v4 and v5."""
    if cache is None:
        return 0
    if hasattr(cache, "_nq_max_cache_len"):
        return int(cache._nq_max_cache_len)
    if hasattr(cache, "max_cache_len") and cache.max_cache_len is not None:
        return int(cache.max_cache_len)
    if hasattr(cache, "get_max_length"):
        val = cache.get_max_length()
        if val is not None:
            return int(val)
    if hasattr(cache, "get_max_cache_shape"):
        val = cache.get_max_cache_shape()
        if isinstance(val, int):
            return val
    return 0


def get_static_cache_batch_size(cache: Any, default: int) -> int:
    """Return the batch size of a StaticCache, handling uninitialized v5 caches."""
    if cache is None:
        return default
    for attr in ("batch_size", "max_batch_size"):
        bs = getattr(cache, attr, None)
        if isinstance(bs, int) and bs > 0:
            return bs
    layers = getattr(cache, "layers", None)
    if layers:
        for layer in layers:
            keys = getattr(layer, "keys", None)
            if isinstance(keys, torch.Tensor) and keys.ndim >= 1 and keys.shape[0] > 0:
                return int(keys.shape[0])
    key_cache = getattr(cache, "key_cache", None)
    if key_cache:
        first = key_cache[0]
        if isinstance(first, torch.Tensor) and first.ndim >= 1 and first.shape[0] > 0:
            return int(first.shape[0])
    if hasattr(cache, "_nq_batch_size"):
        return int(cache._nq_batch_size)
    return default


@lru_cache(maxsize=64)
def _forward_cache_param_name(model_cls: type) -> str | None:
    """Return 'cache' or 'past_key_values' if explicitly declared on model_cls.forward."""
    params = inspect.signature(model_cls.forward).parameters
    if "cache" in params:
        return "cache"
    if "past_key_values" in params:
        return "past_key_values"
    return None


def forward_cache_param_name(model: torch.nn.Module) -> str:
    """Return the KV cache parameter name accepted by model.forward."""
    seen: set[int] = set()
    cur: Any = model
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        unwrapped = getattr(cur, "_orig_mod", cur)
        found = _forward_cache_param_name(type(unwrapped))
        if found is not None:
            return found
        inner = getattr(unwrapped, "model", None)
        cur = inner if isinstance(inner, torch.nn.Module) else None
    return "past_key_values"


def cache_forward_kwargs(model: torch.nn.Module, past_kv: Any) -> dict[str, Any]:
    """Return the non-deprecated KV cache keyword argument for model.forward."""
    return {forward_cache_param_name(model): past_kv}
