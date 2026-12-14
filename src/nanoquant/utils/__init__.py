# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""NanoQuant utilities."""

from .data_utils import get_calib_loader, prepare_dataset
from .eval_utils import evaluate_model, evaluate_ppl, evaluate_ppl_after_block
from .hf_compat import (
    TRANSFORMERS_VERSION,
    LayerKwargs,
    cache_forward_kwargs,
    disable_activation_checkpointing,
    enable_activation_checkpointing,
    forward_cache_param_name,
    get_static_cache_batch_size,
    get_static_cache_max_len,
    load_pretrained_causal_lm,
    make_static_cache,
    pretrained_dtype_kwargs,
    resolve_attn_implementation,
    resolve_layer_kwargs,
    sanitize_layer_kwargs,
    set_attn_implementation,
    tree_detach,
    tree_to,
    unwrap_layer_output,
)
from .load_utils import (
    cache_inputs_and_kwargs,
    get_compressed_state_dict,
    load_compressed_model,
    load_model,
    load_tokenizer,
)
from .utils import (
    calculate_ranks,
    cleanup_memory,
    find_layers,
    get_decoder_layers,
    get_layers_to_factorize,
    set_seed,
)

__all__ = [
    "TRANSFORMERS_VERSION",
    "LayerKwargs",
    "cache_forward_kwargs",
    "cache_inputs_and_kwargs",
    "calculate_ranks",
    "cleanup_memory",
    "disable_activation_checkpointing",
    "enable_activation_checkpointing",
    "evaluate_model",
    "evaluate_ppl",
    "evaluate_ppl_after_block",
    "find_layers",
    "forward_cache_param_name",
    "get_calib_loader",
    "get_compressed_state_dict",
    "get_decoder_layers",
    "get_layers_to_factorize",
    "get_static_cache_batch_size",
    "get_static_cache_max_len",
    "load_compressed_model",
    "load_model",
    "load_pretrained_causal_lm",
    "load_tokenizer",
    "make_static_cache",
    "prepare_dataset",
    "pretrained_dtype_kwargs",
    "resolve_attn_implementation",
    "resolve_layer_kwargs",
    "sanitize_layer_kwargs",
    "set_attn_implementation",
    "set_seed",
    "tree_detach",
    "tree_to",
    "unwrap_layer_output",
]
