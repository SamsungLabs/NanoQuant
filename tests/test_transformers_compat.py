# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility tests covering transformers v4 and v5 across NanoQuant."""

from __future__ import annotations

import subprocess
import sys
import warnings
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    OPTConfig,
    OPTForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from nanoquant.core.compress_model import compress_block_recon, compress_model_recon
from nanoquant.core.importance import collect_stats, get_shrunk_stats, register_stats
from nanoquant.utils.eval_utils import evaluate_ppl
from nanoquant.utils.hf_compat import (
    LayerKwargs,
    parse_transformers_version,
    pretrained_dtype_kwargs,
    resolve_attn_implementation,
    resolve_layer_kwargs,
    sanitize_layer_kwargs,
    tree_detach,
    tree_to,
    unwrap_layer_output,
)
from nanoquant.utils.load_utils import (
    cache_inputs_and_kwargs,
    get_compressed_state_dict,
    load_compressed_model,
    load_model,
)
from nanoquant.utils.utils import get_decoder_layers, get_layers_to_factorize, set_seed

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _is_nanoquant_deprecation_warning(w: warnings.WarningMessage) -> bool:
    msg = str(w.message)
    return any(
        needle in msg
        for needle in (
            "`torch_dtype` is deprecated",
            "`gradient_checkpointing_enable` is deprecated",
            "`gradient_checkpointing_disable` is deprecated",
            "`past_key_values` is deprecated",
            "`use_fast` is deprecated",
            "StaticCache",
        )
    )


def test_parse_transformers_version_and_dtype_kwargs():
    assert parse_transformers_version("4.51.3") == (4, 51)
    assert parse_transformers_version("5.0.0.dev0") == (5, 0)
    assert parse_transformers_version("5.27.1") == (5, 27)
    assert pretrained_dtype_kwargs(torch.bfloat16, (4, 51)) == {"torch_dtype": torch.bfloat16}
    assert pretrained_dtype_kwargs(torch.bfloat16, (4, 56)) == {"dtype": torch.bfloat16}
    assert pretrained_dtype_kwargs(torch.bfloat16, (5, 0)) == {"dtype": torch.bfloat16}
    assert pretrained_dtype_kwargs(torch.bfloat16, (5, 27)) == {"dtype": torch.bfloat16}


def test_resolve_attn_implementation():
    assert resolve_attn_implementation(SimpleNamespace(model_type="qwen3", attn_logit_softcapping=None)) == "sdpa"
    assert resolve_attn_implementation(SimpleNamespace(model_type="qwen3", attn_logit_softcapping=0.0)) == "sdpa"
    assert resolve_attn_implementation(SimpleNamespace(model_type="gemma2", attn_logit_softcapping=50.0)) == "eager"
    assert resolve_attn_implementation(SimpleNamespace(model_type="custom", attn_logit_softcapping=30.0)) == "eager"


def test_unwrap_layer_output_and_tree_helpers():
    t = torch.randn(1, 4, 8, requires_grad=True)
    assert unwrap_layer_output((t, None)) is t
    assert unwrap_layer_output(t) is t

    nested = {"pos": (t, t.clone()), "masks": {"full": t}, "flag": True}
    detached = tree_detach(nested)
    assert not detached["pos"][0].requires_grad
    assert not detached["masks"]["full"].requires_grad
    assert detached["flag"] is True

    moved = tree_to(detached, "cpu")
    assert moved["pos"][0].device.type == "cpu"


def test_layer_kwargs_resolution_and_sanitization():
    t0 = torch.randn(1, 4, requires_grad=True)
    t1 = torch.randn(1, 4, requires_grad=True)
    lk = LayerKwargs(
        {"attention_mask": t0, "use_cache": True, "past_key_value": "x", "cache": "y"},
        by_layer_type={
            "sliding_attention": {"attention_mask": t0, "cache": "y"},
            "full_attention": {"attention_mask": t1, "past_key_values": "z"},
        },
    )
    assert isinstance(lk, dict)
    cleaned = sanitize_layer_kwargs(lk)
    assert cleaned["use_cache"] is False
    assert cleaned["past_key_value"] is None
    assert cleaned["cache"] is None
    assert not cleaned["attention_mask"].requires_grad

    fake_model = SimpleNamespace(config=SimpleNamespace(layer_types=["sliding_attention", "full_attention"]))
    kw0 = resolve_layer_kwargs(cleaned, 0, fake_model)
    kw1 = resolve_layer_kwargs(cleaned, 1, fake_model)
    assert kw0["cache"] is None
    assert kw1["past_key_values"] is None
    assert torch.equal(kw0["attention_mask"], t0.detach())
    assert torch.equal(kw1["attention_mask"], t1.detach())


def test_import_hygiene_no_circular_import_or_grad_side_effect():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch; "
                "from nanoquant.core.importance import collect_stats; "
                "from nanoquant.kernel.test_decode import make_cache; "
                "assert torch.is_grad_enabled(), 'importing test_decode disabled autograd!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def _make_tiny_model(arch: str):
    set_seed(7)
    if arch == "opt":
        cfg = OPTConfig(
            vocab_size=512, hidden_size=256, ffn_dim=512,
            num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=128,
        )
        return OPTForCausalLM(cfg).to(torch.bfloat16)
    if arch == "llama":
        cfg = LlamaConfig(
            vocab_size=512, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        )
        return LlamaForCausalLM(cfg).to(torch.bfloat16)
    if arch == "qwen2":
        cfg = Qwen2Config(
            vocab_size=512, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        )
        return Qwen2ForCausalLM(cfg).to(torch.bfloat16)
    if arch == "qwen3":
        cfg = Qwen3Config(
            vocab_size=512, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        )
        return Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    if arch == "gemma2":
        cfg = Gemma2Config(
            vocab_size=512, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=64, sliding_window=16, max_position_embeddings=128,
        )
        return Gemma2ForCausalLM(cfg).to(torch.bfloat16)
    if arch == "gemma3":
        cfg = Gemma3TextConfig(
            vocab_size=512, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=64, sliding_window=16, sliding_window_pattern=2, max_position_embeddings=128,
        )
        return Gemma3ForCausalLM(cfg).to(torch.bfloat16)
    raise ValueError(arch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for NanoQuant pipeline")
@pytest.mark.parametrize("arch", ["opt", "llama", "qwen2", "qwen3", "gemma2", "gemma3"])
def test_end_to_end_pipeline_across_architectures(arch, tmp_path, monkeypatch):
    model_dir = tmp_path / arch
    base = _make_tiny_model(arch)
    base.save_pretrained(model_dir)
    del base

    orig_init_normal = nn.init.normal_
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = load_model(str(model_dir), seqlen=32, device_map="cpu")
        fp_model = load_model(str(model_dir), seqlen=32, device_map="cpu")
    assert nn.init.normal_ is orig_init_normal
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    bad_warnings = [str(w.message) for w in caught if _is_nanoquant_deprecation_warning(w)]
    assert not bad_warnings, f"Unexpected deprecation warnings: {bad_warnings}"

    assert get_layers_to_factorize(model.config.model_type)
    assert len(get_decoder_layers(model)) == 2

    set_seed(0)
    calib = torch.randint(3, 500, (2, 32), dtype=torch.long)
    eval_ids = torch.randint(3, 500, (1, 64), dtype=torch.long)

    # Catcher verifies hybrid layer_types capture distinct kwargs when present
    inps, kw = cache_inputs_and_kwargs(fp_model, calib, DEVICE)
    assert inps.shape == (2, 32, 256)
    if getattr(fp_model.config, "layer_types", None) and len(set(fp_model.config.layer_types)) > 1:
        kw0 = resolve_layer_kwargs(kw, 0, fp_model)
        kw1 = resolve_layer_kwargs(kw, 1, fp_model)
        if arch == "gemma3" and "position_embeddings" in kw0 and "position_embeddings" in kw1:
            assert not torch.allclose(kw0["position_embeddings"][0], kw1["position_embeddings"][0])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw_stats = collect_stats(model, calib, DEVICE, strategy="online")
    bad_warnings = [str(w.message) for w in caught if _is_nanoquant_deprecation_warning(w)]
    assert not bad_warnings, f"Unexpected deprecation warnings: {bad_warnings}"

    shrunk = get_shrunk_stats(raw_stats, shrinkage=0.4)
    model = register_stats(model, shrunk)

    import nanoquant.core.compress_model as cm_mod
    monkeypatch.setattr(cm_mod, "evaluate_ppl_after_block", lambda *a, **k: 0.0)
    qcfg = {
        "model_id": str(model_dir),
        "bits": 1.0,
        "seed": 0,
        "num_calib_samples": 2,
        "seqlen": 32,
        "tune_nonfact": True,
        "nonfact_lr": 1e-4,
        "nonfact_batch_size": 1,
        "nonfact_epochs": 1,
        "admm_type": "nanoquant",
        "admm_outer_iters": 5,
        "admm_inner_iters": 2,
        "admm_reg": 3e-2,
        "admm_penalty_scheduler": "linear",
        "admm_print_steps": False,
        "tune_fact": True,
        "fact_binary_lr": 1e-5,
        "fact_scale_lr": 1e-5,
        "fact_bias_lr": 1e-5,
        "fact_batch_size": 1,
        "fact_epochs": 1,
        "model_kd_lr": 1e-5,
        "model_kd_epochs": 1,
    }
    # Model-level KD tuning (patch load_tokenizer since synthetic checkpoint has no tokenizer files)
    monkeypatch.setattr(cm_mod, "load_tokenizer", lambda _: None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = compress_block_recon(model, fp_model, calib, qcfg)
        model = compress_model_recon(model, fp_model, calib, qcfg, dev=DEVICE)

        model.eval().to(DEVICE)
        with torch.no_grad():
            logits_before = model(calib[:1].to(DEVICE), use_cache=False).logits
        ppl = evaluate_ppl(model, eval_ids, DEVICE, "synth", verbose=False)
        assert ppl is not None and ppl > 0

        ckpt = tmp_path / f"{arch}_nq.pt"
        torch.save(get_compressed_state_dict(model), ckpt)
        reloaded = load_compressed_model(str(model_dir), str(ckpt), seqlen=32, device=DEVICE, dtype=torch.bfloat16)
    bad_warnings = [str(w.message) for w in caught if _is_nanoquant_deprecation_warning(w)]
    assert not bad_warnings, f"Unexpected deprecation warnings: {bad_warnings}"

    reloaded.to(DEVICE).eval()
    with torch.no_grad():
        logits_after = reloaded(calib[:1].to(DEVICE), use_cache=False).logits
    assert torch.equal(logits_before, logits_after)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for StaticCache decode test")
def test_static_cache_and_decode_eager_and_compiled():
    from nanoquant.kernel.test_decode import (
        build_compiled_decode_step,
        decode_one_tokens,
        make_cache,
    )
    from nanoquant.utils.hf_compat import (
        cache_forward_kwargs,
        get_static_cache_batch_size,
        get_static_cache_max_len,
    )

    model = _make_tiny_model("qwen3").to(DEVICE).eval()
    dev = torch.device(DEVICE)
    cache = make_cache(model, batch_size=1, max_cache_len=32, device=dev, dtype=torch.bfloat16)
    assert get_static_cache_max_len(cache) == 32
    assert get_static_cache_batch_size(cache, 1) == 1

    prompt = torch.randint(3, 500, (1, 8), device=dev, dtype=torch.long)
    cp_prefill = torch.arange(8, device=dev, dtype=torch.long)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad():
            out = model(prompt, cache_position=cp_prefill, use_cache=True, **cache_forward_kwargs(model, cache))
            tok1 = out.logits[:, -1].argmax(-1, keepdim=True)
            tok2, _ = decode_one_tokens(
                model, tok1, cache, torch.tensor([8], device=dev, dtype=torch.long), top_k=None, temperature=0.0
            )
            cache.reset()
            out_r = model(prompt, cache_position=cp_prefill, use_cache=True, **cache_forward_kwargs(model, cache))
            tok1_r = out_r.logits[:, -1].argmax(-1, keepdim=True)
            compiled_step = build_compiled_decode_step(model)
            logits_c = compiled_step(tok1_r, cache, torch.tensor([8], device=dev, dtype=torch.long))
            tok2_c = logits_c.argmax(-1, keepdim=True)
    bad_warnings = [str(w.message) for w in caught if _is_nanoquant_deprecation_warning(w)]
    assert not bad_warnings, f"Unexpected deprecation warnings: {bad_warnings}"
    assert torch.equal(tok1, tok1_r)
    assert torch.equal(tok2, tok2_c)

    # Verify batch_size > 1 and actual initialized batch-size detection (without _nq_batch_size)
    cache_b2 = make_cache(model, batch_size=2, max_cache_len=32, device=dev, dtype=torch.bfloat16)
    prompt_b2 = torch.randint(3, 500, (2, 8), device=dev, dtype=torch.long)
    with torch.no_grad():
        model(prompt_b2, cache_position=cp_prefill, use_cache=True, **cache_forward_kwargs(model, cache_b2))
    delattr(cache_b2, "_nq_batch_size")
    assert get_static_cache_batch_size(cache_b2, default=1) == 2


def test_greedy_sampling_avoids_bf16_ulp_collision():
    from nanoquant.kernel.test_decode import sample_from_last

    # In bfloat16, 22.0 / 1e-5 and 21.875 / 1e-5 both round to 2195456.0;
    # temperature <= 0 must take deterministic argmax instead of dividing by 1e-5.
    logits = torch.tensor([[21.875, 22.0]], dtype=torch.bfloat16)
    for _ in range(16):
        idx, probs = sample_from_last(logits, temperature=0.0, top_k=None)
        assert idx.item() == 1
        assert probs is None


def test_hf_compat_wrappers_and_edge_cases(monkeypatch):
    import nanoquant.utils.hf_compat as hfc
    import nanoquant.utils.load_utils as lu

    # 1. enable/disable_activation_checkpointing symmetry on wrapper exposing .model
    events: list[tuple[str, object]] = []

    class _Inner(nn.Module):
        def activation_checkpointing_enable(self, activation_checkpointing_kwargs=None):
            events.append(("enable", activation_checkpointing_kwargs))

        def activation_checkpointing_disable(self):
            events.append(("disable", None))

    class _Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()

        def forward(self, *args, **kwargs):
            return self.model(*args, **kwargs)

    w = _Wrapper()
    hfc.enable_activation_checkpointing(w, use_reentrant=True)
    hfc.disable_activation_checkpointing(w)
    assert events == [("enable", {"use_reentrant": True}), ("disable", None)]

    # 2. forward_cache_param_name unwraps *args/**kwargs wrappers and _orig_mod
    class _V5Model(nn.Module):
        def forward(self, input_ids, cache=None):
            return input_ids

    class _Outer(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner

        def forward(self, *args, **kwargs):
            return self.model(*args, **kwargs)

    class _CompiledLike(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self._orig_mod = orig

        def forward(self, *args, **kwargs):
            return self._orig_mod(*args, **kwargs)

    assert hfc.forward_cache_param_name(_Outer(_V5Model())) == "cache"
    assert hfc.forward_cache_param_name(_CompiledLike(_Outer(_V5Model()))) == "cache"

    # 3. load_pretrained_causal_lm forwards hub/auth kwargs to AutoConfig probe & falls back on sdpa ValueError
    probe_seen: list[dict] = []
    load_seen: list[dict] = []

    def _fake_cfg_from_pretrained(model_id, **kw):
        probe_seen.append(kw)
        return SimpleNamespace(model_type="custom", attn_logit_softcapping=None)

    def _fake_model_from_pretrained(model_id, **kw):
        load_seen.append(dict(kw))
        if kw.get("attn_implementation") == "sdpa":
            raise ValueError("scaled_dot_product_attention not supported for softcap")
        return nn.Linear(2, 2)

    monkeypatch.setattr(hfc.AutoConfig, "from_pretrained", _fake_cfg_from_pretrained)
    monkeypatch.setattr(hfc.AutoModelForCausalLM, "from_pretrained", _fake_model_from_pretrained)
    hfc.load_pretrained_causal_lm(
        "dummy/repo",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
        token="hf_test",
        revision="rev1",
        local_files_only=True,
    )
    assert probe_seen == [{"trust_remote_code": True, "token": "hf_test", "revision": "rev1", "local_files_only": True}]
    assert [c["attn_implementation"] for c in load_seen] == ["sdpa", "eager"]

    # 4. load_tokenizer omits use_fast on v5 and falls back to use_fast=False on v4
    tok_calls: list[dict] = []

    class _FakeTok:
        bos_token_id = 1
        eos_token_id = 2
        pad_token_id = None

    def _fake_tok_from_pretrained(name, **kw):
        tok_calls.append(dict(kw))
        if kw.get("use_fast") is True:
            raise ValueError("fast tokenizer unavailable")
        return _FakeTok()

    monkeypatch.setattr(lu.AutoTokenizer, "from_pretrained", _fake_tok_from_pretrained)
    monkeypatch.setattr(lu.GenerationConfig, "from_pretrained", lambda _: (_ for _ in ()).throw(OSError("no gen cfg")))

    monkeypatch.setattr(lu, "TRANSFORMERS_VERSION", (5, 27))
    t5 = lu.load_tokenizer("dummy/repo")
    assert tok_calls[-1] == {"trust_remote_code": True}
    assert t5.pad_token_id == 2

    tok_calls.clear()
    monkeypatch.setattr(lu, "TRANSFORMERS_VERSION", (4, 51))
    lu.load_tokenizer("dummy/repo")
    assert tok_calls == [
        {"use_fast": True, "trust_remote_code": True},
        {"use_fast": False, "trust_remote_code": True},
    ]


def test_catcher_multilayer_hybrid_and_real_value_error_propagation():
    # 6-layer Gemma3 with full_attention at layer 5 exercises multi-layer pass-through
    cfg = Gemma3TextConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=16,
        sliding_window_pattern=6,
        max_position_embeddings=64,
    )
    model = Gemma3ForCausalLM(cfg).to(torch.bfloat16).eval()
    model.seqlen = 32
    calib = torch.randint(3, 500, (2, 32), dtype=torch.long)

    inps, kwargs = cache_inputs_and_kwargs(model, calib, DEVICE)
    assert inps.shape == (2, 32, 128)
    layers = get_decoder_layers(model)
    assert len(layers) == 6
    # Verify block-by-block forward matches full model forward across all 6 hybrid layers
    dev = torch.device(DEVICE)
    h = inps[:1].to(dev)
    base_kw = sanitize_layer_kwargs(kwargs)
    with torch.no_grad():
        for i, layer in enumerate(layers):
            layer.to(dev)
            h = unwrap_layer_output(layer(h, **resolve_layer_kwargs(base_kw, i, model)))
            layer.cpu()
        model.to(dev)
        h = model.model.norm(h)
        out_full = model(calib[:1].to(dev), use_cache=False, output_hidden_states=True).hidden_states[-1]
    assert (h.float() - out_full.float()).abs().max().item() < 1e-4

    # Real ValueError inside embed_tokens must NOT be swallowed by Catcher
    model.cpu()
    orig_embed = model.model.embed_tokens.forward

    def _boom(*args, **kwargs):
        raise ValueError("genuine embedding error")

    model.model.embed_tokens.forward = _boom
    try:
        with pytest.raises(ValueError, match="genuine embedding error"):
            cache_inputs_and_kwargs(model, calib[:1], DEVICE)
    finally:
        model.model.embed_tokens.forward = orig_embed
