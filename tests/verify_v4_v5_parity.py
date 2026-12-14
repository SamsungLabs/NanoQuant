# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Dual-environment differential parity oracle for transformers v4 vs v5.

Usage:
    # 1. Build fixed checkpoints & capture golden baseline under transformers v4
    python tests/verify_v4_v5_parity.py --build-fixtures --fixtures /tmp/nq_parity \\
        --capture /tmp/nq_parity/golden_v4.pt --real-model /path/to/Qwen3-1.7B

    # 2. Capture candidate under transformers v5
    python tests/verify_v4_v5_parity.py --fixtures /tmp/nq_parity \\
        --capture /tmp/nq_parity/cand_v5.pt --real-model /path/to/Qwen3-1.7B

    # 3. Compare candidate against golden (and run negative self-tests)
    python tests/verify_v4_v5_parity.py --compare /tmp/nq_parity/golden_v4.pt /tmp/nq_parity/cand_v5.pt --self-test
"""

from __future__ import annotations

import argparse
import copy
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import transformers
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
from nanoquant.kernel.test_decode import (
    _tokenize_bench_batch,
    build_compiled_decode_step,
    decode_one_tokens,
    generate,
    make_cache,
)
from nanoquant.utils.eval_utils import evaluate_ppl
from nanoquant.utils.hf_compat import (
    cache_forward_kwargs,
    disable_activation_checkpointing,
    resolve_layer_kwargs,
    sanitize_layer_kwargs,
    unwrap_layer_output,
)
from nanoquant.utils.load_utils import (
    cache_inputs_and_kwargs,
    get_compressed_state_dict,
    load_compressed_model,
    load_model,
    load_tokenizer,
)
from nanoquant.utils.utils import get_decoder_layers, set_seed

ARCHS = ("opt", "llama", "qwen2", "qwen3", "gemma2", "gemma3")
PROMPT = "The capital of France is Paris. The capital of Japan is"


def _is_nq_deprecation(w: warnings.WarningMessage) -> bool:
    msg = str(w.message)
    return any(
        s in msg
        for s in (
            "`torch_dtype` is deprecated",
            "`gradient_checkpointing_enable` is deprecated",
            "`gradient_checkpointing_disable` is deprecated",
            "`past_key_values` is deprecated",
            "`use_fast` is deprecated",
            "StaticCache",
        )
    )


def build_fixtures(fixture_dir: Path) -> None:
    fixture_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "opt",
            OPTConfig(
                vocab_size=512, hidden_size=256, ffn_dim=512,
                num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=128,
            ),
            OPTForCausalLM,
        ),
        (
            "llama",
            LlamaConfig(
                vocab_size=512, hidden_size=256, intermediate_size=512,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
            ),
            LlamaForCausalLM,
        ),
        (
            "qwen2",
            Qwen2Config(
                vocab_size=512, hidden_size=256, intermediate_size=512,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
            ),
            Qwen2ForCausalLM,
        ),
        (
            "qwen3",
            Qwen3Config(
                vocab_size=512, hidden_size=256, intermediate_size=512,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
            ),
            Qwen3ForCausalLM,
        ),
        (
            "gemma2",
            Gemma2Config(
                vocab_size=512, hidden_size=256, intermediate_size=512,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                head_dim=64, sliding_window=16, max_position_embeddings=128,
            ),
            Gemma2ForCausalLM,
        ),
        (
            "gemma3",
            Gemma3TextConfig(
                vocab_size=512, hidden_size=256, intermediate_size=512,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                head_dim=64, sliding_window=16, sliding_window_pattern=2, max_position_embeddings=128,
            ),
            Gemma3ForCausalLM,
        ),
    ]
    fixed_stats: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    for name, cfg, cls in specs:
        out_dir = fixture_dir / name
        set_seed(1234)
        model = cls(cfg).to(torch.bfloat16)
        model.save_pretrained(out_dir)
        set_seed(5678)
        i_norm: dict[str, torch.Tensor] = {}
        o_norm: dict[str, torch.Tensor] = {}
        for mod_name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and "lm_head" not in mod_name:
                i_norm[mod_name] = torch.rand(mod.weight.shape[1], dtype=torch.float32) + 0.5
                o_norm[mod_name] = torch.rand(mod.weight.shape[0], dtype=torch.float32) + 0.5
        fixed_stats[name] = {"i_norm": i_norm, "o_norm": o_norm}

    set_seed(1234)
    torch.save(fixed_stats, fixture_dir / "fixed_stats.pt")
    torch.save(
        {
            "synth_calib": torch.randint(3, 500, (4, 32), dtype=torch.long),
            "synth_eval": torch.randint(3, 500, (1, 128), dtype=torch.long),
            "qwen3_calib": torch.randint(10, 50000, (2, 64), dtype=torch.long),
            "qwen3_eval": torch.randint(10, 50000, (1, 256), dtype=torch.long),
        },
        fixture_dir / "tokens.pt",
    )
    print(f"Built fixed parity fixtures in {fixture_dir}")


def _block_vs_full_max_diff(model: torch.nn.Module, sample_ids: torch.Tensor, device: str) -> float:
    dev = torch.device(device)
    model.eval()
    inps, kwargs = cache_inputs_and_kwargs(model, sample_ids, device)
    layers = get_decoder_layers(model)
    h = inps[:1].to(dev)
    base_kwargs = sanitize_layer_kwargs(kwargs)
    with torch.no_grad():
        for i, layer in enumerate(layers):
            layer.to(dev)
            h = unwrap_layer_output(layer(h, **resolve_layer_kwargs(base_kwargs, i, model)))
            layer.cpu()
        model.to(dev)
        out_full = model(sample_ids[:1].to(dev), use_cache=False, output_hidden_states=True).hidden_states[-1]
        norm = getattr(getattr(model, "model", None), "norm", None)
        if norm is not None:
            h = norm(h)
        elif hasattr(model, "model") and hasattr(model.model, "decoder") and getattr(model.model.decoder, "final_layer_norm", None) is not None:
            h = model.model.decoder.final_layer_norm(h)
        diff = float((h.float() - out_full.float()).abs().max().item())
    model.cpu()
    return diff


def run_capture(fixture_dir: Path, out_path: Path, real_model_path: str | None) -> dict[str, Any]:
    tokens = torch.load(fixture_dir / "tokens.pt", weights_only=True)
    fixed_stats = torch.load(fixture_dir / "fixed_stats.pt", weights_only=True)
    device = "cuda:0"
    dev = torch.device(device)

    payload: dict[str, Any] = {
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "deprecation_warnings": [],
        "real_model": None,
        "archs": {},
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        if real_model_path:
            print(f"\n=== Capturing real model: {real_model_path} ===")
            real_res: dict[str, Any] = {}
            set_seed(42)
            tok = load_tokenizer(real_model_path)
            real_res["tokenizer"] = {
                "bos": tok.bos_token_id,
                "eos": tok.eos_token_id,
                "pad": tok.pad_token_id,
                "ids": tok(PROMPT, return_tensors="pt").input_ids.tolist(),
            }
            m = load_model(real_model_path, seqlen=64, device_map="cpu")
            real_res["load_dtypes"] = sorted(str(d) for d in {p.dtype for p in m.parameters()})
            real_res["weight_l2"] = float(m.model.layers[0].self_attn.q_proj.weight.float().norm().item())

            inps, _ = cache_inputs_and_kwargs(m, tokens["qwen3_calib"], device)
            real_res["catcher_inps"] = inps.cpu()

            st = collect_stats(m, tokens["qwen3_calib"], device, strategy="online")
            real_res["i_norm_l0_q"] = st["i_norm"]["model.layers.0.self_attn.q_proj"].cpu()
            real_res["i_norm_last_down"] = st["i_norm"][f"model.layers.{len(m.model.layers)-1}.mlp.down_proj"].cpu()
            real_res["o_norm_l0_q_l2"] = float(st["o_norm"]["model.layers.0.self_attn.q_proj"].float().norm().item())

            disable_activation_checkpointing(m)
            m.eval()
            m.seqlen = 64
            real_res["fp_ppl"] = float(evaluate_ppl(m, tokens["qwen3_eval"], device, "synth_eval", verbose=False))

            m.to(dev).eval()
            past_kv = make_cache(m, 1, 64, device=dev, dtype=torch.bfloat16)
            bench_inputs = _tokenize_bench_batch(tok, [PROMPT], device=dev, prompt_tokens=0)
            with torch.no_grad():
                cp0 = torch.arange(bench_inputs["input_ids"].shape[1], device=dev, dtype=torch.long)
                pf_out = m(**bench_inputs, cache_position=cp0, use_cache=True, **cache_forward_kwargs(m, past_kv))
                tok0 = pf_out.logits[:, -1].argmax(-1, keepdim=True)
                cp1 = torch.tensor([bench_inputs["input_ids"].shape[1]], device=dev, dtype=torch.long)
                _, step1_logits = decode_one_tokens(m, tok0, past_kv, cp1, top_k=None, temperature=0.0)
            real_res["decode_step1_logits"] = step1_logits[:, -1].cpu()

            eager_ids, _, _, _, past_kv = generate(
                m, tok, PROMPT, max_new_tokens=6, top_k=None,
                callback=lambda x: None, past_kv=past_kv, temperature=0.0,
                device=dev, dtype=torch.bfloat16, batch_size=1, prompt_tokens=0,
            )
            compiled_step = build_compiled_decode_step(m)
            comp_ids, _, _, prof_c, _ = generate(
                m, tok, PROMPT, max_new_tokens=6, top_k=None,
                callback=lambda x: None, past_kv=past_kv, temperature=0.0,
                device=dev, dtype=torch.bfloat16, batch_size=1, prompt_tokens=0,
                compiled_decode_step=compiled_step,
            )
            real_res["greedy_ids"] = eager_ids.cpu().tolist()
            real_res["compiled_greedy_ids"] = comp_ids.cpu().tolist()
            real_res["compiled_decode_failed"] = int(prof_c.get("compiled_decode_failed", 0))
            payload["real_model"] = real_res
            del m, past_kv, compiled_step
            torch.cuda.empty_cache()

        import nanoquant.core.compress_model as cm_mod
        orig_eval_after = cm_mod.evaluate_ppl_after_block
        orig_load_tok = cm_mod.load_tokenizer
        cm_mod.evaluate_ppl_after_block = lambda *a, **k: 0.0
        cm_mod.load_tokenizer = lambda _: None
        try:
            for name in ARCHS:
                print(f"\n=== Capturing arch: {name} ===")
                arch_dir = str(fixture_dir / name)
                ar: dict[str, Any] = {}
                m = load_model(arch_dir, seqlen=32, device_map="cpu")
                fp_m = load_model(arch_dir, seqlen=32, device_map="cpu")
                ar["load_dtypes"] = sorted(str(d) for d in {p.dtype for p in m.parameters()})
                m.eval()
                m.seqlen = 32
                ar["fp_ppl"] = float(evaluate_ppl(m, tokens["synth_eval"], device, "synth", verbose=False))
                ar["block_vs_full_diff"] = _block_vs_full_max_diff(m, tokens["synth_calib"][:1], device)

                st = collect_stats(m, tokens["synth_calib"], device, strategy="online")
                stat_keys = list(st["i_norm"].keys())
                first_k = stat_keys[0]
                last_k = stat_keys[-1]
                ar["i_norm_first"] = st["i_norm"][first_k].cpu()
                ar["i_norm_last"] = st["i_norm"][last_k].cpu()
                ar["o_norm_first_l2"] = float(st["o_norm"][first_k].float().norm().item())
                ar["o_norm_last_l2"] = float(st["o_norm"][last_k].float().norm().item())

                # Register deterministic fixture stats so block/model reconstruction parity is isolated
                # from cut_cross_entropy Triton atomic-add backward non-determinism.
                m = load_model(arch_dir, seqlen=32, device_map="cpu")
                shrunk = get_shrunk_stats(fixed_stats[name], shrinkage=0.4)
                m = register_stats(m, shrunk)

                qcfg = {
                    "model_id": arch_dir,
                    "bits": 1.0,
                    "seed": 0,
                    "num_calib_samples": 4,
                    "seqlen": 32,
                    "tune_nonfact": True,
                    "nonfact_lr": 1e-4,
                    "nonfact_batch_size": 2,
                    "nonfact_epochs": 1,
                    "admm_type": "nanoquant",
                    "admm_outer_iters": 10,
                    "admm_inner_iters": 2,
                    "admm_reg": 3e-2,
                    "admm_penalty_scheduler": "linear",
                    "admm_print_steps": False,
                    "tune_fact": True,
                    "fact_binary_lr": 1e-5,
                    "fact_scale_lr": 1e-5,
                    "fact_bias_lr": 1e-5,
                    "fact_batch_size": 2,
                    "fact_epochs": 1,
                    "model_kd_lr": 1e-5,
                    "model_kd_epochs": 1,
                }
                m = compress_block_recon(m, fp_m, tokens["synth_calib"], qcfg)
                m = compress_model_recon(m, fp_m, tokens["synth_calib"], qcfg, dev=device)
                m.eval().to(dev)
                with torch.no_grad():
                    q_logits = m(tokens["synth_calib"][:1].to(dev), use_cache=False).logits.cpu()
                ar["quant_logits"] = q_logits
                ar["quant_ppl"] = float(evaluate_ppl(m, tokens["synth_eval"], device, "synth", verbose=False))

                ckpt = str(fixture_dir / f"{name}_nq_{transformers.__version__}.pt")
                torch.save(get_compressed_state_dict(m), ckpt)
                m_rel = load_compressed_model(arch_dir, ckpt, seqlen=32, device=device, dtype=torch.bfloat16)
                m_rel.to(dev).eval()
                with torch.no_grad():
                    rel_logits = m_rel(tokens["synth_calib"][:1].to(dev), use_cache=False).logits.cpu()
                ar["reload_vs_quant_diff"] = float((q_logits.float() - rel_logits.float()).abs().max().item())
                payload["archs"][name] = ar
                del m, fp_m, m_rel
                torch.cuda.empty_cache()
        finally:
            cm_mod.evaluate_ppl_after_block = orig_eval_after
            cm_mod.load_tokenizer = orig_load_tok

        payload["deprecation_warnings"] = [str(w.message) for w in caught if _is_nq_deprecation(w)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"Saved parity capture ({transformers.__version__}) -> {out_path}")
    return payload


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(((af - bf).abs() / (af.abs().clamp_min(1e-6))).max().item())


def compare_captures(golden: dict[str, Any], cand: dict[str, Any]) -> list[str]:
    """Compare candidate capture against golden v4 baseline; return list of failure descriptions."""
    failures: list[str] = []

    if cand.get("deprecation_warnings"):
        failures.append(f"candidate emitted NanoQuant deprecation warnings: {cand['deprecation_warnings'][:3]}")

    g_real = golden.get("real_model")
    c_real = cand.get("real_model")
    if g_real is not None:
        if c_real is None:
            failures.append("missing real_model section in candidate")
        else:
            if g_real["tokenizer"] != c_real.get("tokenizer"):
                failures.append(f"real_model tokenizer mismatch: {g_real['tokenizer']} != {c_real.get('tokenizer')}")
            if g_real["load_dtypes"] != c_real.get("load_dtypes"):
                failures.append(f"real_model load_dtypes mismatch: {g_real['load_dtypes']} != {c_real.get('load_dtypes')}")
            if abs(g_real["weight_l2"] - c_real["weight_l2"]) > 1e-4:
                failures.append(f"real_model weight_l2 mismatch: {g_real['weight_l2']} vs {c_real['weight_l2']}")
            inp_diff = float((g_real["catcher_inps"].float() - c_real["catcher_inps"].float()).abs().max().item())
            if inp_diff > 1e-5:
                failures.append(f"real_model catcher_inps max_diff={inp_diff}")
            for key in ("i_norm_l0_q", "i_norm_last_down"):
                rel = _rel_err(g_real[key], c_real[key])
                if rel > 1e-4:
                    failures.append(f"real_model {key} max_rel_err={rel:.6e} (limit 1e-4)")
            g_o0, c_o0 = g_real["o_norm_l0_q_l2"], c_real["o_norm_l0_q_l2"]
            o0_rel = abs(g_o0 - c_o0) / max(abs(g_o0), 1e-6)
            if o0_rel > 5e-2:
                failures.append(f"real_model o_norm_l0_q_l2 drift v4={g_o0:.4e} vs cand={c_o0:.4e} (rel={o0_rel:.4e})")
            ppl_rel = abs(g_real["fp_ppl"] - c_real["fp_ppl"]) / max(abs(g_real["fp_ppl"]), 1e-6)
            if ppl_rel > 1e-4:
                failures.append(f"real_model fp_ppl mismatch: v4={g_real['fp_ppl']} vs cand={c_real['fp_ppl']}")
            dec_diff = float(
                (g_real["decode_step1_logits"].float() - c_real["decode_step1_logits"].float()).abs().max().item()
            )
            if dec_diff > 0.25:
                failures.append(f"real_model decode_step1_logits max_diff={dec_diff:.4f} (limit 0.25)")
            if g_real["greedy_ids"] != c_real["greedy_ids"]:
                failures.append(f"real_model eager greedy_ids mismatch: {g_real['greedy_ids']} != {c_real['greedy_ids']}")
            if g_real["greedy_ids"] != c_real["compiled_greedy_ids"]:
                failures.append(
                    f"real_model compiled greedy_ids mismatch: {g_real['greedy_ids']} != {c_real['compiled_greedy_ids']}"
                )
            if c_real.get("compiled_decode_failed", 1) != 0:
                failures.append("real_model compiled decode fell back to eager")

    for name in ARCHS:
        if name not in golden.get("archs", {}) or name not in cand.get("archs", {}):
            failures.append(f"missing arch '{name}' in golden or candidate")
            continue
        ga = golden["archs"][name]
        ca = cand["archs"][name]
        if ga["load_dtypes"] != ca["load_dtypes"]:
            failures.append(f"{name}: load_dtypes mismatch {ga['load_dtypes']} != {ca['load_dtypes']}")
        fp_ppl_rel = abs(ga["fp_ppl"] - ca["fp_ppl"]) / max(abs(ga["fp_ppl"]), 1e-6)
        if fp_ppl_rel > 1e-3:
            failures.append(f"{name}: fp_ppl drift v4={ga['fp_ppl']:.4f} vs cand={ca['fp_ppl']:.4f} (rel={fp_ppl_rel:.4e})")
        if ca.get("block_vs_full_diff", 1.0) > 1e-4:
            failures.append(f"{name}: block_vs_full_diff={ca.get('block_vs_full_diff')} (limit 1e-4)")
        for ik in ("i_norm_first", "i_norm_last"):
            rel = _rel_err(ga[ik], ca[ik])
            if rel > 1e-3:
                failures.append(f"{name}: {ik} drift max_rel={rel:.4e}")
        for ok in ("o_norm_first_l2", "o_norm_last_l2"):
            g_o, c_o = ga[ok], ca[ok]
            o_rel = abs(g_o - c_o) / max(abs(g_o), 1e-6)
            if o_rel > 5e-2:
                failures.append(f"{name}: {ok} drift v4={g_o:.4e} vs cand={c_o:.4e} (rel={o_rel:.4e})")
        # Deterministic fixed-stats end-to-end quantized logits & PPL parity
        q_ppl_rel = abs(ga["quant_ppl"] - ca["quant_ppl"]) / max(abs(ga["quant_ppl"]), 1e-6)
        if q_ppl_rel > 1e-3:
            failures.append(f"{name}: quant_ppl drift v4={ga['quant_ppl']:.4f} vs cand={ca['quant_ppl']:.4f} (rel={q_ppl_rel:.4e})")
        q_logits_diff = float((ga["quant_logits"].float() - ca["quant_logits"].float()).abs().max().item())
        if q_logits_diff > 5e-2:
            failures.append(f"{name}: quant_logits max_diff={q_logits_diff:.4f} (limit 5e-2)")
        if ca["reload_vs_quant_diff"] != 0.0:
            failures.append(f"{name}: reload_vs_quant_diff={ca['reload_vs_quant_diff']} (expected 0.0)")

    return failures


def run_negative_self_tests(golden: dict[str, Any]) -> None:
    """Seed known-bad mutations and assert compare_captures detects every one."""
    assert compare_captures(golden, copy.deepcopy(golden)) == [], "Identical capture must pass"

    mutations: list[tuple[str, Callable[[dict[str, Any]], Any]]] = [
        ("missing_arch", lambda d: d["archs"].pop("gemma3")),
        ("deprecation_warning", lambda d: d["deprecation_warnings"].append("`torch_dtype` is deprecated")),
        ("fp_ppl_drift", lambda d: d["archs"]["qwen3"].__setitem__("fp_ppl", d["archs"]["qwen3"]["fp_ppl"] * 1.05)),
        ("i_norm_halved", lambda d: d["archs"]["qwen3"].__setitem__("i_norm_last", d["archs"]["qwen3"]["i_norm_last"] * 0.5)),
        ("o_norm_halved", lambda d: d["archs"]["qwen3"].__setitem__("o_norm_last_l2", d["archs"]["qwen3"]["o_norm_last_l2"] * 0.5)),
        ("block_vs_full_drift", lambda d: d["archs"]["gemma3"].__setitem__("block_vs_full_diff", 0.05)),
        ("quant_ppl_drift", lambda d: d["archs"]["gemma2"].__setitem__("quant_ppl", d["archs"]["gemma2"]["quant_ppl"] * 1.02)),
        ("reload_mismatch", lambda d: d["archs"]["opt"].__setitem__("reload_vs_quant_diff", 0.01)),
    ]
    if golden.get("real_model") is not None:
        def _flip_token(d):
            ids = copy.deepcopy(d["real_model"]["greedy_ids"])
            ids[0][-1] += 1
            d["real_model"]["greedy_ids"] = ids
        mutations.append(("greedy_token_flip", _flip_token))
        mutations.append(
            (
                "decode_logits_drift",
                lambda d: d["real_model"].__setitem__(
                    "decode_step1_logits", d["real_model"]["decode_step1_logits"] + 1.0
                ),
            )
        )

    for label, mutate in mutations:
        bad = copy.deepcopy(golden)
        mutate(bad)
        errs = compare_captures(golden, bad)
        assert errs, f"Negative control '{label}' was NOT caught by compare_captures!"
        print(f"  [SELF-TEST PASS] {label} -> caught: {errs[0]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", type=Path, default=Path("/tmp/nq_parity"))
    ap.add_argument("--build-fixtures", action="store_true")
    ap.add_argument("--capture", type=Path, default=None)
    ap.add_argument("--real-model", type=str, default=None)
    ap.add_argument("--compare", nargs=2, type=Path, default=None, metavar=("GOLDEN", "CANDIDATE"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.build_fixtures:
        build_fixtures(args.fixtures)
    if args.capture:
        run_capture(args.fixtures, args.capture, args.real_model)
    if args.compare:
        g = torch.load(args.compare[0], weights_only=False)
        c = torch.load(args.compare[1], weights_only=False)
        print(f"\n=== Comparing golden ({g['transformers_version']}) vs candidate ({c['transformers_version']}) ===")
        if args.self_test:
            run_negative_self_tests(g)
        # Print detailed table
        if g.get("real_model") and c.get("real_model"):
            gr, cr = g["real_model"], c["real_model"]
            dec_diff = float(
                (gr["decode_step1_logits"].float() - cr["decode_step1_logits"].float()).abs().max().item()
            )
            print(
                f"real_model: fp_ppl v4={gr['fp_ppl']:.4f} vs cand={cr['fp_ppl']:.4f} | "
                f"i_norm_l0_rel={_rel_err(gr['i_norm_l0_q'], cr['i_norm_l0_q']):.2e} | "
                f"i_norm_last_rel={_rel_err(gr['i_norm_last_down'], cr['i_norm_last_down']):.2e} | "
                f"dec_s1_max_diff={dec_diff:.4f} | "
                f"eager_match={gr['greedy_ids'] == cr['greedy_ids']} | "
                f"compiled_match={gr['greedy_ids'] == cr['compiled_greedy_ids']} | "
                f"warnings={len(c['deprecation_warnings'])}"
            )
        for name in ARCHS:
            if name not in g.get("archs", {}) or name not in c.get("archs", {}):
                continue
            ga, ca = g["archs"][name], c["archs"][name]
            q_max = float((ga["quant_logits"].float() - ca["quant_logits"].float()).abs().max().item())
            print(
                f"arch {name:6s}: fp_ppl {ga['fp_ppl']:.3f} vs {ca['fp_ppl']:.3f} | "
                f"blk_diff={ca['block_vs_full_diff']:.1e} | "
                f"i_norm_last_rel={_rel_err(ga['i_norm_last'], ca['i_norm_last']):.2e} | "
                f"quant_ppl {ga['quant_ppl']:.3f} vs {ca['quant_ppl']:.3f} | "
                f"quant_logits_max_diff={q_max:.4f} | reload_diff={ca['reload_vs_quant_diff']}"
            )
        failures = compare_captures(g, c)
        if failures:
            print("\nPARITY FAILED:")
            for f in failures:
                print(f"  - {f}")
            return 1
        print("\nPARITY PASSED: 0 failures, 0 deprecation warnings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
