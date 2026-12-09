#!/usr/bin/env python3
"""
Arm 1 — vllm-sr/d3 System-1 (d3.1-nano 2.21B & d3-mini 4.0B, Apache-2.0)
for the weunfold/zelo v3 4-Way Zero-LoRA System-1 Shootout!

Runs:
  1. Zero-shot eval of BOTH `vllm-sr/d3.1-nano` (2.21B, prefix_bidir + StateOnce)
     AND `vllm-sr/d3-mini` (4.0B, noncausal_full_attention) on `system1_decide_val` (707)
     and `system1_decide_test` (628 x 7 = 4,396 typed decisions), with val temperature
     calibration and real batch=1 per-request latency (p50/p99 ms) & VRAM!
  2. TRUE Zero-LoRA Full Fine-Tune (ALL 2.21B backbone + 255-way FP32 readout params
     trainable, ZERO LoRA!) of `vllm-sr/d3.1-nano` on `system1_decide_train` (5,022 x 7
     = 35,154 typed decisions) using `d3_format.py`'s exact prompt contract -> saves a
     full `d3-code-readout-v1` checkpoint and re-evaluates via the official `D3` runtime!

Note: vllm-sr/d3 generates 0 tokens (pure System-1 decision readout); Track 2 (`extract`)
and Track 3 (`write`/`rewrite`) are N/A for d3 (recorded honestly in results JSON).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from decide_prompts import BOOL_TO_NOUL, build_d3_questions
from zelo_metrics import compute_decide_metrics


def _load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def eval_d3_model(model_ref: str, data_dir: Path, verify: str = "fast", tag: str = "") -> dict:
    from transformers import AutoModel

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load = time.time()
    kw = {"trust_remote_code": True}
    if verify != "fast":
        kw["verify"] = verify
    try:
        model = AutoModel.from_pretrained(model_ref, **kw)
    except TypeError:
        kw.pop("verify", None)
        model = AutoModel.from_pretrained(model_ref, **kw)

    vram_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[Arm1-d3/{tag}] Loaded {model_ref} in {time.time()-t_load:.1f}s | VRAM={vram_gib:.2f} GiB", flush=True)

    val_rows = _load_jsonl(data_dir / "system1_decide_val.jsonl")
    test_rows = _load_jsonl(data_dir / "system1_decide_test.jsonl")

    # Warmup 3 requests
    for r in val_rows[:3]:
        model.system_one(state=r["state"], questions=build_d3_questions(r))
    torch.cuda.synchronize()

    def run_split(rows: List[dict], split_name: str) -> Tuple[List[dict], List[float]]:
        recs: List[dict] = []
        lats: List[float] = []
        t0 = time.time()
        for idx, r in enumerate(rows):
            qs = build_d3_questions(r)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            out = model.system_one(state=r["state"], questions=qs)
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - ts) * 1000.0)
            ans_map = out.get("answers", {})
            for q in r["questions"]:
                qname = q["name"]
                opts = q["options"]
                a = ans_map.get(qname, {})
                pmap = a.get("probabilities", {})
                if q["type"] == "boolean":
                    if "noul" in a:
                        p_true = float(a["noul"])
                        probs = [1.0 - p_true, p_true] if opts == ["no", "yes"] else [p_true, 1.0 - p_true]
                    else:
                        probs = [float(pmap.get(BOOL_TO_NOUL[o], 1e-12)) for o in opts]
                else:
                    probs = [float(pmap.get(o, 1e-12)) for o in opts]
                logits = [math.log(max(p, 1e-12)) for p in probs]
                recs.append({
                    "id": r["id"],
                    "qname": qname,
                    "options": opts,
                    "gold": q["answer"],
                    "logits": logits,
                })
            if (idx + 1) % 200 == 0 or (idx + 1) == len(rows):
                print(
                    f"  [d3/{tag}/{split_name}] {idx+1}/{len(rows)} dt={time.time()-t0:.1f}s "
                    f"med_lat={sorted(lats)[len(lats)//2]:.1f}ms",
                    flush=True,
                )
        return recs, lats

    val_recs, _ = run_split(val_rows, "val")
    test_recs, test_lats = run_split(test_rows, "test")
    metrics = compute_decide_metrics(val_recs, test_recs, test_lats)
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    metrics["vram_gib"] = round(vram_gib, 3)
    metrics["peak_vram_gib"] = round(peak_gib, 3)
    print(
        f"[Arm1-d3/{tag}] RESULT: mean_7q_acc={metrics['mean_7q_acc_pct']}% | "
        f"verdict_acc={metrics['verdict_acc_pct']}% macro_f1={metrics['verdict_macro_f1_pct']}% | "
        f"cov@1%err={metrics['mean_7q_cov_at_1pct_err']}% | p50={metrics['req_p50_ms']}ms p99={metrics['req_p99_ms']}ms | "
        f"VRAM={metrics['vram_gib']} GiB",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def _import_local_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def train_d3_full_ft(
    base_model: str,
    data_dir: Path,
    out_dir: Path,
    epochs: int = 2,
    lr_backbone: float = 2e-5,
    lr_readout: float = 1e-4,
    batch_size: int = 8,
    grad_accum: int = 4,
) -> Path:
    """
    TRUE Zero-LoRA Full Fine-Tune of vllm-sr/d3.1-nano (ALL backbone + 255-way readout params)!
    Preserves exact `d3-code-readout-v1` format, tokenizer, `prefix_bidir` attention mode,
    and FP32 readout weights so the resulting checkpoint runs natively through `D3` runtime!
    """
    import bitsandbytes as bnb
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    from transformers import AutoModel, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = Path(snapshot_download(base_model))
    t0 = time.time()

    # Load exact d3_format & d3_runtime modules from the checkpoint snapshot
    if str(snap_dir) not in sys.path:
        sys.path.insert(0, str(snap_dir))
    d3_fmt = _import_local_module(snap_dir / "d3_format.py", "d3_format")
    d3_rt = _import_local_module(snap_dir / "d3_runtime.py", "d3_runtime")

    tok = AutoTokenizer.from_pretrained(str(snap_dir))
    tok.padding_side = "left"
    pad_id = tok.pad_token_id

    # Load backbone directly (Qwen3_5Model) + readout [255, hidden]
    device = torch.device("cuda:0")
    backbone = AutoModel.from_pretrained(
        str(snap_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
    ).to(device)
    lm = backbone.language_model if hasattr(backbone, "language_model") else backbone

    # Freeze unused vision tower if present; unfreeze 100% of language_model + readout (ZERO LoRA!)
    for p in backbone.parameters():
        p.requires_grad_(False)
    for p in lm.parameters():
        p.requires_grad_(True)
    if hasattr(lm, "gradient_checkpointing_enable"):
        lm.gradient_checkpointing_enable()
    if hasattr(lm, "config"):
        lm.config.use_cache = False

    readout_init = load_file(str(snap_dir / "readout.safetensors"))["weight"].to(device=device, dtype=torch.float32)
    readout_param = nn.Parameter(readout_init.clone(), requires_grad=True)

    n_train = sum(p.numel() for p in lm.parameters() if p.requires_grad) + readout_param.numel()
    print(f"[Arm1-d3/FullFT] ZERO-LoRA Full Fine-Tune: {n_train:,} trainable params (100% text backbone + readout)", flush=True)

    # Check if PromptEncoder supports gradient flow for prefix_bidir!
    dec_cfg = json.loads((snap_dir / "decision_config.json").read_text())
    attn_mode = dec_cfg.get("attention_mode", "causal")
    encoder = d3_rt.PromptEncoder(lm) if attn_mode in ("noncausal_full_attention", "prefix_bidir") else None
    print(f"[Arm1-d3/FullFT] attention_mode={attn_mode} | encoder={type(encoder).__name__ if encoder else None}", flush=True)

    # Tokenize all 5,022 x 7 = 35,154 typed decisions using EXACT d3_format.render() + encode_split()!
    codes = dec_cfg["codes"]
    train_rows = _load_jsonl(data_dir / "system1_decide_train.jsonl")
    examples: List[Tuple[List[int], int, int, int]] = []  # (input_ids, state_tok_cnt, n_opts, gold_idx)
    for r in train_rows:
        qs = build_d3_questions(r)
        for q in r["questions"]:
            qname = q["name"]
            q_obj = d3_rt.normalize_question(qs[qname])
            prompt_txt = d3_fmt.render(tok, r["state"], q_obj.rendered, codes)
            if attn_mode == "prefix_bidir":
                ids, stc = d3_fmt.encode_split(tok, prompt_txt, r["state"])
                if len(ids) > 1536:
                    ids = ids[:1536]
                    stc = min(stc, len(ids) - 1)
            else:
                ids = tok(prompt_txt, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
                stc = len(ids)
            opts = q["options"]
            gold_idx = opts.index(q["answer"])
            examples.append((ids, stc, len(opts), gold_idx))

    print(f"[Arm1-d3/FullFT] Tokenized {len(examples):,} (state, question) pairs in {time.time()-t0:.1f}s", flush=True)

    opt = bnb.optim.AdamW8bit(
        [
            {"params": [p for p in lm.parameters() if p.requires_grad], "lr": lr_backbone},
            {"params": [readout_param], "lr": lr_readout},
        ],
        weight_decay=0.01,
    )
    steps_per_ep = max(1, len(examples) // (batch_size * grad_accum))
    tot_steps = steps_per_ep * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(tot_steps, 1), eta_min=lr_backbone * 0.05)

    def encode_batch(inp: torch.Tensor, att: torch.Tensor, stcs: List[int]) -> torch.Tensor:
        if encoder is not None:
            embeds = lm.embed_tokens(inp)
            if attn_mode == "prefix_bidir":
                lengths = att.sum(dim=1).tolist()
                safe_stcs = [max(1, min(int(s), int(l) - 1)) for s, l in zip(stcs, lengths)]
                blocks = d3_rt.StateBlocks.of(width=int(inp.shape[1]), lengths=lengths, states=safe_stcs)
                return encoder(embeds, att, blocks=blocks)[:, -1, :]
            return encoder(embeds, att)[:, -1, :]
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        return lm(input_ids=inp, attention_mask=att, position_ids=pos, use_cache=False).last_hidden_state[:, -1, :]

    # Quick probe on 1 batch to confirm PromptEncoder API & non-zero grad flow; fallback to causal if needed
    use_encoder = encoder is not None
    if use_encoder:
        try:
            probe_ids = torch.tensor([examples[0][0]], dtype=torch.long, device=device)
            probe_att = torch.ones_like(probe_ids)
            h = encode_batch(probe_ids, probe_att, [examples[0][1]])
            lg = h.float() @ readout_param[: examples[0][2]].T
            loss = F.cross_entropy(lg, torch.tensor([examples[0][3]], device=device))
            loss.backward()
            gn = sum(float(p.grad.norm().item()) for p in lm.parameters() if p.grad is not None)
            assert gn > 0.0, "Zero grad through PromptEncoder!"
            opt.zero_grad(set_to_none=True)
            print(f"[Arm1-d3/FullFT] PromptEncoder ({attn_mode}) grad check PASS (gn={gn:.4f})", flush=True)
        except Exception as e:
            print(f"[Arm1-d3/FullFT] PromptEncoder grad fallback ({e}) -> causal lm forward (will update decision_config attention_mode=causal)", flush=True)
            encoder = None
            attn_mode = "causal"
            opt.zero_grad(set_to_none=True)

    lm.train()
    saved_attn_impl = lm.config._attn_implementation
    if encoder is not None and attn_mode == "prefix_bidir":
        # Keep d3_prefix_bidir active across gradient-checkpointing backward recompute!
        lm.config._attn_implementation = d3_rt.BLOCK_ATTENTION
    step = 0
    for ep in range(epochs):
        # Length-bucketed shuffle (buckets of 256 -> huge speedup with minimal padding!)
        rng = random.Random(42 + ep)
        shuffled = list(examples)
        rng.shuffle(shuffled)
        batches = []
        for k in range(0, len(shuffled), 256):
            chunk = sorted(shuffled[k : k + 256], key=lambda x: len(x[0]))
            for j in range(0, len(chunk), batch_size):
                batches.append(chunk[j : j + batch_size])
        rng.shuffle(batches)

        opt.zero_grad(set_to_none=True)
        recent = []
        micro = 0
        for batch in batches:
            max_l = max(len(x[0]) for x in batch)
            B = len(batch)
            inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((B, max_l), dtype=torch.long, device=device)
            stcs = []
            for bi, (seq, stc, _no, _gi) in enumerate(batch):
                L = len(seq)
                # Left-padding (matches D3 runtime!)
                inp[bi, max_l - L :] = torch.tensor(seq, dtype=torch.long, device=device)
                att[bi, max_l - L :] = 1
                stcs.append(stc)

            h_last = encode_batch(inp, att, stcs).float()  # [B, H]
            all_logits = h_last @ readout_param.T          # [B, 255]
            losses = []
            for bi, (_seq, _stc, n_opts, gold_idx) in enumerate(batch):
                losses.append(F.cross_entropy(all_logits[bi : bi + 1, :n_opts], torch.tensor([gold_idx], device=device)))
            loss = torch.stack(losses).mean()
            (loss / grad_accum).backward()
            recent.append(float(loss.item()))
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(list(lm.parameters()) + [readout_param], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 100 == 0 or step == tot_steps:
                    print(
                        f"  [Arm1-d3/FullFT] ep={ep+1}/{epochs} step={step}/{tot_steps} "
                        f"loss={sum(recent[-100:])/max(len(recent[-100:]),1):.4f} dt={time.time()-t0:.1f}s",
                        flush=True,
                    )

    # Restore stock attention impl and save complete d3-code-readout-v1 package cleanly!
    lm.config._attn_implementation = saved_attn_impl
    ckpt_dir = out_dir / "d3_1_nano_fullft"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    save_file({"weight": readout_param.detach().cpu().contiguous()}, str(ckpt_dir / "readout.safetensors"))
    # Copy runtime scripts and decision_config (updating attention_mode if changed)
    for fn in snap_dir.iterdir():
        if fn.suffix == ".py" or fn.name in ("decision_config.json", "chat_template.jinja"):
            shutil.copy2(str(fn), str(ckpt_dir / fn.name))
    dec_cfg["attention_mode"] = attn_mode
    (ckpt_dir / "decision_config.json").write_text(json.dumps(dec_cfg, indent=2), encoding="utf-8")
    # Remove stale MODEL_MANIFEST.json so D3 loads cleanly with updated weights
    mf = ckpt_dir / "MODEL_MANIFEST.json"
    if mf.exists():
        mf.unlink()
    print(f"[Arm1-d3/FullFT] Saved checkpoint -> {ckpt_dir} in {time.time()-t0:.1f}s", flush=True)

    del backbone, lm, readout_param, opt
    gc.collect()
    torch.cuda.empty_cache()
    return ckpt_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--skip-zs", action="store_true")
    ap.add_argument("--skip-mini", action="store_true")
    ap.add_argument("--skip-ft", action="store_true")
    ap.add_argument("--eval-existing-ft", default="")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res_path = out_dir / "arm1_results.json"
    if res_path.exists():
        results = json.loads(res_path.read_text(encoding="utf-8"))
    else:
        results = {
            "arm": "arm1_vllm_sr_d3",
            "zero_lora": True,
            "notes": "d3 generates 0 tokens (System-1 decision readout only); extract & write/rewrite are N/A.",
        }

    if not args.skip_zs:
        results["zero_shot_d3_1_nano"] = eval_d3_model("vllm-sr/d3.1-nano", data_dir, tag="zs-d3.1-nano")
        (out_dir / "arm1_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
        if not args.skip_mini:
            results["zero_shot_d3_mini"] = eval_d3_model("vllm-sr/d3-mini", data_dir, tag="zs-d3-mini")
            (out_dir / "arm1_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    if args.eval_existing_ft:
        results["full_ft_d3_1_nano"] = eval_d3_model(args.eval_existing_ft, data_dir, verify="none", tag="ft-d3.1-nano")
        (out_dir / "arm1_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    elif not args.skip_ft:
        ckpt_dir = train_d3_full_ft("vllm-sr/d3.1-nano", data_dir, out_dir, epochs=args.epochs, batch_size=16, grad_accum=2)
        results["full_ft_d3_1_nano"] = eval_d3_model(str(ckpt_dir), data_dir, verify="none", tag="ft-d3.1-nano")
        (out_dir / "arm1_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"[Arm1-d3] ALL DONE -> {out_dir / 'arm1_results.json'}", flush=True)


if __name__ == "__main__":
    main()
