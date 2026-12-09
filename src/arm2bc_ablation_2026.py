#!/usr/bin/env python3
"""
Arm 2B & Arm 2C — 2026 Regime-1 Anti-Forgetting Post-Training A/B on OMNI-MODAL `maritaca-ai/S5-nano`
(100% Vision Preserved + Full Text Output + Live General & 10-Image Vision "No-Dumber" Gate!):

Compares head-to-head against Arm 2A (Full-FT Hybrid Muon + DFT + Base-KL + SDFT + GSPO/SAPO):
  - Arm 2B — Thinking Machines / John Schulman "LoRA Without Regret" (Merged -> 0 runtime overhead!):
      * High-rank r=128, alpha=256 applied to EVERY SINGLE linear layer in `language_model`
        (ALL MLP + GDN + Attention projections — never attention-only!), vision tower 100% untouched!
      * 10x higher LR (2e-4) per Schulman 2025/2026.
      * Exact Base-KL Anchoring & MIT/ETH SDFT using ZERO extra VRAM (toggling `lora_scale=0.0`
        yields bit-exact frozen base pi_0 logits on the fly!).
      * Stage 1 CPT (14 BR laws) -> Stage 2 DFT + Base-KL Anchor -> Stage 3A SDFT -> Stage 3B GSPO/SAPO RLVR
      * Cleanly merged into BF16 base weights before eval & export!
  - Arm 2C — Pure On-Policy Post-Training (ZERO Off-Policy SFT/DFT!):
      * MIT/ETH SDFT (300 privileged in-context on-policy self-distillation steps across all Zelo
        domains + 14 BR laws + rewrite + decide) -> Qwen GSPO/SAPO + DeepSeek RLVR (200 steps, G=4,
        verifiable deterministic oracles + Base-KL Anchor).
      * Directly measures the pure zero-forgetting on-policy ceiling on Zelo v3 + Live No-Dumber Gate!
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from anti_forgetting_gate import run_full_no_dumber_gate
from arm2_maritaca import (
    _format_chat,
    _load_jsonl,
    eval_code_readout_decide,
    eval_generative_tracks,
    load_s5_nano_omnimodal,
    verify_vision_tower_intact,
)
from decide_prompts import render_decide_training_messages
from modern_ft_2026 import (
    HybridMuonAdamW,
    dft_causal_lm_loss,
    run_gspo_rlvr,
    run_sdft_on_policy,
)


# ---------------------------------------------------------------------------
# Pure-PyTorch Schulman "LoRA Without Regret" (All-Layer High-Rank r=128 + Merge!)
# ---------------------------------------------------------------------------

class AllLayerLoRALinear(nn.Module):
    """
    Drop-in zero-dependency LoRA linear wrapper supporting instant `set_scale(0.0)`
    so the EXACT frozen base policy pi_0 is queried in-place with ZERO extra VRAM!
    """

    def __init__(self, base: nn.Linear, rank: int = 128, alpha: float = 256.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        dev, dt = base.weight.device, base.weight.dtype
        self.rank = rank
        self.default_scale = float(alpha) / float(rank)
        self.active_scale = self.default_scale
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.active_scale == 0.0:
            return out
        return out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.active_scale

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.default_scale
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        return self.base


def inject_schulman_all_layer_lora(model, rank: int = 128, alpha: float = 256.0) -> Tuple[List[AllLayerLoRALinear], int, int]:
    """
    Apply Schulman "LoRA Without Regret" to EVERY nn.Linear inside `model.model.language_model`
    (all Attention + GDN + MLP layers), leaving `model.model.visual` & `embed_tokens` untouched!
    Also wraps `lm_head`? No, keep `lm_head` frozen or full-FT; here wrap ALL decoder linear layers
    and keep `lm_head` trainable (or tied) cleanly!
    """
    for p in model.parameters():
        p.requires_grad_(False)

    wrappers: List[AllLayerLoRALinear] = []
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model

    def recurse(mod: nn.Module, prefix: str = ""):
        for child_name, child in list(mod.named_children()):
            full = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= 64:
                r_eff = min(rank, min(child.in_features, child.out_features) // 2)
                w = AllLayerLoRALinear(child, rank=r_eff, alpha=alpha * (r_eff / rank))
                setattr(mod, child_name, w)
                wrappers.append(w)
            else:
                recurse(child, full)

    recurse(lm)
    n_lora = sum(p.numel() for w in wrappers for p in (w.lora_A, w.lora_B))
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"[Arm2B/Schulman-LoRA] Wrapped {len(wrappers)} ALL-LAYER linear modules (Attn+GDN+MLP) "
        f"at r={rank}, alpha={alpha} | trainable={n_lora:,} / {n_tot:,} ({100.0*n_lora/n_tot:.2f}%)",
        flush=True,
    )
    return wrappers, n_lora, n_tot


@contextlib.contextmanager
def base_pi0_context(wrappers: List[AllLayerLoRALinear]):
    """Temporarily zero LoRA scale -> bit-exact frozen base pi_0 with ZERO extra VRAM!"""
    saved = [w.active_scale for w in wrappers]
    for w in wrappers:
        w.active_scale = 0.0
    try:
        yield
    finally:
        for w, s in zip(wrappers, saved):
            w.active_scale = s


def merge_schulman_lora_in_place(model) -> int:
    """Merge all AllLayerLoRALinear adapters back into stock BF16 nn.Linear (0 serving overhead!)."""
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    merged = 0

    def recurse(mod: nn.Module):
        nonlocal merged
        for child_name, child in list(mod.named_children()):
            if isinstance(child, AllLayerLoRALinear):
                setattr(mod, child_name, child.merged_linear())
                merged += 1
            else:
                recurse(child)

    recurse(lm)
    print(f"[Arm2B/Schulman-LoRA] Merged {merged} all-layer adapters cleanly into BF16 weights (0 runtime overhead!)", flush=True)
    return merged


class BasePolicyAdapterProxy:
    """Exposes frozen pi_0 (via lora_scale=0.0) as a teacher/ref_model with ZERO extra VRAM!"""

    def __init__(self, model, wrappers: List[AllLayerLoRALinear]):
        self._model = model
        self._wrappers = wrappers

    def eval(self):
        return self

    def __call__(self, *args, **kwargs):
        was_train = self._model.training
        self._model.eval()
        try:
            with torch.no_grad(), base_pi0_context(self._wrappers):
                return self._model(*args, **kwargs)
        finally:
            if was_train:
                self._model.train()


class AdamWWrapper:
    """Uniform optimizer interface matching HybridMuonAdamW for run_sdft_on_policy & run_gspo_rlvr."""

    def __init__(self, params: List[nn.Parameter], lr: float, weight_decay: float = 0.01):
        import bitsandbytes as bnb

        self.all_params = list(params)
        self.opt = bnb.optim.AdamW8bit(self.all_params, lr=lr, weight_decay=weight_decay)

    def zero_grad(self, set_to_none: bool = True):
        self.opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.opt.step()

    def set_lr_scale(self, factor: float, base_muon: float, base_adam: float):
        for g in self.opt.param_groups:
            g["lr"] = base_adam * factor


def build_hard_onpolicy_pool(data_dir: Path) -> List[dict]:
    """Balanced high-signal TRAIN-ONLY pool covering ALL Zelo v3 tasks (zero test/val leakage!)."""
    sft_rows = _load_jsonl(data_dir / "train_with_laws_sft.jsonl")
    rew_rows = _load_jsonl(data_dir / "system1_rewrite_train.jsonl")
    dec_rows = _load_jsonl(data_dir / "system1_decide_train.jsonl")

    pool: List[dict] = []
    # 1. All statutory BLOCK / ESCALATE & clinical AnonyMED rows
    for r in sft_rows:
        if r.get("verdict") in ("BLOCK", "ESCALATE") or "AnonyMED" in str(r.get("source", "")):
            it = dict(r)
            it["rlvr_kind"] = "zelo_extract"
            pool.append(it)
    # 2. Balanced PT-BR & EN PII + OK rows
    pii_sub = [r for r in sft_rows if r.get("verdict") in ("OK", "MASK") and "AnonyMED" not in str(r.get("source", ""))]
    random.Random(77).shuffle(pii_sub)
    for r in pii_sub[:600]:
        it = dict(r)
        it["rlvr_kind"] = "zelo_extract"
        pool.append(it)
    # 3. All rewrite/reply rows (upsampled 2x for rich on-policy coverage)
    for r in rew_rows * 2:
        it = dict(r)
        it["rlvr_kind"] = "zelo_rewrite"
        pool.append(it)
    # 4. Balanced decide code-readout rows (for SDFT)
    rng = random.Random(99)
    rng.shuffle(dec_rows)
    for r in dec_rows[:250]:
        for msgs, _qn, _gc in render_decide_training_messages(r):
            pool.append({"messages": msgs, "rlvr_kind": "zelo_extract", "verdict": "DECIDE"})
    return pool


# ---------------------------------------------------------------------------
# ARM 2B: Schulman "LoRA Without Regret" (All-Layer r=128, 10x LR, Merged!)
# ---------------------------------------------------------------------------

def run_arm2b_schulman_lora(data_dir: Path, holdout_path: Path, out_dir: Path, rank: int = 128, rlvr_steps: int = 100) -> dict:
    device = torch.device("cuda:0")
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tok, snap_dir = load_s5_nano_omnimodal("maritaca-ai/S5-nano", device=str(device))
    gate_before = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="arm2b-BEFORE", device=str(device))

    wrappers, n_lora, n_tot = inject_schulman_all_layer_lora(model, rank=rank, alpha=float(rank * 2))
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    # Required by gradient_checkpointing when input embeddings are frozen!
    try:
        model.enable_input_require_grads()
    except Exception:
        emb = model.get_input_embeddings()
        if emb is not None:
            emb.register_forward_hook(lambda _m, _i, o: o.requires_grad_(True))

    lr_lora = 2e-4  # Schulman 10x Full-FT LR rule!
    trainable = [p for w in wrappers for p in (w.lora_A, w.lora_B)]
    opt = AdamWWrapper(trainable, lr=lr_lora, weight_decay=0.01)
    ref_proxy = BasePolicyAdapterProxy(model, wrappers)

    # Stage 1: CPT on 14 official BR laws
    cpt_rows = _load_jsonl(data_dir / "laws_cpt.jsonl")
    cpt_seqs = [torch.tensor(tok(r["text"], add_special_tokens=True, truncation=True, max_length=2048).input_ids, dtype=torch.long) for r in cpt_rows]
    cpt_seqs = [s for s in cpt_seqs if len(s) >= 32]
    opt.set_lr_scale(0.5, lr_lora, lr_lora)
    print(f"[Arm2B/Stage1-CPT] {len(cpt_seqs)} BR law chunks x 2 ep @ lr={lr_lora*0.5}", flush=True)
    model.train()
    for ep in range(2):
        random.Random(42 + ep).shuffle(cpt_seqs)
        opt.zero_grad(set_to_none=True)
        losses = []
        for i, ids in enumerate(cpt_seqs):
            inp = ids.unsqueeze(0).to(device)
            out = model(input_ids=inp, labels=inp, use_cache=False)
            (out.loss / 4.0).backward()
            losses.append(float(out.loss.item()))
            if (i + 1) % 4 == 0 or (i + 1) == len(cpt_seqs):
                torch.nn.utils.clip_grad_norm_(opt.all_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(f"  [Arm2B/CPT] ep={ep+1}/2 mean_loss={sum(losses)/len(losses):.4f} dt={time.time()-t0:.1f}s", flush=True)

    # Stage 2: DFT (ICLR 2026) + Zero-VRAM Base-KL Anchor (toggling lora_scale=0.0!)
    sft_rows = _load_jsonl(data_dir / "train_with_laws_sft.jsonl")
    rew_rows = _load_jsonl(data_dir / "system1_rewrite_train.jsonl")
    dec_rows = _load_jsonl(data_dir / "system1_decide_train.jsonl")
    rng = random.Random(42)
    block_esc = [r for r in dec_rows if r["questions"][0]["answer"] in ("BLOCK", "ESCALATE")]
    ok_mask = [r for r in dec_rows if r["questions"][0]["answer"] not in ("BLOCK", "ESCALATE")]
    rng.shuffle(ok_mask)
    dec_selected = block_esc + ok_mask[: max(0, 2000 - len(block_esc))]
    dec_msgs = [msgs for r in dec_selected for msgs, _qn, _gc in render_decide_training_messages(r)]
    all_msgs = [r["messages"] for r in sft_rows] + [r["messages"] for r in rew_rows] * 5 + dec_msgs

    examples: List[Tuple[List[int], int]] = []
    for msgs in all_msgs:
        p_ids = tok(_format_chat(tok, msgs[:-1], True), add_special_tokens=False, truncation=True, max_length=1536).input_ids
        f_ids = tok(_format_chat(tok, msgs, False), add_special_tokens=False, truncation=True, max_length=1920).input_ids
        if len(f_ids) > len(p_ids) + 1:
            examples.append((f_ids, len(p_ids)))

    batch_size, grad_accum = 12, 3  # ~36 effective batch, huge VRAM headroom without ref_model copy!
    tot_steps = max(1, len(examples) // (batch_size * grad_accum))
    print(f"[Arm2B/Stage2-DFT] {len(examples):,} rows | bs={batch_size}x{grad_accum} | total_steps={tot_steps} | lr={lr_lora}", flush=True)

    erng = random.Random(100)
    erng.shuffle(examples)
    batches = []
    for k in range(0, len(examples), 256):
        chunk = sorted(examples[k : k + 256], key=lambda x: len(x[0]))
        for j in range(0, len(chunk), batch_size):
            batches.append(chunk[j : j + batch_size])
    erng.shuffle(batches)

    model.train()
    opt.zero_grad(set_to_none=True)
    step, micro = 0, 0
    recent_dft, recent_ce, recent_kl = [], [], []
    for batch in batches:
        max_l = max(len(x[0]) for x in batch)
        inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=device)
        att = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
        lbl = torch.full((len(batch), max_l), -100, dtype=torch.long, device=device)
        for bi, (seq, p_len) in enumerate(batch):
            L = len(seq)
            t_seq = torch.tensor(seq, dtype=torch.long, device=device)
            inp[bi, :L] = t_seq
            att[bi, :L] = 1
            lbl[bi, p_len:L] = t_seq[p_len:L]
        out = model(input_ids=inp, attention_mask=att, use_cache=False)
        ref_lg = None
        kl_beta = 0.0
        if micro % 3 == 0:
            ref_lg = ref_proxy(input_ids=inp, attention_mask=att, use_cache=False).logits
            kl_beta = 0.05
        loss, raw_ce, kl_val = dft_causal_lm_loss(out.logits, lbl, ref_logits=ref_lg, kl_anchor_beta=kl_beta)
        del ref_lg, out
        (loss / grad_accum).backward()
        recent_dft.append(float(loss.item()))
        recent_ce.append(raw_ce)
        if kl_beta > 0.0:
            recent_kl.append(kl_val)
        micro += 1
        if micro % grad_accum == 0:
            step += 1
            warm = max(1, int(0.05 * tot_steps))
            scale = (step / warm) if step <= warm else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(tot_steps - warm, 1))))
            opt.set_lr_scale(scale, lr_lora, lr_lora)
            torch.nn.utils.clip_grad_norm_(opt.all_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 100 == 0 or step == tot_steps:
                print(
                    f"  [Arm2B/Schulman-DFT-KL] step={step}/{tot_steps} "
                    f"dft={sum(recent_dft[-100:])/max(len(recent_dft[-100:]),1):.4f} "
                    f"ce={sum(recent_ce[-100:])/max(len(recent_ce[-100:]),1):.4f} "
                    f"kl={sum(recent_kl[-34:])/max(len(recent_kl[-34:]),1):.4f} dt={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Stage 3A: SDFT (60 steps) + Stage 3B: GSPO/SAPO RLVR (100 steps) using exact Zero-VRAM base pi_0 proxy!
    pool = build_hard_onpolicy_pool(data_dir)
    model.config.use_cache = True
    sdft_stats = run_sdft_on_policy(model, ref_proxy, tok, pool, _format_chat, opt, lr_lora, lr_lora, n_steps=60, device=str(device), tag="Arm2B/SDFT")
    rlvr_stats = run_gspo_rlvr(model, tok, [x for x in pool if x.get("verdict") != "DECIDE"], _format_chat, opt, lr_lora, lr_lora, n_steps=rlvr_steps, group_size=4, device=str(device), tag="Arm2B/GSPO-SAPO", ref_model=ref_proxy)

    # Merge adapters cleanly into BF16 weights -> ZERO serving overhead!
    merged_n = merge_schulman_lora_in_place(model)
    gate_after = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="arm2b-AFTER-MERGED", device=str(device))

    ckpt_dir = out_dir / "s5_nano_schulman_lora128_merged"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    for extra in ("preprocessor_config.json", "video_preprocessor_config.json", "image_processor_config.json", "chat_template.jinja"):
        if (snap_dir / extra).exists():
            shutil.copy2(str(snap_dir / extra), str(ckpt_dir / extra))

    vis_check = verify_vision_tower_intact(model, str(device))
    ft_dec = eval_code_readout_decide(model, tok, data_dir, tag="arm2b-schulman")
    ft_gen = eval_generative_tracks(model, tok, data_dir, holdout_path, tag="arm2b-schulman")

    res = {
        "arm": "arm2b_s5_nano_omnimodal_schulman_all_layer_lora_r128_merged",
        "technique": f"Schulman LoRA Without Regret (ALL {merged_n} Attn+GDN+MLP linear layers, r={rank}, 10x LR={lr_lora}, merged) + CPT + DFT + Base-KL + SDFT + GSPO/SAPO RLVR",
        "lora_trainable_params": n_lora,
        "total_params": n_tot,
        "checkpoint": str(ckpt_dir),
        "train_seconds": round(time.time() - t0, 1),
        "sdft_on_policy": sdft_stats,
        "rlvr_gspo_sapo": rlvr_stats,
        "vision_preservation": vis_check,
        "no_dumber_gate_before": gate_before,
        "no_dumber_gate_after": gate_after,
        "decide": ft_dec,
        "extract_splits": ft_gen["extract_splits"],
        "rewrite": ft_gen["rewrite"],
    }
    del model, opt, wrappers
    gc.collect()
    torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# ARM 2C: Pure On-Policy Post-Training (MIT/ETH SDFT + Qwen GSPO/SAPO, ZERO SFT/DFT!)
# ---------------------------------------------------------------------------

def run_arm2c_pure_onpolicy(
    data_dir: Path,
    holdout_path: Path,
    out_dir: Path,
    sdft_steps: int = 300,
    rlvr_steps: int = 200,
) -> dict:
    device = torch.device("cuda:0")
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tok, snap_dir = load_s5_nano_omnimodal("maritaca-ai/S5-nano", device=str(device))
    gate_before = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="arm2c-BEFORE", device=str(device))

    ref_model, _, _ = load_s5_nano_omnimodal("maritaca-ai/S5-nano", device=str(device))
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # ZERO LoRA, ZERO off-policy SFT/DFT — pure on-policy post-training with Hybrid Muon!
    for name, p in model.named_parameters():
        p.requires_grad_("visual" not in name)
    model.gradient_checkpointing_enable()
    model.config.use_cache = True

    lr_muon, lr_adam = 6e-5, 1.5e-5
    opt = HybridMuonAdamW(list(model.named_parameters()), lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=0.01)
    pool = build_hard_onpolicy_pool(data_dir)
    print(f"[Arm2C/Pure-OnPolicy] ZERO off-policy SFT/DFT! Running {sdft_steps} SDFT + {rlvr_steps} GSPO/SAPO RLVR steps (pool={len(pool)})...", flush=True)

    # Stage 1: Pure MIT/ETH SDFT (Privileged On-Policy Self-Distillation)
    sdft_stats = run_sdft_on_policy(
        student_model=model,
        teacher_model=ref_model,
        tok=tok,
        prompts_pool=pool,
        format_chat_fn=_format_chat,
        optimizer=opt,
        base_lr_muon=lr_muon,
        base_lr_adam=lr_adam,
        n_steps=sdft_steps,
        max_new_tokens=112,
        device=str(device),
        tag="Arm2C/Pure-SDFT",
    )
    print(f"[Arm2C/Pure-SDFT] Stats: {json.dumps(sdft_stats)}", flush=True)

    # Stage 2: Pure Qwen GSPO/SAPO + DeepSeek RLVR (Verifiable Deterministic Zelo Oracles + Base-KL Anchor!)
    rlvr_pool = [x for x in pool if x.get("verdict") != "DECIDE"]
    rlvr_stats = run_gspo_rlvr(
        model=model,
        tok=tok,
        prompts_pool=rlvr_pool,
        format_chat_fn=_format_chat,
        optimizer=opt,
        base_lr_muon=lr_muon,
        base_lr_adam=lr_adam,
        n_steps=rlvr_steps,
        group_size=4,
        max_new_tokens=128,
        device=str(device),
        tag="Arm2C/Pure-GSPO-SAPO",
        ref_model=ref_model,
    )
    print(f"[Arm2C/Pure-GSPO-SAPO] Stats: {json.dumps(rlvr_stats)}", flush=True)

    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    model.config.use_cache = True
    gate_after = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="arm2c-AFTER-ONPOLICY", device=str(device))
    ckpt_dir = out_dir / "s5_nano_pure_onpolicy_sdft_gspo"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    for extra in ("preprocessor_config.json", "video_preprocessor_config.json", "image_processor_config.json", "chat_template.jinja"):
        if (snap_dir / extra).exists():
            shutil.copy2(str(snap_dir / extra), str(ckpt_dir / extra))

    vis_check = verify_vision_tower_intact(model, str(device))
    ft_dec = eval_code_readout_decide(model, tok, data_dir, tag="arm2c-onpolicy")
    ft_gen = eval_generative_tracks(model, tok, data_dir, holdout_path, tag="arm2c-onpolicy")

    res = {
        "arm": "arm2c_s5_nano_omnimodal_pure_onpolicy_sdft_gspo",
        "technique": f"ZERO off-policy SFT/DFT! Pure On-Policy MIT/ETH SDFT ({sdft_steps} steps) + Qwen GSPO/SAPO + DeepSeek RLVR ({rlvr_steps} steps, G=4, Base-KL Anchor, Hybrid Muon)",
        "zero_lora": True,
        "checkpoint": str(ckpt_dir),
        "train_seconds": round(time.time() - t0, 1),
        "sdft_on_policy": sdft_stats,
        "rlvr_gspo_sapo": rlvr_stats,
        "vision_preservation": vis_check,
        "no_dumber_gate_before": gate_before,
        "no_dumber_gate_after": gate_after,
        "decide": ft_dec,
        "extract_splits": ft_gen["extract_splits"],
        "rewrite": ft_gen["rewrite"],
    }
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", choices=["all", "2b", "2c"], default="all")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    holdout_path = Path(args.holdout)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "arm2bc_results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    # Run Arm 2C FIRST (~25 min — super fast pure on-policy results!) -> then Arm 2B (~45 min)!
    if args.only in ("all", "2c"):
        results["arm2c_pure_onpolicy"] = run_arm2c_pure_onpolicy(data_dir, holdout_path, out_dir / "arm2c")
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    if args.only in ("all", "2b"):
        results["arm2b_schulman_lora128"] = run_arm2b_schulman_lora(data_dir, holdout_path, out_dir / "arm2b")
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"[Arm2BC-2026-Ablation] ALL DONE -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
