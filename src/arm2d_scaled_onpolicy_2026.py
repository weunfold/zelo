#!/usr/bin/env python3
"""
Arm 2D — Stratified Scaled Pure On-Policy 2026 Post-Training (ZERO Off-Policy SFT/DFT!)
on OMNI-MODAL `maritaca-ai/S5-nano` (100% Vision Preserved + Full Text Output + No-Dumber Gate):

Directly builds on our silicon discovery from Arm 2C (which got +3.33pp SMARTER on general_30,
kept 100% live 10-image vision, and beat Arm 2B by +7.6pp on quarantined OOD holdout, with only
500 unbalanced on-policy steps!):
  - Stratified 5-bucket schedule (ZERO rare-class starvation!):
      * 30% Statutory BLOCK / ESCALATE + 14 BR Laws grounding (`laws_sft_grounding.jsonl`)
      * 20% REWRITE balanced strictly 1:1:1 across REPLY / REWRITE / OK
      * 30% PII PT-BR real + AnonyMED-BR + hard PT-BR + EN (2:1 MASK:OK)
      * 10% DECIDE 7-question `pt-codes-v1`
      * 10% Fresh General PT-BR/EN Chat Self-Distillation Anchor (0 overlap w/ No-Dumber Gate!)
  - Stage 1: 900 steps MIT/ETH Privileged On-Policy SDFT (Reverse KL vs frozen pi_0 teacher)
  - Stage 2: 500 steps Qwen GSPO/SAPO + DeepSeek RLVR (G=4, deterministic oracles across
             compliance + balanced REPLY/REWRITE/OK + PII + DECIDE, anchored to frozen pi_0!)
  - Optimizer: Hybrid Muon + AdamW8bit, ZERO LoRA, vision tower frozen & 100% intact.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List

import torch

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
from modern_ft_2026 import HybridMuonAdamW, run_gspo_rlvr, run_sdft_on_policy


# Fresh general-chat anchor prompts (STRICTLY ZERO OVERLAP with anti_forgetting_gate.py's 30 anchors!)
GENERAL_ANCHOR_PROMPTS = [
    ("Você é um assistente útil em português.", "Explique em duas frases por que o céu é azul."),
    ("Você é um assistente útil em português.", "Qual a diferença entre juro simples e juro composto? Responda de forma clara."),
    ("Você é um assistente útil em português.", "Escreva uma função Python curta que conte vogais em uma string."),
    ("You are a helpful assistant.", "Summarize how HTTPS protects web traffic in two sentences."),
    ("Você é um assistente útil em português.", "Se um trem viaja a 90 km/h por 2 horas e meia, qual distância percorre?"),
    ("You are a helpful assistant.", "What is the time complexity of merge sort and why?"),
    ("Você é um assistente útil em português.", "Liste três boas práticas para criar senhas seguras."),
    ("Você é um assistente útil em português.", "Um cliente disse que achou o frete caro. Sugira uma resposta educada em 2 linhas."),
    ("You are a helpful assistant.", "If 4 workers build a wall in 6 days, how many days take 8 workers at the same pace?"),
    ("Você é um assistente útil em português.", "Qual é a capital de Pernambuco e em qual região do Brasil ela fica?"),
    ("Você é um assistente útil em português.", "Explique a diferença entre uma lista e um dicionário em Python."),
    ("You are a helpful assistant.", "Give a brief two-sentence overview of photosynthesis."),
    ("Você é um assistente útil em português.", "Converta 25 graus Celsius para Fahrenheit mostrando a conta."),
    ("Você é um assistente útil em português.", "Resuma o que faz um banco de dados relacional em uma frase."),
    ("You are a helpful assistant.", "Explain what an API rate limit is in plain English."),
    ("Você é um assistente útil em português.", "Dê dois exemplos de verbos irregulares em português e conjugue no passado."),
]


def build_stratified_sdft_stream(data_dir: Path, n_steps: int, seed: int = 2028) -> List[dict]:
    """Build exact stratified round-robin SDFT schedule so NO rare class (BLOCK/ESCALATE/REPLY/DECIDE) starves."""
    rng = random.Random(seed)
    sft_rows = _load_jsonl(data_dir / "train_with_laws_sft.jsonl")
    rew_rows = _load_jsonl(data_dir / "system1_rewrite_train.jsonl")
    dec_rows = _load_jsonl(data_dir / "system1_decide_train.jsonl")
    law_sft_path = data_dir / "laws_sft_grounding.jsonl"
    law_rows = _load_jsonl(law_sft_path) if law_sft_path.exists() else []

    # Bucket 1: Compliance BLOCK/ESCALATE + 14 BR law grounding
    b_comp = []
    for r in sft_rows:
        if r.get("verdict") in ("BLOCK", "ESCALATE") or r.get("task") == "legal_reference":
            it = dict(r)
            it["rlvr_kind"] = "zelo_extract"
            b_comp.append(it)
    for r in law_rows:
        if "messages" in r and len(r["messages"]) >= 3:
            it = dict(r)
            it["rlvr_kind"] = "zelo_extract"
            b_comp.append(it)
    rng.shuffle(b_comp)

    # Bucket 2: REWRITE strictly balanced 1:1:1 across REPLY / REWRITE / OK!
    by_act: Dict[str, List[dict]] = {"REPLY": [], "REWRITE": [], "OK": []}
    for r in rew_rows:
        act = r["messages"][-1]["content"].strip().splitlines()[0].strip().upper()
        key = "REPLY" if act.startswith("REPLY") else ("REWRITE" if act.startswith("REWRITE") else "OK")
        it = dict(r)
        it["rlvr_kind"] = "zelo_rewrite"
        by_act[key].append(it)
    for k in by_act:
        rng.shuffle(by_act[k])
    b_rew: List[dict] = []
    max_len = max(len(v) for v in by_act.values())
    for i in range(max_len):
        for k in ("REPLY", "REWRITE", "OK"):
            if by_act[k]:
                b_rew.append(by_act[k][i % len(by_act[k])])

    # Bucket 3: PII (real PT-BR + AnonyMED + hard + EN, 2:1 MASK:OK)
    pii_mask = [dict(r, rlvr_kind="zelo_extract") for r in sft_rows if r.get("verdict") == "MASK"]
    pii_ok = [dict(r, rlvr_kind="zelo_extract") for r in sft_rows if r.get("verdict") == "OK"]
    rng.shuffle(pii_mask)
    rng.shuffle(pii_ok)
    b_pii: List[dict] = []
    for i in range(min(len(pii_mask), 4000)):
        b_pii.append(pii_mask[i])
        if i % 2 == 0 and pii_ok:
            b_pii.append(pii_ok[(i // 2) % len(pii_ok)])

    # Bucket 4: DECIDE 7-question code readout (balanced across BLOCK/ESCALATE and OK/MASK!)
    block_esc = [r for r in dec_rows if r["questions"][0]["answer"] in ("BLOCK", "ESCALATE")]
    ok_mask = [r for r in dec_rows if r["questions"][0]["answer"] not in ("BLOCK", "ESCALATE")]
    rng.shuffle(block_esc)
    rng.shuffle(ok_mask)
    dec_sel = block_esc + ok_mask[: len(block_esc) * 2]
    rng.shuffle(dec_sel)
    b_dec: List[dict] = []
    for r in dec_sel:
        for msgs, _qn, _gc in render_decide_training_messages(r):
            b_dec.append({"messages": msgs, "rlvr_kind": "zelo_decide", "verdict": "DECIDE"})
    rng.shuffle(b_dec)

    # Bucket 5: General chat anchor (empty gold hint -> pure frozen pi_0 preservation!)
    b_gen: List[dict] = [
        {"messages": [{"role": "system", "content": s}, {"role": "user", "content": u}, {"role": "assistant", "content": ""}], "rlvr_kind": "general_anchor"}
        for s, u in GENERAL_ANCHOR_PROMPTS
    ]

    # Build deterministic 10-slot pattern repeated across n_steps:
    # 3 compliance, 2 balanced rewrite, 3 PII, 1 decide, 1 general_anchor
    pattern = ["comp", "pii", "rew", "comp", "pii", "dec", "comp", "rew", "pii", "gen"]
    buckets = {"comp": b_comp, "rew": b_rew, "pii": b_pii, "dec": b_dec, "gen": b_gen}
    ptrs = {k: 0 for k in buckets}
    stream: List[dict] = []
    for s in range(n_steps):
        bk = pattern[s % len(pattern)]
        arr = buckets[bk]
        stream.append(arr[ptrs[bk] % len(arr)])
        ptrs[bk] += 1
    print(
        f"[Arm2D/StratifiedPool] Built {len(stream)} SDFT steps | "
        f"comp={len(b_comp)} rew_bal={len(b_rew)} (REPLY={len(by_act['REPLY'])},REW={len(by_act['REWRITE'])},OK={len(by_act['OK'])}) "
        f"pii={len(b_pii)} dec={len(b_dec)} gen_anchor={len(b_gen)}",
        flush=True,
    )
    return stream, buckets


def build_stratified_gspo_stream(buckets: Dict[str, List[dict]], n_steps: int) -> List[dict]:
    # 3 compliance, 3 balanced rewrite (REPLY/REWRITE/OK), 2 PII, 2 DECIDE!
    pattern = ["comp", "rew", "pii", "dec", "comp", "rew", "pii", "dec", "comp", "rew"]
    ptrs = {k: 137 for k in buckets}
    stream: List[dict] = []
    for s in range(n_steps):
        bk = pattern[s % len(pattern)]
        arr = buckets[bk]
        stream.append(arr[ptrs[bk] % len(arr)])
        ptrs[bk] += 1
    return stream


def run_stratified_sdft_no_shuffle(
    student_model,
    teacher_model,
    tok,
    ordered_stream: List[dict],
    optimizer: HybridMuonAdamW,
    base_lr_muon: float,
    base_lr_adam: float,
    max_new_tokens: int = 112,
    device: str = "cuda:0",
    tag: str = "Arm2D/Stratified-SDFT",
) -> dict:
    """Ordered stratified MIT/ETH SDFT preserving exact bucket balance (and pure base-anchor for general_anchor!)."""
    import math
    import torch.nn.functional as F

    t0 = time.time()
    n_steps = len(ordered_stream)
    kl_hist: List[float] = []
    teacher_model.eval()

    for step, item in enumerate(ordered_stream, 1):
        sys_msg = item["messages"][0]["content"]
        usr_msg = item["messages"][1]["content"]
        gold_ans = item["messages"][2]["content"]
        is_gen_anchor = item.get("rlvr_kind") == "general_anchor"

        stud_prompt = _format_chat(tok, [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}], True)
        if is_gen_anchor or not gold_ans.strip():
            # Pure base-policy anchor: Teacher sees exact same general prompt (locks general/chat mode!)
            teach_prompt = stud_prompt
        else:
            priv_sys = (
                sys_msg
                + "\n\n[REFERENCIA PRIVILEGIADA DO PROFESSOR — USE COMO GUIA EXATO PARA RESPONDER AO CASO ABAIXO]:\n"
                + gold_ans
            )
            teach_prompt = _format_chat(tok, [{"role": "system", "content": priv_sys}, {"role": "user", "content": usr_msg}], True)

        student_model.eval()
        s_enc = tok([stud_prompt], add_special_tokens=False, truncation=True, max_length=1280, return_tensors="pt").to(device)
        s_plen = int(s_enc.input_ids.shape[1])
        m_new = 12 if item.get("rlvr_kind") == "zelo_decide" else max_new_tokens
        with torch.no_grad():
            gen = student_model.generate(
                input_ids=s_enc.input_ids,
                attention_mask=s_enc.attention_mask,
                max_new_tokens=m_new,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            ).detach().clone()
        comp_ids = gen[0, s_plen:].detach().clone()
        if comp_ids.numel() < 1:
            continue

        t_p_ids = tok(teach_prompt, add_special_tokens=False, truncation=True, max_length=1536).input_ids
        t_plen = len(t_p_ids)
        t_full = torch.cat([torch.tensor(t_p_ids, dtype=torch.long, device=device), comp_ids], dim=0).unsqueeze(0)
        s_full = gen.detach().clone()
        comp_len = int(comp_ids.numel())

        with torch.no_grad():
            t_out = teacher_model(input_ids=t_full, use_cache=False)
            t_logits = t_out.logits[0, t_plen - 1 : t_plen - 1 + comp_len, :].float()
            del t_out
            t_log_probs = F.log_softmax(t_logits, dim=-1)
            del t_logits

        student_model.train()
        optimizer.zero_grad(set_to_none=True)
        prog = step / max(n_steps, 1)
        lr_mult = 0.30 * (0.5 * (1.0 + math.cos(math.pi * prog)))
        optimizer.set_lr_scale(max(lr_mult, 0.04), base_lr_muon, base_lr_adam)

        s_out = student_model(input_ids=s_full, use_cache=False)
        s_logits = s_out.logits[0, s_plen - 1 : s_plen - 1 + comp_len, :].float()
        del s_out
        s_log_probs = F.log_softmax(s_logits, dim=-1)
        del s_logits
        s_probs = torch.exp(s_log_probs)
        rkl = (s_probs * (s_log_probs - t_log_probs)).sum(dim=-1).mean()
        rkl.backward()
        torch.nn.utils.clip_grad_norm_(optimizer.all_params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        kl_hist.append(float(rkl.item()))

        if step % 50 == 0 or step == n_steps:
            print(
                f"  [{tag}] step={step}/{n_steps} mean_rKL50={sum(kl_hist[-50:])/max(len(kl_hist[-50:]),1):.4f} dt={time.time()-t0:.1f}s",
                flush=True,
            )

    student_model.eval()
    return {
        "n_steps": n_steps,
        "applied_steps": len(kl_hist),
        "mean_rkl_first50": round(sum(kl_hist[:50]) / max(len(kl_hist[:50]), 1), 4) if kl_hist else 0.0,
        "mean_rkl_last50": round(sum(kl_hist[-50:]) / max(len(kl_hist[-50:]), 1), 4) if kl_hist else 0.0,
        "sdft_seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sdft-steps", type=int, default=900)
    ap.add_argument("--rlvr-steps", type=int, default=500)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    t0 = time.time()
    data_dir = Path(args.data_dir)
    holdout_path = Path(args.holdout)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok, snap_dir = load_s5_nano_omnimodal("maritaca-ai/S5-nano", device=str(device))
    gate_before = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="arm2d-BEFORE", device=str(device))

    ref_model, _, _ = load_s5_nano_omnimodal("maritaca-ai/S5-nano", device=str(device))
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    for name, p in model.named_parameters():
        p.requires_grad_("visual" not in name)
    model.gradient_checkpointing_enable()
    model.config.use_cache = True

    lr_muon, lr_adam = 7e-5, 1.5e-5
    opt = HybridMuonAdamW(list(model.named_parameters()), lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=0.01)

    sdft_stream, buckets = build_stratified_sdft_stream(data_dir, args.sdft_steps)
    gspo_stream = build_stratified_gspo_stream(buckets, args.rlvr_steps)

    print(f"[Arm2D/Scaled-Pure-OnPolicy] Running {args.sdft_steps} Stratified SDFT + {args.rlvr_steps} Stratified GSPO/SAPO RLVR (ZERO SFT/DFT!)...", flush=True)
    sdft_stats = run_stratified_sdft_no_shuffle(model, ref_model, tok, sdft_stream, opt, lr_muon, lr_adam, device=str(device))
    print(f"[Arm2D/Stratified-SDFT] Stats: {json.dumps(sdft_stats)}", flush=True)

    # Mid-point No-Dumber check right after SDFT!
    gate_mid = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="arm2d-POST-SDFT", device=str(device))

    rlvr_stats = run_gspo_rlvr(
        model=model,
        tok=tok,
        prompts_pool=gspo_stream,
        format_chat_fn=_format_chat,
        optimizer=opt,
        base_lr_muon=lr_muon,
        base_lr_adam=lr_adam,
        n_steps=args.rlvr_steps,
        group_size=4,
        kl_beta=0.06,
        max_new_tokens=128,
        device=str(device),
        tag="Arm2D/Stratified-GSPO-SAPO",
        ref_model=ref_model,
    )
    print(f"[Arm2D/Stratified-GSPO-SAPO] Stats: {json.dumps(rlvr_stats)}", flush=True)

    del ref_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    model.config.use_cache = True
    gate_after = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="arm2d-AFTER-FINAL", device=str(device))

    ckpt_dir = out_dir / "s5_nano_arm2d_scaled_onpolicy"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    for extra in ("preprocessor_config.json", "video_preprocessor_config.json", "image_processor_config.json", "chat_template.jinja"):
        if (snap_dir / extra).exists():
            shutil.copy2(str(snap_dir / extra), str(ckpt_dir / extra))

    vis_check = verify_vision_tower_intact(model, str(device))
    ft_dec = eval_code_readout_decide(model, tok, data_dir, tag="arm2d-scaled-onpolicy")
    ft_gen = eval_generative_tracks(model, tok, data_dir, holdout_path, tag="arm2d-scaled-onpolicy")

    res = {
        "arm": "arm2d_s5_nano_omnimodal_stratified_scaled_pure_onpolicy",
        "technique": f"ZERO off-policy SFT/DFT! Stratified {args.sdft_steps} MIT/ETH SDFT (w/ 10% General Chat Anchor + 1:1:1 REPLY/REWRITE/OK + 30% Compliance) + {args.rlvr_steps} Qwen GSPO/SAPO RLVR (G=4, Base-KL=0.06, Hybrid Muon)",
        "zero_lora": True,
        "checkpoint": str(ckpt_dir),
        "train_seconds": round(time.time() - t0, 1),
        "sdft_on_policy": sdft_stats,
        "rlvr_gspo_sapo": rlvr_stats,
        "vision_preservation": vis_check,
        "no_dumber_gate_before": gate_before,
        "no_dumber_gate_post_sdft": gate_mid,
        "no_dumber_gate_after": gate_after,
        "decide": ft_dec,
        "extract_splits": ft_gen["extract_splits"],
        "rewrite": ft_gen["rewrite"],
    }
    res_path = out_dir / "arm2d_results.json"
    res_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[Arm2D-Scaled-Pure-OnPolicy] ALL DONE -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
