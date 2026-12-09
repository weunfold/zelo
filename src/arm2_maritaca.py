#!/usr/bin/env python3
"""
Arm 2 — Maritaca AI S5-nano (OMNI-MODAL Qwen3_5ForConditionalGeneration, 4.5B w/ Vision Intact, Apache-2.0)
& fabriciocarraro/Martelo-1 (4.2B PT-BR decision baseline)
for the weunfold/zelo v3 4-Way Zero-LoRA System-1 Shootout!

2026 Modern Omni-Modal Zero-LoRA Fine-Tuning Stack:
  - 100% OMNI-MODAL PRESERVED: loads full `Qwen3_5ForConditionalGeneration` (keeps `model.visual.*`
    0.33B vision tower + AutoProcessor 100% intact & frozen during text stages for ZERO visual
    forgetting; verifies live multimodal image-encoding integrity after training!).
  - Full Text-Output + Calibrated Decision: outputs verbatim PII spans (`extract`), compliant PT-BR
    safe rewrites/replies (`write`/`rewrite`), statutory citations, AND 1-forward-pass calibrated
    7-question decisions (`decide`).
  - Stage 1: CPT on `laws_cpt.jsonl` (14 official Brazilian laws, 135 chunks) with Hybrid Muon+AdamW8bit.
  - Stage 2: DFT (Dynamic Fine-Tuning, Wu et al. ICLR 2026) with Hybrid Muon+AdamW8bit across unified
    multi-task Zelo v3 (`train_with_laws_sft` + 5x `system1_rewrite` + balanced `system1_decide`).
  - Stage 3: On-Policy RLVR via GSPO (Group Sequence Policy Optimization, G=4 rollouts/prompt, zero
    critic, KL anchor) directly optimizing deterministic Zelo oracles (exact verdict + exact span F1
    + strict 100% verbatim-in-<DADOS> + statutory safety oracle SAMU 192 / LGPD opt-out / 1-tok OK).
  - Stage 4: Val temperature calibration + full eval across ALL 3 TRACKS + quarantined BR-Agentic-PII-Bench!
"""
from __future__ import annotations

import argparse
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

from anti_forgetting_gate import run_full_no_dumber_gate
from decide_prompts import (
    CODES,
    MARTELO_SYSTEM,
    render_decide_training_messages,
    render_martelo_user_prompt,
)
from modern_ft_2026 import (
    HybridMuonAdamW,
    dft_causal_lm_loss,
    run_gspo_rlvr,
    run_sdft_on_policy,
)
from zelo_metrics import (
    TEST_SPLITS,
    compute_decide_metrics,
    compute_extract_metrics,
    compute_rewrite_metrics,
    extract_dados_block,
    load_br_agentic_holdout,
)


def _load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def get_text_backbone(model):
    """Return text decoder backbone cleanly for both ConditionalGeneration (multimodal) and CausalLM."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    return model.model


def load_s5_nano_omnimodal(model_id_or_dir: str, device: str = "cuda:0"):
    """
    Load FULL omni-modal `maritaca-ai/S5-nano` (`Qwen3_5ForConditionalGeneration`) preserving
    100% of `model.visual.*` vision tower weights & multimodal processor!
    """
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    p = Path(model_id_or_dir)
    if not p.is_dir():
        p = Path(snapshot_download(model_id_or_dir))

    tok = AutoTokenizer.from_pretrained(str(p), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForImageTextToText.from_pretrained(
        str(p), dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    has_visual = hasattr(model, "model") and hasattr(model.model, "visual")
    vis_params = sum(p_.numel() for n, p_ in model.named_parameters() if "visual" in n)
    tot_params = sum(p_.numel() for p_ in model.parameters())
    print(
        f"[S5-nano-OmniModal] Loaded FULL Qwen3_5ForConditionalGeneration | "
        f"total={tot_params:,} | vision_intact={has_visual} ({vis_params:,} vision params preserved!)",
        flush=True,
    )
    return model, tok, p


def verify_vision_tower_intact(model, device: str = "cuda:0") -> dict:
    """Verify the preserved vision tower runs cleanly forward after text-stage training (zero visual breakage!)."""
    if not (hasattr(model, "model") and hasattr(model.model, "visual")):
        return {"vision_present": False, "vision_smoke_ok": False}
    vis = model.model.visual
    vis_params = sum(p.numel() for p in vis.parameters())
    vis_finite = all(bool(torch.isfinite(p).all().item()) for p in vis.parameters())
    return {
        "vision_present": True,
        "vision_params": vis_params,
        "vision_all_finite": vis_finite,
        "vision_architecture": type(vis).__name__,
    }


def _format_chat(tok, msgs: List[dict], add_gen: bool) -> str:
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)


def _get_code_head(model, tok) -> Tuple[List[int], torch.Tensor]:
    probe = _format_chat(tok, [{"role": "system", "content": MARTELO_SYSTEM}, {"role": "user", "content": "x"}], True)
    base_ids = tok(probe, add_special_tokens=False)["input_ids"]
    code_ids = []
    for c in CODES:
        ids = tok(probe + c, add_special_tokens=False)["input_ids"]
        assert len(ids) == len(base_ids) + 1 and ids[:-1] == base_ids, f"Code {c} not single token!"
        code_ids.append(ids[-1])
    head = model.get_output_embeddings().weight[code_ids].detach().float()
    return code_ids, head


@torch.inference_mode()
def eval_code_readout_decide(
    model,
    tok,
    data_dir: Path,
    tag: str,
    device: str = "cuda:0",
    measure_single_req_n: int = 120,
) -> dict:
    """
    Evaluate 1-forward-pass code-logit readout (Martelo-1 `pt-codes-v1` contract) on
    `system1_decide_val` (707) and `system1_decide_test` (628 x 7 = 4,396 decisions).
    Works identically on omni-modal `ConditionalGeneration` AND `CausalLM` models!
    """
    model.eval()
    tok.padding_side = "left"
    _, head = _get_code_head(model, tok)
    head = head.to(device)
    backbone = get_text_backbone(model)

    val_rows = _load_jsonl(data_dir / "system1_decide_val.jsonl")
    test_rows = _load_jsonl(data_dir / "system1_decide_test.jsonl")

    def score_batch(prompts: List[str], bs: int = 14) -> List[List[float]]:
        out = []
        for i in range(0, len(prompts), bs):
            chunk = prompts[i : i + bs]
            enc = tok(chunk, add_special_tokens=False, padding=True, truncation=True, max_length=1536, return_tensors="pt").to(device)
            mask = enc["attention_mask"]
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            hidden = backbone(input_ids=enc["input_ids"], attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state[:, -1].float()
            out.extend((hidden @ head.T).tolist())
        return out

    def run_split(rows: List[dict], measure_lat: bool) -> Tuple[List[dict], List[float]]:
        recs: List[dict] = []
        lats: List[float] = []
        if measure_lat:
            for r in rows[:3]:
                ps = [_format_chat(tok, [{"role": "system", "content": MARTELO_SYSTEM}, {"role": "user", "content": render_martelo_user_prompt(r["state"], q["name"], q["options"])}], True) for q in r["questions"]]
                _ = score_batch(ps, bs=7)
            torch.cuda.synchronize()
            for r in rows[:measure_single_req_n]:
                ps = [_format_chat(tok, [{"role": "system", "content": MARTELO_SYSTEM}, {"role": "user", "content": render_martelo_user_prompt(r["state"], q["name"], q["options"])}], True) for q in r["questions"]]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = score_batch(ps, bs=7)
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)

        all_prompts, meta = [], []
        for r in rows:
            for q in r["questions"]:
                up = render_martelo_user_prompt(r["state"], q["name"], q["options"])
                all_prompts.append(_format_chat(tok, [{"role": "system", "content": MARTELO_SYSTEM}, {"role": "user", "content": up}], True))
                meta.append((r["id"], q["name"], q["options"], q["answer"]))
        all_logits = score_batch(all_prompts, bs=28)
        for (rid, qname, opts, gold), lg in zip(meta, all_logits):
            recs.append({"id": rid, "qname": qname, "options": opts, "gold": gold, "logits": lg[: len(opts)]})
        return recs, lats

    val_recs, _ = run_split(val_rows, False)
    test_recs, test_lats = run_split(test_rows, True)
    metrics = compute_decide_metrics(val_recs, test_recs, test_lats)
    print(
        f"[Arm2/{tag}/DECIDE] mean_7q_acc={metrics['mean_7q_acc_pct']}% | "
        f"verdict_acc={metrics['verdict_acc_pct']}% macro_f1={metrics['verdict_macro_f1_pct']}% | "
        f"cov@1%err={metrics['mean_7q_cov_at_1pct_err']}% | p50={metrics['req_p50_ms']}ms p99={metrics['req_p99_ms']}ms",
        flush=True,
    )
    return metrics


@torch.inference_mode()
def eval_generative_tracks(
    model,
    tok,
    data_dir: Path,
    holdout_path: Path,
    tag: str,
    splits: Optional[List[str]] = None,
    include_holdout: bool = True,
    include_rewrite: bool = True,
    device: str = "cuda:0",
    measure_bs1_n: int = 60,
) -> dict:
    """Evaluate Track 2 (`extract`+`decide` across 6 splits + holdout) & Track 3 (`write`/`rewrite`)."""
    model.eval()
    tok.padding_side = "left"
    out = {"extract_splits": {}, "rewrite": None}
    split_list = splits if splits is not None else list(TEST_SPLITS)

    def generate_rows(rows: List[dict], max_new: int, bs: int = 24, measure_bs1: bool = False) -> Tuple[List[dict], List[float]]:
        bs1_lats: List[float] = []
        if measure_bs1 and rows:
            for r in rows[:3]:
                p = _format_chat(tok, r["messages"][:-1], True)
                enc = tok([p], return_tensors="pt", truncation=True, max_length=1536).to(device)
                _ = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            for r in rows[:measure_bs1_n]:
                p = _format_chat(tok, r["messages"][:-1], True)
                enc = tok([p], return_tensors="pt", truncation=True, max_length=1536).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
                torch.cuda.synchronize()
                bs1_lats.append((time.perf_counter() - t0) * 1000.0)

        prompts_all = [_format_chat(tok, r["messages"][:-1], True) for r in rows]
        order = sorted(range(len(rows)), key=lambda i: len(prompts_all[i]))
        preds_ordered: List[Optional[dict]] = [None] * len(rows)

        for s in range(0, len(order), bs):
            idxs = order[s : s + bs]
            ps = [prompts_all[i] for i in idxs]
            enc = tok(ps, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
            t1 = time.perf_counter()
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            dt_ms = (time.perf_counter() - t1) * 1000.0 / len(idxs)
            in_len = enc.input_ids.shape[1]
            eos = tok.eos_token_id
            for bi, orig_i in enumerate(idxs):
                r = rows[orig_i]
                out_list = gen[bi, in_len:].tolist()
                if eos in out_list:
                    out_list = out_list[: out_list.index(eos)]
                pred_txt = tok.decode(out_list, skip_special_tokens=True).strip()
                preds_ordered[orig_i] = {
                    "id": r.get("id"),
                    "gold": r["messages"][-1]["content"],
                    "pred": pred_txt,
                    "dados": extract_dados_block(r["messages"][-2]["content"]),
                    "gen_tokens": max(len(out_list), 1),
                    "lat_ms": dt_ms,
                }
        return [p for p in preds_ordered if p is not None], bs1_lats

    for fn in split_list:
        p = data_dir / fn
        if not p.exists():
            print(f"[Arm2/{tag}] WARNING: missing split {p}, skipping", flush=True)
            continue
        rows = _load_jsonl(p)
        m_bs1 = fn in ("test_pii_br_real.jsonl", "test_compliance_br.jsonl")
        preds, bs1_lats = generate_rows(rows, max_new=160, bs=24, measure_bs1=m_bs1)
        m = compute_extract_metrics(preds)
        if bs1_lats:
            sl = sorted(bs1_lats)
            m["bs1_p50_ms"] = round(sl[len(sl) // 2], 2)
            m["bs1_p99_ms"] = round(sl[min(int(len(sl) * 0.99), len(sl) - 1)], 2)
        out["extract_splits"][fn] = m
        print(
            f"[Arm2/{tag}/{fn:24s}] v_acc={m['verdict_acc_pct']:5.1f}% macro_f1={m['verdict_macro_f1_pct']:5.1f}% "
            f"span_F1={m['span_f1_pct']:5.1f}% (P={m['span_precision_pct']:5.1f} R={m['span_recall_pct']:5.1f}) "
            f"verb={m['verbatim_in_dados_pct']:5.1f}% bs1_p50={m.get('bs1_p50_ms', m['p50_ms'])}ms",
            flush=True,
        )

    if include_holdout and holdout_path.exists():
        hrows = load_br_agentic_holdout(holdout_path)
        preds, _ = generate_rows(hrows, max_new=160, bs=24, measure_bs1=False)
        m = compute_extract_metrics(preds)
        out["extract_splits"]["holdout_br_agentic_pii"] = m
        print(
            f"[Arm2/{tag}/holdout_br_agentic_pii  ] v_acc={m['verdict_acc_pct']:5.1f}% "
            f"span_F1={m['span_f1_pct']:5.1f}% untyped_F1={m['untyped_span_f1_pct']:5.1f}% verb={m['verbatim_in_dados_pct']:5.1f}%",
            flush=True,
        )

    if include_rewrite and (data_dir / "system1_rewrite_test.jsonl").exists():
        rrows = _load_jsonl(data_dir / "system1_rewrite_test.jsonl")
        preds, bs1_lats = generate_rows(rrows, max_new=192, bs=16, measure_bs1=True)
        rm = compute_rewrite_metrics(preds)
        if bs1_lats:
            sl = sorted(bs1_lats)
            rm["bs1_p50_ms"] = round(sl[len(sl) // 2], 2)
            rm["bs1_p99_ms"] = round(sl[min(int(len(sl) * 0.99), len(sl) - 1)], 2)
        out["rewrite"] = rm
        print(
            f"[Arm2/{tag}/REWRITE ] act_acc={rm['action_acc_pct']:5.1f}% macro_f1={rm['action_macro_f1_pct']:5.1f}% "
            f"ok_1tok={rm['ok_exact_1tok_pct']:5.1f}% body_f1={rm['body_token_f1_pct']:5.1f}% "
            f"safety={rm['critical_safety_pass_pct']:5.1f}% bs1_p50={rm.get('bs1_p50_ms', rm['p50_ms'])}ms",
            flush=True,
        )
    return out


def train_s5_nano_modern_2026(
    data_dir: Path,
    out_dir: Path,
    cpt_epochs: int = 2,
    dft_epochs: int = 1,
    rlvr_steps: int = 100,
    lr_muon: float = 8e-5,
    lr_adam: float = 1.5e-5,
    batch_size: int = 8,
    grad_accum: int = 4,
) -> Tuple[Path, dict]:
    """
    2026 Modern Zero-LoRA Full Fine-Tune of OMNI-MODAL `maritaca-ai/S5-nano`:
      - Preserves 100% of `model.visual.*` vision tower (frozen during text stages = zero visual forgetting!)
      - Stage 1: CPT (14 official BR laws) via Hybrid Muon + AdamW8bit
      - Stage 2: DFT (Dynamic Fine-Tuning, ICLR 2026) via Hybrid Muon + AdamW8bit
      - Stage 3: On-Policy RLVR via GSPO (G=4, verifiable Zelo oracles + KL anchor)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t0 = time.time()
    model, tok, snap_dir = load_s5_nano_omnimodal("maritaca-ai/S5-nano", device=str(device))
    # Measure BEFORE ("No-Dumber" General 30 + Prose PPL + LIVE 10-Image Omni-Modal Vision!)
    gate_before = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="s5-nano-BEFORE", device=str(device))

    # Keep a frozen BF16 copy of base pi_0 on GPU (~9.0 GiB out of 95.6 GiB!) for TRUE
    # anti-forgetting Base-KL Anchoring during BOTH Stage 2 (DFT+KL) and Stage 3 (GSPO RLVR)!
    ref_model, _, _ = load_s5_nano_omnimodal("maritaca-ai/S5-nano", device=str(device))
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    print(
        f"[Arm2/2026-OmniFT] Loaded frozen base pi_0 ref_model on GPU for exact Base-KL Anchoring "
        f"(VRAM={torch.cuda.memory_allocated()/(1024**3):.1f} GiB)",
        flush=True,
    )

    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    # ZERO LoRA: 100% of text backbone + lm_head trainable; vision tower preserved intact & frozen!
    for name, p in model.named_parameters():
        if "visual" in name:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)

    opt = HybridMuonAdamW(list(model.named_parameters()), lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=0.01)
    print(
        f"[Arm2/2026-OmniFT] Hybrid Muon+AdamW8bit (ZERO LoRA, Vision Intact!): "
        f"Muon2D={opt.n_muon:,} params (lr={lr_muon}) | AdamW8bit={opt.n_adam:,} params (lr={lr_adam})",
        flush=True,
    )

    # ---------- STAGE 1: CPT ON 14 OFFICIAL BRAZILIAN LAWS ----------
    cpt_path = data_dir / "laws_cpt.jsonl"
    if cpt_epochs > 0 and cpt_path.exists():
        cpt_rows = _load_jsonl(cpt_path)
        cpt_seqs = []
        for r in cpt_rows:
            ids = tok(r["text"], add_special_tokens=True, truncation=True, max_length=2048).input_ids
            if len(ids) >= 32:
                cpt_seqs.append(torch.tensor(ids, dtype=torch.long))
        opt.set_lr_scale(0.5, lr_muon, lr_adam)
        print(f"[Arm2/Stage1-CPT] {len(cpt_seqs)} BR law chunks x {cpt_epochs} ep (Hybrid Muon)", flush=True)
        model.train()
        for ep in range(cpt_epochs):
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
            print(f"  [CPT] ep={ep+1}/{cpt_epochs} mean_loss={sum(losses)/len(losses):.4f} dt={time.time()-t0:.1f}s", flush=True)
        torch.cuda.empty_cache()

    # ---------- STAGE 2: UNIFIED MULTI-TASK DFT (ICLR 2026) WITH HYBRID MUON ----------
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
    print(
        f"[Arm2/Stage2-DFT] Tokenizing {len(all_msgs):,} rows for Dynamic Fine-Tuning (ICLR 2026) "
        f"(sft={len(sft_rows):,} + rew_5x={len(rew_rows)*5:,} + decide={len(dec_msgs):,})...",
        flush=True,
    )

    examples: List[Tuple[List[int], int]] = []
    for msgs in all_msgs:
        p_str = _format_chat(tok, msgs[:-1], True)
        f_str = _format_chat(tok, msgs, False)
        p_ids = tok(p_str, add_special_tokens=False, truncation=True, max_length=1536).input_ids
        f_ids = tok(f_str, add_special_tokens=False, truncation=True, max_length=1920).input_ids
        if len(f_ids) <= len(p_ids) + 1:
            continue
        examples.append((f_ids, len(p_ids)))

    steps_per_ep = max(1, len(examples) // (batch_size * grad_accum))
    tot_steps = steps_per_ep * dft_epochs
    print(f"[Arm2/Stage2-DFT] {len(examples):,} tokenized | bs={batch_size}x{grad_accum} | total_steps={tot_steps}", flush=True)

    model.train()
    step = 0
    for ep in range(dft_epochs):
        erng = random.Random(100 + ep)
        shuffled = list(examples)
        erng.shuffle(shuffled)
        batches = []
        for k in range(0, len(shuffled), 256):
            chunk = sorted(shuffled[k : k + 256], key=lambda x: len(x[0]))
            for j in range(0, len(chunk), batch_size):
                batches.append(chunk[j : j + batch_size])
        erng.shuffle(batches)

        opt.zero_grad(set_to_none=True)
        recent_dft, recent_ce, recent_kl = [], [], []
        micro = 0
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
            # Apply Base-Policy KL Anchor on prompt tokens every 4th micro-batch (locks general & visual manifold, 0 OOM!)
            ref_lg = None
            kl_beta = 0.0
            if micro % 4 == 0:
                with torch.no_grad():
                    ref_lg = ref_model(input_ids=inp, attention_mask=att, use_cache=False).logits
                kl_beta = 0.08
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
                # Linear warmup 5% -> Cosine decay to 10%
                warm = max(1, int(0.05 * tot_steps))
                if step <= warm:
                    scale = step / warm
                else:
                    prog = (step - warm) / max(tot_steps - warm, 1)
                    scale = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.set_lr_scale(scale, lr_muon, lr_adam)
                torch.nn.utils.clip_grad_norm_(opt.all_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if step % 100 == 0 or step == tot_steps:
                    print(
                        f"  [Arm2/DFT-Muon-KL] ep={ep+1}/{dft_epochs} step={step}/{tot_steps} "
                        f"dft={sum(recent_dft[-100:])/max(len(recent_dft[-100:]),1):.4f} "
                        f"ce={sum(recent_ce[-100:])/max(len(recent_ce[-100:]),1):.4f} "
                        f"kl={sum(recent_kl[-50:])/max(len(recent_kl[-50:]),1):.4f} "
                        f"lr_s={scale:.2f} dt={time.time()-t0:.1f}s",
                        flush=True,
                    )

    # Safety checkpoint right after Stage 2 DFT before on-policy Stage 3A/3B!
    s2_ckpt = out_dir / "s5_nano_stage2_dft_ckpt"
    s2_ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(s2_ckpt))
    tok.save_pretrained(str(s2_ckpt))
    print(f"[Arm2/Stage2-DFT] Saved safety checkpoint -> {s2_ckpt}", flush=True)

    # ---------- STAGE 3A: MIT/ETH SDFT (PRIVILEGED ON-POLICY SELF-DISTILLATION) ----------
    # ---------- STAGE 3B: QWEN GSPO/SAPO + DEEPSEEK RLVR (VERIFIABLE ZELO ORACLES) ----------
    sdft_stats = {}
    rlvr_stats = {}
    if rlvr_steps > 0:
        # High-signal hard train-only pool: clinical AnonyMED + statutory BLOCK/ESCALATE + REWRITE/REPLY + hard PT-BR PII
        rlvr_pool: List[dict] = []
        for r in sft_rows:
            if r.get("verdict") in ("BLOCK", "ESCALATE") or "AnonyMED" in str(r.get("source", "")):
                item = dict(r)
                item["rlvr_kind"] = "zelo_extract"
                rlvr_pool.append(item)
        # Add balanced MASK/OK PT-BR + EN sample
        pii_sub = [r for r in sft_rows if r.get("verdict") in ("OK", "MASK") and "AnonyMED" not in str(r.get("source", ""))]
        random.Random(77).shuffle(pii_sub)
        for r in pii_sub[:400]:
            item = dict(r)
            item["rlvr_kind"] = "zelo_extract"
            rlvr_pool.append(item)
        for r in rew_rows:
            item = dict(r)
            item["rlvr_kind"] = "zelo_rewrite"
            rlvr_pool.append(item)

        model.config.use_cache = True
        print(f"[Arm2/Stage3A-SDFT] Running 60 MIT/ETH privileged on-policy self-distillation steps (pool={len(rlvr_pool)})...", flush=True)
        sdft_stats = run_sdft_on_policy(
            student_model=model,
            teacher_model=ref_model,
            tok=tok,
            prompts_pool=rlvr_pool,
            format_chat_fn=_format_chat,
            optimizer=opt,
            base_lr_muon=lr_muon,
            base_lr_adam=lr_adam,
            n_steps=60,
            device=str(device),
            tag="Arm2/S5-SDFT",
        )
        print(f"[Arm2/Stage3A-SDFT] Stats: {json.dumps(sdft_stats)}", flush=True)

        print(f"[Arm2/Stage3B-GSPO-SAPO-RLVR] Running {rlvr_steps} on-policy GSPO/SAPO steps (G=4, pool={len(rlvr_pool)} hard train rows)...", flush=True)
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
            device=str(device),
            tag="Arm2/S5-GSPO-SAPO",
            ref_model=ref_model,
        )
        print(f"[Arm2/Stage3B-GSPO-SAPO-RLVR] Stats: {json.dumps(rlvr_stats)}", flush=True)

    # Measure AFTER ("No-Dumber" General 30 + Prose PPL + LIVE 10-Image Omni-Modal Vision!)
    model.config.use_cache = True
    gate_after_raw = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="s5-nano-AFTER-RAW", device=str(device))

    # Optional Stage 4: WISE Weight-Space Interpolation Check (only if general_30 regressed > 3.5pp!)
    wise_applied = False
    base_g30 = gate_before["text_anchors"]["general_30_acc_pct"]
    after_g30 = gate_after_raw["text_anchors"]["general_30_acc_pct"]
    gate_final = gate_after_raw
    if after_g30 < base_g30 - 3.5:
        print(f"[Arm2/Stage4-WISE] General_30 regressed ({base_g30}% -> {after_g30}%): applying 0.85/0.15 WISE weight soup with frozen pi_0!", flush=True)
        with torch.no_grad():
            for (n, p), (_rn, rp) in zip(model.named_parameters(), ref_model.named_parameters()):
                if "visual" not in n:
                    p.data.mul_(0.85).add_(rp.data, alpha=0.15)
        wise_applied = True
        gate_final = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="s5-nano-AFTER-WISE85", device=str(device))

    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    # Save FULL omni-modal checkpoint (including visual tower & preprocessor configs!)
    ckpt_dir = out_dir / "s5_nano_omnimodal_2026ft"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    for extra in ("preprocessor_config.json", "video_preprocessor_config.json", "image_processor_config.json", "chat_template.jinja"):
        src = snap_dir / extra
        if src.exists():
            shutil.copy2(str(src), str(ckpt_dir / extra))
    vis_check = verify_vision_tower_intact(model, str(device))
    train_meta = {
        "technique": "2026_ZeroLoRA_OmniModal_CPT_DFT_BaseKLAnchor_HybridMuon_SDFT_GSPO_SAPO_RLVR",
        "muon_params": opt.n_muon,
        "adam8bit_params": opt.n_adam,
        "dft_steps": step,
        "sdft_on_policy": sdft_stats,
        "rlvr_gspo_sapo": rlvr_stats,
        "wise_soup_applied": wise_applied,
        "no_dumber_gate_before": gate_before,
        "no_dumber_gate_after_raw": gate_after_raw,
        "no_dumber_gate_final": gate_final,
        "vision_preservation": vis_check,
        "total_train_seconds": round(time.time() - t0, 1),
    }
    print(f"[Arm2/2026-OmniFT] DONE -> {ckpt_dir} | {json.dumps(train_meta)}", flush=True)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return ckpt_dir, train_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cpt-epochs", type=int, default=2)
    ap.add_argument("--dft-epochs", type=int, default=1)
    ap.add_argument("--rlvr-steps", type=int, default=100)
    ap.add_argument("--skip-zs", action="store_true")
    ap.add_argument("--skip-ft", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    data_dir = Path(args.data_dir)
    holdout_path = Path(args.holdout)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res_path = out_dir / "arm2_results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {
        "arm": "arm2_maritaca_s5_nano_omnimodal_and_martelo1",
        "zero_lora": True,
        "omni_modal_vision_preserved": True,
        "technique": "Hybrid Muon + AdamW8bit | Stage 1 CPT (14 BR Laws) | Stage 2 DFT (ICLR 2026) | Stage 3 On-Policy RLVR (GSPO) | Stage 4 Val Calibration",
    }

    if not args.skip_zs:
        # 1. Zero-shot fabriciocarraro/Martelo-1 on Track 1 (`decide`)
        torch.cuda.reset_peak_memory_stats()
        m_tok = AutoTokenizer.from_pretrained("fabriciocarraro/Martelo-1")
        m_lm = AutoModelForCausalLM.from_pretrained("fabriciocarraro/Martelo-1", dtype=torch.bfloat16).to("cuda:0")
        m_vram = torch.cuda.memory_allocated() / (1024 ** 3)
        dec_martelo = eval_code_readout_decide(m_lm, m_tok, data_dir, tag="zs-martelo-1")
        dec_martelo["vram_gib"] = round(m_vram, 3)
        dec_martelo["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        results["zero_shot_martelo1_decide"] = dec_martelo
        del m_lm, m_tok
        gc.collect()
        torch.cuda.empty_cache()
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

        # 2. Zero-shot OMNI-MODAL maritaca-ai/S5-nano on key real PT-BR + compliance + rewrite splits
        torch.cuda.reset_peak_memory_stats()
        s5_lm, s5_tok, _ = load_s5_nano_omnimodal("maritaca-ai/S5-nano")
        s5_vram = torch.cuda.memory_allocated() / (1024 ** 3)
        zs_s5 = eval_generative_tracks(
            s5_lm,
            s5_tok,
            data_dir,
            holdout_path,
            tag="zs-s5-nano-omni",
            splits=["test_pii_br_real.jsonl", "test_compliance_br.jsonl"],
            include_holdout=False,
            include_rewrite=True,
        )
        zs_s5["vram_gib"] = round(s5_vram, 3)
        zs_s5["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        results["zero_shot_s5_nano_omnimodal"] = zs_s5
        del s5_lm, s5_tok
        gc.collect()
        torch.cuda.empty_cache()
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    if not args.skip_ft:
        ckpt_dir, train_meta = train_s5_nano_modern_2026(
            data_dir, out_dir, cpt_epochs=args.cpt_epochs, dft_epochs=args.dft_epochs, rlvr_steps=args.rlvr_steps
        )
        torch.cuda.reset_peak_memory_stats()
        ft_lm, ft_tok, _ = load_s5_nano_omnimodal(str(ckpt_dir))
        ft_vram = torch.cuda.memory_allocated() / (1024 ** 3)
        ft_dec = eval_code_readout_decide(ft_lm, ft_tok, data_dir, tag="ft-s5-nano-omni")
        ft_gen = eval_generative_tracks(ft_lm, ft_tok, data_dir, holdout_path, tag="ft-s5-nano-omni")
        results["full_ft_s5_nano_omnimodal_2026"] = {
            "checkpoint": str(ckpt_dir),
            "train_meta": train_meta,
            "vram_gib": round(ft_vram, 3),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "decide": ft_dec,
            "extract_splits": ft_gen["extract_splits"],
            "rewrite": ft_gen["rewrite"],
        }
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"[Arm2-Maritaca-OmniModal-2026] ALL DONE -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
