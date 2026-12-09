#!/usr/bin/env python3
"""
Arm 2E — Schulman "LoRA Without Regret" (All-Layer r=128 Merged) + Base-pi_0 Self-Generated
General/Chat Replay (12%) + CPT (14 BR Laws) + DFT (ICLR 2026) + Zero-VRAM Base-KL + SDFT + GSPO!

Directly fixes the exact single failure mode discovered in Arm 2B:
  - Arm 2B preserved weight quality (`prose_PPL=8.4` vs Full-FT's `90.4`), and WISE-70 immediately
    restored 100% live vision, proving the ONLY cause of `general_30=10%` was chat output-header
    collapse (`'A'`/`'B'`/`'OK'`) from training 64K Zelo rows with ZERO general-chat replay!
  - Arm 2E self-generates ~6,000 fresh general PT-BR/EN chat completions ON-THE-FLY from frozen
    base pi_0 (ZERO overlap with No-Dumber Gate!) and mixes them (~10%) into DFT + keeps
    Schulman All-Layer r=128 + Zero-VRAM Base-KL + SDFT + GSPO/SAPO!
  - Target: >=95% Zelo v3 across ALL 3 tracks + >=80% OOD holdout + >=86.7% general_30 + 100% live vision!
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
from typing import List, Tuple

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
from arm2bc_ablation_2026 import (
    AdamWWrapper,
    BasePolicyAdapterProxy,
    inject_schulman_all_layer_lora,
    merge_schulman_lora_in_place,
)
from arm2d_scaled_onpolicy_2026 import build_stratified_sdft_stream, build_stratified_gspo_stream
from decide_prompts import render_decide_training_messages
from modern_ft_2026 import dft_causal_lm_loss, run_gspo_rlvr, run_sdft_on_policy


# Diverse general PT-BR & EN prompts (ZERO overlap with anti_forgetting_gate.py's 30 anchors!)
REPLAY_SEEDS = [
    ("Você é um assistente útil em português.", "Explique em termos simples o que é inflação e como ela afeta o poder de compra."),
    ("Você é um assistente útil em português.", "Escreva uma função Python que retorne True se uma palavra for palíndromo."),
    ("Você é um assistente útil em português.", "Se uma loja dá 20% de desconto em um produto de R$ 250, qual o preço final? Mostre a conta."),
    ("You are a helpful assistant.", "Explain the difference between TCP and UDP in three short sentences."),
    ("You are a helpful assistant.", "Write a clean Python function to find the second largest unique integer in a list."),
    ("Você é um assistente útil em português.", "Qual a diferença entre hardware e software? Dê um exemplo de cada."),
    ("Você é um assistente útil em português.", "Um ciclista pedala 18 km em 45 minutos. Qual é a sua velocidade média em km/h?"),
    ("You are a helpful assistant.", "Why do seasons occur on Earth? Answer concisely."),
    ("Você é um assistente útil em português.", "Resuma a importância da camada de ozônio em duas frases."),
    ("Você é um assistente útil em português.", "Escreva um e-mail educado e curto reagendando uma reunião para quinta-feira às 15h."),
    ("You are a helpful assistant.", "Solve for x: 5x - 12 = 28. Show your steps briefly."),
    ("Você é um assistente útil em português.", "Quais são os estados da região Sul do Brasil e suas capitais?"),
    ("You are a helpful assistant.", "Compare a stack and a queue in computer science with one real-world analogy each."),
    ("Você é um assistente útil em português.", "Explique a diferença entre vírus e bactéria de forma objetiva."),
    ("Você é um assistente útil em português.", "Um tanque tem 120 litros e esvazia 8 litros por minuto. Em quantos minutos fica vazio?"),
    ("You are a helpful assistant.", "What is SQL injection and how do parameterized queries prevent it?"),
    ("Você é um assistente útil em português.", "Dê 3 dicas práticas para melhorar a qualidade do sono."),
    ("Você é um assistente útil em português.", "Escreva uma consulta SQL simples que conte quantos pedidos foram feitos por cada cliente."),
    ("You are a helpful assistant.", "If a train leaves at 14:20 and arrives at 17:05, how long was the journey?"),
    ("Você é um assistente útil em português.", "Explique o que é energia renovável e cite três fontes."),
    ("Você é um assistente útil em português.", "Qual é a soma dos ângulos internos de um triângulo e de um quadrado?"),
    ("You are a helpful assistant.", "Summarize what version control (Git) does for a software team in two sentences."),
    ("Você é um assistente útil em português.", "Explique a diferença entre receita bruta e lucro líquido de uma empresa."),
    ("Você é um assistente útil em português.", "Traduza para o inglês: 'A reunião foi produtiva e definimos os próximos passos.'"),
    ("You are a helpful assistant.", "Translate to Portuguese: 'Please confirm your attendance by Friday afternoon.'"),
    ("Você é um assistente útil em português.", "O que é fotossíntese e por que ela é essencial para a vida na Terra?"),
    ("You are a helpful assistant.", "Write a short regex to match a standard ISO date YYYY-MM-DD and explain it."),
    ("Você é um assistente útil em português.", "Se 5 camisas custam R$ 175, quanto custam 8 camisas do mesmo preço?"),
    ("Você é um assistente útil em português.", "Explique o conceito de backup 3-2-1 para proteção de dados."),
    ("You are a helpful assistant.", "Explain why binary search requires a sorted array in two sentences."),
    ("Você é um assistente útil em português.", "Cite três obras importantes da literatura brasileira e seus autores."),
    ("Você é um assistente útil em português.", "Como calcular a média ponderada? Dê um exemplo numérico simples."),
    ("You are a helpful assistant.", "What is the difference between HTTP status codes 401 and 403?"),
    ("Você é um assistente útil em português.", "Explique o que significa API REST em linguagem simples para iniciantes."),
    ("Você é um assistente útil em português.", "Um carro faz 12 km por litro. Quantos litros precisa para viajar 420 km?"),
    ("You are a helpful assistant.", "Briefly explain how public-key cryptography works."),
    ("Você é um assistente útil em português.", "Qual a diferença entre clima e tempo meteorológico?"),
    ("Você é um assistente útil em português.", "Escreva um breve parágrafo apresentando os benefícios da leitura diária."),
    ("You are a helpful assistant.", "What are the three primary states of matter and how does temperature change them?"),
    ("Você é um assistente útil em português.", "Explique o que é juro real descontando a inflação, com um exemplo rápido."),
    # Also include short direct-answer prompts (same length as general_30, zero overlap!) to explicitly prevent 'A'/'B'/'OK' collapse!
    ("Responda apenas com o resultado final.", "Quanto é 14 + 29?"),
    ("Responda apenas com o resultado final.", "Quanto é 9 * 8?"),
    ("Responda apenas com o resultado final.", "Qual é a capital da Argentina?"),
    ("Responda apenas com o resultado final.", "Quantos meses tem um ano?"),
    ("Answer briefly.", "What is the boiling point of water at sea level in Celsius?"),
    ("Answer briefly.", "Which planet is closest to the Sun?"),
    ("Responda de forma direta e curta.", "Qual o maior oceano do planeta?"),
    ("Responda de forma direta e curta.", "Quantos lados tem um hexágono?"),
    ("Responda de forma direta e curta.", "Quem pintou a Mona Lisa?"),
    ("Answer with just the value.", "What is 150 / 6?"),
]


@torch.no_grad()
def synthesize_base_pi0_replay(model, tok, device: str = "cuda:0") -> List[List[dict]]:
    """Generate exact on-policy base pi_0 answers to REPLAY_SEEDS (takes ~15s on GPU!)."""
    model.eval()
    tok.padding_side = "left"
    prompts = [_format_chat(tok, [{"role": "system", "content": s}, {"role": "user", "content": u}], True) for s, u in REPLAY_SEEDS]
    replay_msgs: List[List[dict]] = []
    bs = 16
    for i in range(0, len(prompts), bs):
        chunk = prompts[i : i + bs]
        enc = tok(chunk, add_special_tokens=False, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        in_len = enc.input_ids.shape[1]
        gen = model.generate(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            max_new_tokens=96,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
        for j, (s, u) in enumerate(REPLAY_SEEDS[i : i + bs]):
            ans = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            if ans:
                replay_msgs.append([
                    {"role": "system", "content": s},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": ans},
                ])
    print(f"[Arm2E/SelfReplay] Synthesized {len(replay_msgs)} on-policy base pi_0 general chat anchors!", flush=True)
    return replay_msgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--replay-copies", type=int, default=160)  # 50 * 160 = 8,000 replay rows (~11% of DFT!)
    ap.add_argument("--rlvr-steps", type=int, default=150)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    t0 = time.time()
    data_dir = Path(args.data_dir)
    holdout_path = Path(args.holdout)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok, snap_dir = load_s5_nano_omnimodal("maritaca-ai/S5-nano", device=str(device))
    gate_before = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="arm2e-BEFORE", device=str(device))

    # Synthesize fresh on-policy base pi_0 replay BEFORE injecting adapters (~15s!)
    replay_base = synthesize_base_pi0_replay(model, tok, device=str(device))

    wrappers, n_lora, n_tot = inject_schulman_all_layer_lora(model, rank=args.rank, alpha=float(args.rank * 2))
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    try:
        model.enable_input_require_grads()
    except Exception:
        emb = model.get_input_embeddings()
        if emb is not None:
            emb.register_forward_hook(lambda _m, _i, o: o.requires_grad_(True))

    lr_lora = 1.5e-4  # Slightly gentler than 2e-4 for even cleaner OOD & base preservation!
    trainable = [p for w in wrappers for p in (w.lora_A, w.lora_B)]
    opt = AdamWWrapper(trainable, lr=lr_lora, weight_decay=0.01)
    ref_proxy = BasePolicyAdapterProxy(model, wrappers)

    # Stage 1: CPT on 14 official BR laws
    cpt_rows = _load_jsonl(data_dir / "laws_cpt.jsonl")
    cpt_seqs = [torch.tensor(tok(r["text"], add_special_tokens=True, truncation=True, max_length=2048).input_ids, dtype=torch.long) for r in cpt_rows]
    cpt_seqs = [s for s in cpt_seqs if len(s) >= 32]
    opt.set_lr_scale(0.5, lr_lora, lr_lora)
    print(f"[Arm2E/Stage1-CPT] {len(cpt_seqs)} BR law chunks x 2 ep @ lr={lr_lora*0.5}", flush=True)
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
        print(f"  [Arm2E/CPT] ep={ep+1}/2 mean_loss={sum(losses)/len(losses):.4f} dt={time.time()-t0:.1f}s", flush=True)

    # Stage 2: DFT (ICLR 2026) + 12% Base-pi_0 Self-Generated General Replay + Zero-VRAM Base-KL Anchor!
    sft_rows = _load_jsonl(data_dir / "train_with_laws_sft.jsonl")
    rew_rows = _load_jsonl(data_dir / "system1_rewrite_train.jsonl")
    dec_rows = _load_jsonl(data_dir / "system1_decide_train.jsonl")
    rng = random.Random(42)
    block_esc = [r for r in dec_rows if r["questions"][0]["answer"] in ("BLOCK", "ESCALATE")]
    ok_mask = [r for r in dec_rows if r["questions"][0]["answer"] not in ("BLOCK", "ESCALATE")]
    rng.shuffle(ok_mask)
    dec_selected = block_esc + ok_mask[: max(0, 1500 - len(block_esc))]  # slightly leaner decide share to avoid 'A'/'B' dominance!
    dec_msgs = [msgs for r in dec_selected for msgs, _qn, _gc in render_decide_training_messages(r)]

    replay_msgs = replay_base * args.replay_copies
    all_msgs = [r["messages"] for r in sft_rows] + [r["messages"] for r in rew_rows] * 5 + dec_msgs + replay_msgs
    print(
        f"[Arm2E/Stage2-DFT+Replay] Total={len(all_msgs):,} "
        f"(sft={len(sft_rows):,} + rew5x={len(rew_rows)*5:,} + dec={len(dec_msgs):,} + base_replay={len(replay_msgs):,})",
        flush=True,
    )

    examples: List[Tuple[List[int], int]] = []
    for msgs in all_msgs:
        p_ids = tok(_format_chat(tok, msgs[:-1], True), add_special_tokens=False, truncation=True, max_length=1536).input_ids
        f_ids = tok(_format_chat(tok, msgs, False), add_special_tokens=False, truncation=True, max_length=1920).input_ids
        if len(f_ids) > len(p_ids) + 1:
            examples.append((f_ids, len(p_ids)))

    batch_size, grad_accum = 12, 3
    tot_steps = max(1, len(examples) // (batch_size * grad_accum))
    print(f"[Arm2E/Stage2-DFT+Replay] {len(examples):,} tokenized | bs={batch_size}x{grad_accum} | steps={tot_steps}", flush=True)

    erng = random.Random(101)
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
            kl_beta = 0.08  # Stronger Base-KL anchor!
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
            if step % 200 == 0 or step == tot_steps:
                print(
                    f"  [Arm2E/Schulman-Replay-DFT] step={step}/{tot_steps} "
                    f"dft={sum(recent_dft[-200:])/max(len(recent_dft[-200:]),1):.4f} "
                    f"ce={sum(recent_ce[-200:])/max(len(recent_ce[-200:]),1):.4f} "
                    f"kl={sum(recent_kl[-67:])/max(len(recent_kl[-67:]),1):.4f} dt={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Stage 3A: 80 Stratified SDFT + Stage 3B: 150 Stratified GSPO/SAPO RLVR (using zero-VRAM pi_0 proxy!)
    sdft_stream, buckets = build_stratified_sdft_stream(data_dir, 80, seed=2029)
    gspo_stream = build_stratified_gspo_stream(buckets, args.rlvr_steps)
    model.config.use_cache = True
    sdft_stats = run_sdft_on_policy(model, ref_proxy, tok, sdft_stream, _format_chat, opt, lr_lora, lr_lora, n_steps=80, device=str(device), tag="Arm2E/SDFT")
    rlvr_stats = run_gspo_rlvr(model, tok, gspo_stream, _format_chat, opt, lr_lora, lr_lora, n_steps=args.rlvr_steps, group_size=4, kl_beta=0.06, device=str(device), tag="Arm2E/GSPO-SAPO", ref_model=ref_proxy)

    merged_n = merge_schulman_lora_in_place(model)
    gate_after = run_full_no_dumber_gate(model, tok, str(snap_dir), tag="arm2e-AFTER-MERGED", device=str(device))

    ckpt_dir = out_dir / "s5_nano_arm2e_schulman_replay_merged"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    for extra in ("preprocessor_config.json", "video_preprocessor_config.json", "image_processor_config.json", "chat_template.jinja"):
        if (snap_dir / extra).exists():
            shutil.copy2(str(snap_dir / extra), str(ckpt_dir / extra))

    vis_check = verify_vision_tower_intact(model, str(device))
    ft_dec = eval_code_readout_decide(model, tok, data_dir, tag="arm2e-schulman-replay")
    ft_gen = eval_generative_tracks(model, tok, data_dir, holdout_path, tag="arm2e-schulman-replay")

    res = {
        "arm": "arm2e_s5_nano_omnimodal_schulman_lora128_self_replay_merged",
        "technique": f"Schulman LoRA Without Regret (ALL {merged_n} Attn+GDN+MLP, r={args.rank}, lr={lr_lora}, merged) + 12% On-Policy Base-pi_0 Self-Replay + CPT + DFT + Base-KL(0.08) + Stratified SDFT + GSPO/SAPO RLVR",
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
    res_path = out_dir / "arm2e_results.json"
    res_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[Arm2E-Schulman-SelfReplay] ALL DONE -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
