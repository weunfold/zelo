# Zelo (`weunfold/zelo`)

**Zelo** is a **4.54B omni-modal** Portuguese (PT-BR) and English compliance, verbatim PII extraction, calibrated 7-question System-1 risk triage, and legal safe-rewrite model developed and released under **Apache 2.0** by **we unfold**.

- **Hugging Face Weights & Model Card:** [https://huggingface.co/weunfold/zelo](https://huggingface.co/weunfold/zelo)
- **Model Overview:** [https://weunfold.ai/models/zelo/](https://weunfold.ai/models/zelo/)
- **License & Notice:** [Apache-2.0 (`LICENSE`)](./LICENSE) · [Attribution (`NOTICE`)](./NOTICE)

---

## Highlights (Verified from `benchmarks/receipts/`)

- **General ability kept at base level**: Passes the `general_30` check with `90.00%` (`27/30`) (base: `26/30`; one item of difference, vs `3.33%` for Arm 2A Full-FT and `10.00%` for unmerged/raw Arm 2B; `prose_PPL = 6.647` vs `6.252` base) and `100.0%` (`10/10`) on the 10-image synthetic rendered-text check (`vision_10`: OCR, visual math, VQA, and zero-shot personal-data spotting across the preserved `333.5M` `Qwen3_5VisionModel` tower). Against the un-interpolated Arm 2B adapter, WISE-45 lowers `rewrite` body token F1 (`84.29%` -> `65.46%`), `test_anonymed_br` span F1 (`97.18%` -> `93.35%`), and `test_compliance_br` verdict accuracy (`92.24%` -> `89.66%`).
- **OOD span F1 generalization**: Achieves `83.49%` typed span F1 (`83.85%` untyped, `92.66%` verdict accuracy, `96.42%` verbatim grounding) on the quarantined OOD `holdout_br_agentic_pii` benchmark (`n=354` turns), beating Arm 2A Full-FT (`71.54%`) by `+11.95pp`, raw Arm 2B (`69.51%`) by `+13.98pp`, and `GLiNER2-PII` (`79.72%` fine-tuned, `80.85%` zero-shot) by `+2.64pp` to `+3.77pp` (`GLiNER2-PII` FT leads holdout verdict accuracy at `97.46%` vs `92.66%`). This set was scored at each of the four interpolation weights we tried (`0.45`, `0.55`, `0.70`, `1.00`), so treat the margin as optimistic.
- **Unified Multi-Track Guard in Stock BF16 (0% Serving Overhead)**:
  - **Track 1 (`decide`, 7Q System-1 calibrated readout, `n=628 × 7`)**: `97.11%` 7Q mean accuracy, `96.97%` verdict accuracy (`95.83%` macro-F1), `95.70%` coverage at validation-fitted 1%-error thresholds (realised test error `0.49%–3.03%`, `3.03%` on verdict; `258.85 ms` p50 per 7Q request on `1× NVIDIA RTX PRO 6000 Blackwell Max-Q 96GB` in `BF16`). Requires the readout code in `src/arm2_maritaca.py` (`eval_code_readout_decide`).
  - **Track 2 (`extract` + unified `decide`)**: `96.24%` verdict accuracy / `88.29%` typed span F1 on `test_pii_br_real` (`46.52 ms` p50 at bs=24, `241.90 ms` bs=1 on `1× NVIDIA RTX PRO 6000 Blackwell Max-Q 96GB` BF16), `100.00%` / `93.35%` on clinical `test_anonymed_br`, `99.19%` span F1 on `test_pii_br` (`n=3,000`), `98.00%` on `test_pii_br_hard` (`n=2,000`), `97.66%` on English `test_nemotron_en` (`n=1,000`), and `89.66%` verdict accuracy (`85.91%` macro-F1, `80.95%` `BLOCK` recall with 12/63 missed, `40.0%` span precision, `838.69 ms` bs=1 p50) on `test_compliance_br`. Released checkpoint measured `8.455 GiB` loaded / `8.549 GiB` peak (`transformers` bs=1), `8.62 GB` BF16 / `5.93 GB` FP8 model weights in SGLang (`14.31 GiB` bs=24 peak on the same 4.54B architecture).
  - **Track 3 (`write`/`rewrite`, `n=82`)**: `97.56%` action accuracy (`96.83%` macro-F1), `100.0%` exact 1-token `OK`, all 7 critical test cases (SAMU 192 urgency & LGPD opt-out) contain the required keywords (`99.97 ms` bs=16 / `808.89 ms` bs=1 p50).
- **Where Zelo is not the best**: the decide-only `d3.1-nano` classifier is more accurate on `decide` (`98.91%` vs `97.11%` 7Q) at about a third of the latency (`83.96 ms` vs `258.85 ms` per request, `4.16 GiB` VRAM). Fine-tuned `GLiNER2-PII` extracts better on `test_pii_br_real` (`92.39%` vs `88.29%` span F1) and `test_anonymed_br` (`96.31%` vs `93.35%`) at `11.5 ms` p50. Full fine-tuning scores higher in-domain on `test_compliance_br` (`93.97%` vs `89.66%`) and rewrite body token F1 (`96.26%` vs `65.46%`), at the cost of general ability and vision.

---

## Headline Comparison

**Legend:** **Arm 1** = `d3.1-nano` ([`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano), 2.21B classifier-readout baseline emitting 0 tokens); **Arm 2A / 2B / 2C** = our 4.54B omni-modal fine-tuning ablations (2A: Full-FT; 2B: rank-128 all-layer LoRA + WISE merge; 2C: pure on-policy SDFT + GSPO); **Arm 3** = `GLiNER2-PII` ([`fastino/gliner2-privacy-filter-PII-multi`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi), 307M total / 205M encoder PII-only span extractor); **Martelo-1** = [`fabriciocarraro/Martelo-1`](https://huggingface.co/fabriciocarraro/Martelo-1). See [Citations & Acknowledgments](#citations--acknowledgments) for upstream base-model lineage.

| Arm / Model | `general_30` | `vision_10` | `decide` 7Q Acc / Verdict Acc | `test_pii_br_real` Verdict / Span F1 | `test_compliance_br` Verdict Acc / Macro-F1 | OOD `holdout_br_agentic_pii` Span F1 | `rewrite` Action Acc / Safety |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`weunfold/zelo` (Arm 2B + WISE-45)** | 90.00% | 100.0% | 97.11% / 96.97% | 96.24% / 88.29% | 89.66% / 85.91% | 83.49% | 97.56% / 100.0% |
| Arm 2B Raw Merged (`r=128` LoRA) | 10.00% | 40.0% | 95.97% / 91.88% | 95.31% / 88.35% | 92.24% / 88.08% | 69.51% | 97.56% / 100.0% |
| Arm 2A Full-FT (`Muon+DFT+RLVR+WISE85`) | 3.33% | 0.0% | 98.54% / 95.70% | 94.37% / 85.85% | 93.97% / 89.61% | 71.54% | 98.78% / 100.0% |
| Arm 2C Pure On-Policy (`SDFT+GSPO`) | 90.00% | 100.0% | 81.85% / 86.31% | 69.01% / 68.79% | 52.59% / 54.65% | 77.14% | 70.73% / 85.71% |
| `Arm 3 GLiNER2-PII` (Full-FT, PII-only) | N/A | N/A | N/A | 94.84% / 92.39% | 23.28% / 20.16% | 79.72% | N/A |
| `Arm 1 d3.1-nano` (Full-FT, decide-only) | N/A | N/A | 98.91% / 97.77% | N/A | N/A | N/A | N/A |

Full per-question, per-split, calibration, and WISE-alpha sweep data are available in [`benchmarks/summary.json`](./benchmarks/summary.json) and [`benchmarks/receipts/`](./benchmarks/receipts). The evaluation data is not redistributed here; see [`HF_MODEL_CARD.md`](./HF_MODEL_CARD.md) for dataset sources and licences.

---

## Repository Layout

```text
.
├── LICENSE                          # Verbatim Apache License 2.0
├── NOTICE                           # Upstream copyright & modifications notice
├── HF_MODEL_CARD.md                 # Hugging Face model card for weunfold/zelo
├── README.md                        # This file
├── requirements.txt                 # Python dependencies (torch>=2.10, transformers>=5.19.0)
├── src/
│   ├── zelo_metrics.py              # Track 1/2/3 evaluator, temperature scaling & abstention
│   ├── decide_prompts.py            # Canonical 7-question PT-BR System-1 prompt renderer
│   ├── anti_forgetting_gate.py      # 30-item general text + prose PPL + 10-image synthetic vision gate
│   ├── modern_ft_2026.py            # Muon2D/HybridMuonAdamW, DFT (ICLR 2026), SDFT & GSPO/SAPO RLVR
│   ├── arm1_d3.py                   # Arm 1 baseline runner (vllm-sr/d3.1-nano & d3-mini)
│   ├── arm2_maritaca.py             # Omni-modal S5-nano loader, evaluation runners & Arm 2A Full-FT
│   ├── arm2bc_ablation_2026.py      # Arm 2B (All-Layer LoRA r=128) & Arm 2C (Pure On-Policy)
│   ├── arm2d_scaled_onpolicy_2026.py# Arm 2D scaled on-policy (negative ablation: 500 GSPO drifted extract grammar; not shipped)
│   ├── arm2e_schulman_lora_replay_2026.py # Arm 2E LoRA + replay (ablation in progress, no published results yet)
│   ├── arm3_gliner2.py              # Arm 3 baseline runner (fastino/gliner2-privacy-filter-PII-multi)
│   ├── wise_merge_and_eval.py       # Stage 4 WISE interpolation sweep & WISE-45 champion export
│   └── build_summary.py             # Deterministic summary.json generator from benchmarks/receipts/
├── scripts/
│   ├── serve_sglang.sh              # SGLang launcher (127.0.0.1, BF16 or QUANTIZATION=fp8)
│   └── serve_vllm.sh                # vLLM launcher (127.0.0.1, BF16 or QUANTIZATION=fp8)
└── benchmarks/
    ├── summary.json                 # Aggregated summary generated from all 6 receipts
    └── receipts/                    # Raw JSON receipts for Arms 1, 2A, 2B, 2C, WISE sweep & Arm 3
```

---

## Training Method Summary

1. **All-Layer LoRA (`r=128`, `alpha=256`, `lr=2e-4`, following Thinking Machines "LoRA Without Regret")**: Wraps all `200` Attention, Gated DeltaNet (`GDN`), and MLP linear modules in `language_model` (`243.8M` trainable params), keeping the `333.5M` vision tower frozen. Zeroing adapter scale provides exact frozen base policy $\pi_0$ logits at **zero extra VRAM**.
2. **Stage 1 — CPT**: 2 epochs on 14 official Brazilian regulatory & privacy texts.
3. **Stage 2 — DFT (Wu et al., ICLR 2026) + Zero-VRAM Base-KL Anchor**: Probability-weighted dynamic fine-tuning + forward $\mathrm{KL}(\pi_0 \,\|\, \pi_\theta)$ on prompt tokens.
4. **Stage 3 — SDFT (Shenfeld et al., 2026) + Qwen GSPO/SAPO RLVR**: 60 privileged on-policy self-distillation steps (`mean_rKL`: `0.2185 -> 0.1170`) followed by 100 scheduled group-sequence RLVR steps (11 applied, 89 skipped ties; $G=4$) against deterministic verbatim/safety oracles.
5. **Stage 4 — Merge + WISE-45**: In-place merge to stock BF16 (`0` serving overhead) followed by `0.45 * FT + 0.55 * Base pi_0` weight-space interpolation (`src/wise_merge_and_eval.py`).

---

## Serving & Quick Self-Checks

Requires `transformers >= 5.19.0`.

```bash
# Run deterministic metrics & optimizer/loss self-tests
PYTHONPATH=src python3 src/zelo_metrics.py
PYTHONPATH=src python3 src/modern_ft_2026.py

# Regenerate benchmarks/summary.json deterministically from benchmarks/receipts/
python3 src/build_summary.py

# Serve with vLLM (BF16 or FP8; defaults to HOST=127.0.0.1)
./scripts/serve_vllm.sh weunfold/zelo
QUANTIZATION=fp8 ./scripts/serve_vllm.sh weunfold/zelo

# Serve with SGLang (BF16: 8.62 GB weights, FP8: 5.93 GB weights; live smoke-tested, defaults to HOST=127.0.0.1 PORT=30000)
./scripts/serve_sglang.sh weunfold/zelo
QUANTIZATION=fp8 ./scripts/serve_sglang.sh weunfold/zelo
```

All published numbers use non-thinking mode and greedy decoding. Send both settings with every request (use port `8000` for vLLM or `30000` for SGLang):

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "weunfold/zelo",
  "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "system", "content": "<system prompt>"}, {"role": "user", "content": "<user prompt>"}]
}'
```

---

## Citations & Acknowledgments

- **Upstream Base Model & Lineage**: Initialized from [`maritaca-ai/S5-nano`](https://huggingface.co/maritaca-ai/S5-nano) (Apache-2.0, revision `fe3a3581`), developed by Maritaca AI on top of [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0, Copyright 2026 Alibaba Cloud). Full copyright and modification notices are preserved in [`NOTICE`](./NOTICE) and [`LICENSE`](./LICENSE).
- **Model Card & Usage**: See [`HF_MODEL_CARD.md`](./HF_MODEL_CARD.md) for full dataset provenance, Transformers text + multimodal usage examples, limitations, and responsible-use guidance.
