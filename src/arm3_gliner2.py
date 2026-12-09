#!/usr/bin/env python3
"""
Arm 3 — GLiNER2-PII (fastino/gliner2-privacy-filter-PII-multi, 205M encoder, Apache-2.0)
for the weunfold/zelo v3 4-Way Zero-LoRA System-1 Shootout!

Runs:
  1. Zero-shot eval across ALL 6 held-out test splits + quarantined `br-agentic-pii-bench`
     (with optimal mapping from Zelo's 14 GUARD types -> GLiNER2-PII's exact 42 trained labels
     and threshold tuned strictly on val.jsonl!).
  2. TRUE Zero-LoRA Full Fine-Tune (ALL 205M parameters trainable, ZERO LoRA!) of
     `fastino/gliner2-privacy-filter-PII-multi` on Zelo v3 `train.jsonl` using GLiNER2's
     native PyTorch loss/trainer -> evaluated across ALL 6 held-out test splits +
     quarantined `br-agentic-pii-bench` with real single-request latency & VRAM!
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch

from zelo_metrics import (
    TEST_SPLITS,
    compute_extract_metrics,
    extract_dados_block,
    load_br_agentic_holdout,
    parse_zelo_output,
)

# Faithful zero-shot mapping: each Zelo canonical GUARD type -> exact GLiNER2-PII trained labels.
ZELO_TO_GLINER2_ZS: Dict[str, List[str]] = {
    "person_name": ["person", "full_name"],
    "patient_name": ["person", "full_name"],
    "cpf": ["tax_id", "national_id_number"],
    "cnpj": ["tax_number"],
    "rg": ["government_id"],
    "phone": ["phone_number"],
    "email": ["email"],
    "address": ["street_address", "address"],
    "cep": ["postal_code"],
    "dob": ["date_of_birth"],
    "id_number": ["government_id", "license_number", "passport_number", "account_id", "drivers_license_number"],
    "credit_card": ["card_number", "payment_card"],
    "api_key": ["api_key", "access_token", "secret", "password"],
    "health_condition": ["health_condition"],
}


def build_zs_label_query(guard: List[str]) -> Tuple[List[str], Dict[str, str]]:
    """Return (gliner_labels_to_query, reverse_map gliner_label -> canonical zelo_type)."""
    q_labels: List[str] = []
    rev: Dict[str, str] = {}
    for g in guard:
        for gl in ZELO_TO_GLINER2_ZS.get(g, [g]):
            if gl not in rev:
                rev[gl] = g
                q_labels.append(gl)
    return q_labels, rev


def _extract_one(model, text: str, labels: List[str], rev_map: Dict[str, str], threshold: float) -> Tuple[str, float]:
    t0 = time.perf_counter()
    res = model.extract_entities(text, labels, threshold=threshold, include_confidence=False, include_spans=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    entities = res.get("entities", {}) if isinstance(res, dict) else {}
    found: List[Tuple[str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    for gl_lbl, vals in entities.items():
        z_lbl = rev_map.get(gl_lbl, gl_lbl)
        if not isinstance(vals, list):
            continue
        for item in vals:
            sp = item["text"] if isinstance(item, dict) else str(item)
            sp = sp.strip()
            if sp and sp in text and (z_lbl, sp) not in seen:
                seen.add((z_lbl, sp))
                found.append((z_lbl, sp))
    if not found:
        return "OK", dt_ms
    return "MASK\n" + "\n".join(f"{k}: {v}" for k, v in found), dt_ms


def eval_gliner2_model(
    model,
    data_dir: Path,
    holdout_path: Path,
    use_zs_mapping: bool,
    threshold: float,
    limit_per_split: int = 0,
) -> dict:
    model.eval()
    report: Dict[str, dict] = {}
    splits_data: List[Tuple[str, List[dict]]] = []
    for fn in TEST_SPLITS:
        p = data_dir / fn
        if p.exists():
            with open(p, encoding="utf-8") as f:
                rows = [json.loads(l) for l in f if l.strip()]
            if limit_per_split > 0:
                rows = rows[:limit_per_split]
            splits_data.append((fn, rows))
    if holdout_path.exists():
        hrows = load_br_agentic_holdout(holdout_path)
        if limit_per_split > 0:
            hrows = hrows[:limit_per_split]
        splits_data.append(("holdout_br_agentic_pii", hrows))

    for name, rows in splits_data:
        preds = []
        for r in rows:
            dados = extract_dados_block(r["messages"][-2]["content"])
            guard = r.get("guard", [])
            if use_zs_mapping:
                q_labels, rev = build_zs_label_query(guard)
            else:
                q_labels = list(guard)
                rev = {g: g for g in guard}
            if not q_labels or not dados.strip():
                pred_txt, dt_ms = "OK", 0.0
            else:
                pred_txt, dt_ms = _extract_one(model, dados, q_labels, rev, threshold)
            preds.append({
                "id": r.get("id"),
                "gold": r["messages"][-1]["content"],
                "pred": pred_txt,
                "dados": dados,
                "gen_tokens": 0,
                "lat_ms": dt_ms,
            })
        m = compute_extract_metrics(preds)
        report[name] = m
        print(
            f"[GLiNER2/{'ZS' if use_zs_mapping else 'FT'}/{name:24s}] "
            f"v_acc={m['verdict_acc_pct']:5.1f}% span_F1={m['span_f1_pct']:5.1f}% "
            f"(P={m['span_precision_pct']:5.1f} R={m['span_recall_pct']:5.1f}) "
            f"untyped_F1={m['untyped_span_f1_pct']:5.1f}% p50={m['p50_ms']:5.1f}ms p99={m['p99_ms']:5.1f}ms",
            flush=True,
        )
    return report


def tune_threshold_on_val(model, data_dir: Path, use_zs_mapping: bool, n_val: int = 500) -> Tuple[float, dict]:
    """Tune confidence threshold strictly on val.jsonl (PII rows only) — NEVER on test!"""
    with open(data_dir / "val.jsonl", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    pii_rows = [r for r in rows if r.get("verdict") in ("OK", "MASK")][:n_val]
    best_thr, best_f1 = 0.5, -1.0
    sweep = {}
    for thr in (0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85):
        preds = []
        for r in pii_rows:
            dados = extract_dados_block(r["messages"][-2]["content"])
            guard = r.get("guard", [])
            q_labels, rev = build_zs_label_query(guard) if use_zs_mapping else (list(guard), {g: g for g in guard})
            pred_txt, dt_ms = _extract_one(model, dados, q_labels, rev, thr) if q_labels and dados.strip() else ("OK", 0.0)
            preds.append({"gold": r["messages"][-1]["content"], "pred": pred_txt, "dados": dados, "gen_tokens": 0, "lat_ms": dt_ms})
        m = compute_extract_metrics(preds)
        sweep[str(thr)] = {"span_f1": m["span_f1_pct"], "p": m["span_precision_pct"], "r": m["span_recall_pct"], "v_acc": m["verdict_acc_pct"]}
        if m["span_f1_pct"] > best_f1:
            best_f1 = m["span_f1_pct"]
            best_thr = thr
    print(f"[GLiNER2] Val threshold tune ({'ZS' if use_zs_mapping else 'FT'}): best_thr={best_thr} (span_F1={best_f1:.2f}%) | sweep={sweep}", flush=True)
    return best_thr, sweep


def convert_zelo_to_gliner2_examples(jsonl_path: Path, max_rows: int = 0):
    """Convert Zelo train/val MASK+OK rows to GLiNER2 native InputExample format."""
    from gliner2.training.data import InputExample

    examples = []
    with open(jsonl_path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    random.Random(42).shuffle(rows)
    for r in rows:
        if r.get("verdict") not in ("OK", "MASK"):
            continue
        dados = extract_dados_block(r["messages"][-2]["content"])
        if not dados.strip():
            continue
        guard = r.get("guard", [])
        if not guard:
            continue
        verb, spans = parse_zelo_output(r["messages"][-1]["content"])
        ent_dict: Dict[str, List[str]] = {g: [] for g in guard}
        if verb == "MASK":
            for k, v in spans:
                if k in ent_dict and v in dados:
                    if v not in ent_dict[k]:
                        ent_dict[k].append(v)
        examples.append(InputExample(text=dados, entities=ent_dict))
        if max_rows > 0 and len(examples) >= max_rows:
            break
    return examples


def run_gliner2_full_ft(model_id: str, data_dir: Path, out_dir: Path, epochs: int, max_train_rows: int) -> Path:
    """TRUE Zero-LoRA Full Fine-Tune (ALL 205M params!) of GLiNER2-PII on Zelo v3."""
    from gliner2 import GLiNER2
    from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[GLiNER2/FullFT] Loading {model_id} for ZERO-LoRA full fine-tune...", flush=True)
    model = GLiNER2.from_pretrained(model_id)
    for p in model.parameters():
        p.requires_grad_(True)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[GLiNER2/FullFT] Trainable params: {n_train:,} / {n_params:,} (100% FULL-FT, ZERO LoRA!)", flush=True)

    train_ex = convert_zelo_to_gliner2_examples(data_dir / "train.jsonl", max_rows=max_train_rows)
    val_ex = convert_zelo_to_gliner2_examples(data_dir / "val.jsonl", max_rows=1500)
    print(f"[GLiNER2/FullFT] Prepared {len(train_ex):,} train + {len(val_ex):,} val InputExamples", flush=True)

    cfg = TrainingConfig(
        output_dir=str(out_dir),
        experiment_name="zelo_v3_gliner2_fullft",
        num_epochs=epochs,
        batch_size=16,
        eval_batch_size=32,
        gradient_accumulation_steps=2,
        encoder_lr=2e-5,
        task_lr=3e-4,
        weight_decay=0.01,
        warmup_ratio=0.1,
        scheduler_type="cosine",
        bf16=True,
        fp16=False,
        use_lora=False,  # STRICT OWNER GUARDRAIL: ZERO LoRA!
        eval_strategy="epoch",
        save_best=True,
        logging_steps=100,
        seed=42,
        num_workers=4,
    )
    trainer = GLiNER2Trainer(model, cfg)
    trainer.train(train_data=train_ex, eval_data=val_ex)

    final_dir = out_dir / "final"
    best_dir = out_dir / "best"
    if best_dir.exists():
        print(f"[GLiNER2/FullFT] Best checkpoint saved at {best_dir} in {time.time()-t0:.1f}s", flush=True)
        return best_dir
    model.save_pretrained(str(final_dir))
    print(f"[GLiNER2/FullFT] Final checkpoint saved at {final_dir} in {time.time()-t0:.1f}s", flush=True)
    return final_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="fastino/gliner2-privacy-filter-PII-multi")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--skip-zs", action="store_true")
    ap.add_argument("--skip-ft", action="store_true")
    args = ap.parse_args()

    from gliner2 import GLiNER2

    data_dir = Path(args.data_dir)
    holdout_path = Path(args.holdout)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    results = {"arm": "arm3_gliner2_pii", "base_model": args.model_id, "zero_lora": True}

    if not args.skip_zs:
        torch.cuda.reset_peak_memory_stats()
        m_zs = GLiNER2.from_pretrained(args.model_id).to(device)
        vram_zs = torch.cuda.memory_allocated() / (1024 ** 3)
        thr_zs, sweep_zs = tune_threshold_on_val(m_zs, data_dir, use_zs_mapping=True)
        splits_zs = eval_gliner2_model(m_zs, data_dir, holdout_path, use_zs_mapping=True, threshold=thr_zs)
        results["zero_shot"] = {
            "vram_gib": round(vram_zs, 3),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "val_tuned_threshold": thr_zs,
            "val_threshold_sweep": sweep_zs,
            "splits": splits_zs,
        }
        del m_zs
        gc.collect()
        torch.cuda.empty_cache()
        (out_dir / "arm3_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    if not args.skip_ft:
        ckpt_dir = run_gliner2_full_ft(args.model_id, data_dir, out_dir / "ft_ckpt", args.epochs, args.max_train_rows)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m_ft = GLiNER2.from_pretrained(str(ckpt_dir)).to(device)
        vram_ft = torch.cuda.memory_allocated() / (1024 ** 3)
        thr_ft, sweep_ft = tune_threshold_on_val(m_ft, data_dir, use_zs_mapping=False)
        splits_ft = eval_gliner2_model(m_ft, data_dir, holdout_path, use_zs_mapping=False, threshold=thr_ft)
        results["full_ft"] = {
            "checkpoint": str(ckpt_dir),
            "vram_gib": round(vram_ft, 3),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "val_tuned_threshold": thr_ft,
            "val_threshold_sweep": sweep_ft,
            "splits": splits_ft,
        }
        (out_dir / "arm3_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"[Arm3-GLiNER2] ALL DONE -> {out_dir / 'arm3_results.json'}", flush=True)


if __name__ == "__main__":
    main()
