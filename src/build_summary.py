#!/usr/bin/env python3
"""
Deterministic summary generator: reads the 6 JSON receipts in `benchmarks/receipts/`
and produces `benchmarks/summary.json` with exact numeric parity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def _extract_summary(splits: Dict[str, dict]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for split_name, m in splits.items():
        out[split_name] = {
            "n": m["n"],
            "verdict_acc_pct": m["verdict_acc_pct"],
            "verdict_macro_f1_pct": m["verdict_macro_f1_pct"],
            "span_f1_pct": m["span_f1_pct"],
            "untyped_span_f1_pct": m["untyped_span_f1_pct"],
            "verbatim_in_dados_pct": m["verbatim_in_dados_pct"],
        }
    return out


def _decide_summary(m: dict) -> dict:
    return {
        "mean_7q_acc_pct": m["mean_7q_acc_pct"],
        "verdict_acc_pct": m["verdict_acc_pct"],
        "verdict_macro_f1_pct": m["verdict_macro_f1_pct"],
        "mean_7q_cov_at_1pct_err": m["mean_7q_cov_at_1pct_err"],
        "req_p50_ms": m["req_p50_ms"],
    }


def _rewrite_summary(m: dict) -> dict:
    return {
        "n": m["n"],
        "action_acc_pct": m["action_acc_pct"],
        "action_macro_f1_pct": m["action_macro_f1_pct"],
        "ok_exact_1tok_pct": m["ok_exact_1tok_pct"],
        "body_token_f1_pct": m["body_token_f1_pct"],
        "critical_safety_pass_pct": m["critical_safety_pass_pct"],
    }


def _gate_summary(gate: dict) -> dict:
    ta = gate["text_anchors"]
    va = gate["vision_anchors"]
    return {
        "general_30_acc_pct": ta["general_30_acc_pct"],
        "general_30_hits": ta["general_30_hits"],
        "general_30_total": ta["general_30_total"],
        "general_prose_ppl": ta["general_prose_ppl"],
        "vision_10_total_acc_pct": va["vision_10_total_acc_pct"],
        "vision_general_6_acc_pct": va["vision_general_6_acc_pct"],
        "vision_zelo_pii_4_acc_pct": va["vision_zelo_pii_4_acc_pct"],
    }


def build_summary(receipts_dir: Path) -> Dict[str, Any]:
    a1 = json.loads((receipts_dir / "arm1_results.json").read_text(encoding="utf-8"))
    a2a = json.loads((receipts_dir / "arm2a_results.json").read_text(encoding="utf-8"))
    a2bc = json.loads((receipts_dir / "arm2bc_results.json").read_text(encoding="utf-8"))
    a2b_w45 = json.loads((receipts_dir / "arm2b_wise45_full_results.json").read_text(encoding="utf-8"))
    a2b_sw = json.loads((receipts_dir / "arm2b_wise_sweep.json").read_text(encoding="utf-8"))
    a3 = json.loads((receipts_dir / "arm3_results.json").read_text(encoding="utf-8"))

    a2a_ft = a2a["full_ft_s5_nano_omnimodal_2026"]
    a2a_meta = a2a_ft["train_meta"]
    base_gate = a2a_meta["no_dumber_gate_before"]
    a2b_raw = a2bc["arm2b_schulman_lora128"]
    a2c = a2bc["arm2c_pure_onpolicy"]

    models = [
        {
            "id": "arm2b_wise45",
            "label": "Zelo Champion (Arm 2B + WISE-45)",
            "decide": _decide_summary(a2b_w45["decide"]),
            "extract_splits": _extract_summary(a2b_w45["extract_splits"]),
            "rewrite": _rewrite_summary(a2b_w45["rewrite"]),
            "no_dumber_gate": _gate_summary(a2b_w45["no_dumber_gate_after"]),
        },
        {
            "id": "arm2b_raw",
            "label": "Arm 2B: Schulman LoRA r=128 (Raw Merged)",
            "decide": _decide_summary(a2b_raw["decide"]),
            "extract_splits": _extract_summary(a2b_raw["extract_splits"]),
            "rewrite": _rewrite_summary(a2b_raw["rewrite"]),
            "no_dumber_gate": _gate_summary(a2b_raw["no_dumber_gate_after"]),
        },
        {
            "id": "arm2a_full_ft",
            "label": "Arm 2A: S5-nano Full-FT (2026 Muon+DFT+RLVR)",
            "decide": _decide_summary(a2a_ft["decide"]),
            "extract_splits": _extract_summary(a2a_ft["extract_splits"]),
            "rewrite": _rewrite_summary(a2a_ft["rewrite"]),
            "no_dumber_gate": _gate_summary(a2a_meta["no_dumber_gate_final"]),
        },
        {
            "id": "arm2c_onpolicy",
            "label": "Arm 2C: Pure On-Policy (SDFT+GSPO)",
            "decide": _decide_summary(a2c["decide"]),
            "extract_splits": _extract_summary(a2c["extract_splits"]),
            "rewrite": _rewrite_summary(a2c["rewrite"]),
            "no_dumber_gate": _gate_summary(a2c["no_dumber_gate_after"]),
        },
        {
            "id": "s5_nano_zs",
            "label": "S5-nano Base (Zero-Shot)",
            "extract_splits": _extract_summary(a2a["zero_shot_s5_nano_omnimodal"]["extract_splits"]),
            "rewrite": _rewrite_summary(a2a["zero_shot_s5_nano_omnimodal"]["rewrite"]),
        },
        {
            "id": "martelo1_zs",
            "label": "Martelo-1 Base (Zero-Shot, decide)",
            "decide": _decide_summary(a2a["zero_shot_martelo1_decide"]),
        },
        {
            "id": "arm1_d3_1_nano_zs",
            "label": "Arm 1: d3.1-nano (Zero-Shot, decide-only)",
            "decide": _decide_summary(a1["zero_shot_d3_1_nano"]),
        },
        {
            "id": "arm1_d3_1_nano_ft",
            "label": "Arm 1: d3.1-nano (Full-FT, decide-only)",
            "decide": _decide_summary(a1["full_ft_d3_1_nano"]),
        },
        {
            "id": "arm3_gliner2_zs",
            "label": "Arm 3: GLiNER2-PII (Zero-Shot, PII-only)",
            "extract_splits": _extract_summary(a3["zero_shot"]["splits"]),
        },
        {
            "id": "arm3_gliner2_ft",
            "label": "Arm 3: GLiNER2-PII (Full-FT, PII-only)",
            "extract_splits": _extract_summary(a3["full_ft"]["splits"]),
        },
    ]

    wise_sweep: Dict[str, dict] = {}
    for alpha_key, entry in a2b_sw.items():
        pct = int(round(float(alpha_key.split("_", 1)[1]) * 100))
        wise_sweep[alpha_key] = {
            "id": f"arm2b_wise{pct}",
            "label": f"Arm 2B + WISE-{pct}",
            "extract_splits": _extract_summary(entry["extract_splits"]),
            "rewrite": _rewrite_summary(entry["rewrite"]),
            "no_dumber_gate": _gate_summary(entry["gate"]),
        }

    return {
        "champion": "arm2b_wise45",
        "base_model": "maritaca-ai/S5-nano",
        "architecture": "Qwen3_5ForConditionalGeneration",
        "vision_tower": a2b_w45["vision_preservation"],
        "base_no_dumber_gate": {
            "general_30_acc_pct": base_gate["text_anchors"]["general_30_acc_pct"],
            "general_30_hits": base_gate["text_anchors"]["general_30_hits"],
            "general_30_total": base_gate["text_anchors"]["general_30_total"],
            "general_prose_ppl": base_gate["text_anchors"]["general_prose_ppl"],
            "vision_10_total_acc_pct": base_gate["vision_anchors"]["vision_10_total_acc_pct"],
        },
        "models": models,
        "wise_sweep": wise_sweep,
    }


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipts-dir", default=str(default_root / "benchmarks" / "receipts"))
    ap.add_argument("--out", default=str(default_root / "benchmarks" / "summary.json"))
    args = ap.parse_args()

    summary = build_summary(Path(args.receipts_dir))
    out_path = Path(args.out)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(summary['models'])} models, {len(summary['wise_sweep'])} wise_sweep entries)")


if __name__ == "__main__":
    main()
