#!/usr/bin/env python3
"""
Stage 4 — WISE Weight-Space Interpolation Sweep & Champion Export for weunfold/zelo v3.

Takes the merged Arm 2B checkpoint (`s5_nano_schulman_lora128_merged`) and sweeps
interpolation weights `alpha` against the frozen `maritaca-ai/S5-nano` base policy `pi_0`:
    W_merged(alpha) = alpha * W_ft + (1 - alpha) * W_base   (text language_model only; vision frozen)

Produces:
  - `arm2b_wise_sweep.json` across the evaluated `alphas` (0.70, 0.55, 0.45) on
    `general_30`, `vision_10`, `test_pii_br_real`, `test_compliance_br`,
    `holdout_br_agentic_pii`, and `system1_rewrite_test`.
  - Champion BF16 checkpoint at `champion_alpha=0.45` (`s5_nano_champion_wise45/`) with
    greedy `generation_config.json` (`do_sample=False`), reconciled `mtp_num_hidden_layers=0`,
    and full Track 1/2/3 + No-Dumber Gate receipt (`arm2b_wise45_full_results.json`).
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List

import torch

from anti_forgetting_gate import run_full_no_dumber_gate
from arm2_maritaca import (
    eval_code_readout_decide,
    eval_generative_tracks,
    load_s5_nano_omnimodal,
    verify_vision_tower_intact,
)


def interpolate_with_base(
    ft_state: Dict[str, torch.Tensor],
    base_model,
    alpha: float,
) -> Dict[str, torch.Tensor]:
    """Interpolate non-visual parameters in-place on a cloned state dict."""
    merged: Dict[str, torch.Tensor] = {}
    for name, base_param in base_model.named_parameters():
        if "visual" in name or name not in ft_state:
            merged[name] = base_param.detach().clone()
        else:
            ft_w = ft_state[name].to(device=base_param.device, dtype=torch.float32)
            b_w = base_param.detach().float()
            merged[name] = (alpha * ft_w + (1.0 - alpha) * b_w).to(dtype=base_param.dtype)
    return merged


def apply_state_to_model(model, state_dict: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in state_dict:
                param.data.copy_(state_dict[name].to(device=param.device, dtype=param.dtype))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft-ckpt", required=True, help="Path to merged Arm 2B checkpoint")
    ap.add_argument("--base-model", default="maritaca-ai/S5-nano", help="Base model HF ID or local path")
    ap.add_argument("--data-dir", required=True, help="Cleaned dataset directory")
    ap.add_argument("--holdout", required=True, help="Path to quarantined BR-Agentic-PII holdout JSONL")
    ap.add_argument("--out-dir", required=True, help="Output directory for sweep receipts & champion")
    ap.add_argument("--alphas", default="0.70,0.55,0.45", help="Comma-separated WISE alpha values")
    ap.add_argument("--champion-alpha", type=float, default=0.45, help="Alpha to export as final champion")
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    holdout_path = Path(args.holdout)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    alphas: List[float] = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]

    # Load fine-tuned state dict onto CPU and load base model as working template
    ft_model, _, _ = load_s5_nano_omnimodal(args.ft_ckpt, device="cpu")
    ft_state = {n: p.detach().cpu().clone() for n, p in ft_model.named_parameters() if "visual" not in n}
    del ft_model
    gc.collect()

    work_model, tok, snap_dir = load_s5_nano_omnimodal(args.base_model, device=device)
    base_state = {n: p.detach().cpu().clone() for n, p in work_model.named_parameters()}

    sweep_results: Dict[str, dict] = {}
    sweep_splits = ["test_pii_br_real.jsonl", "test_compliance_br.jsonl"]

    for alpha in alphas:
        alpha_key = f"alpha_{alpha:g}"
        tag = f"arm2b-WISE-{int(round(alpha * 100))}"
        with torch.no_grad():
            for name, param in work_model.named_parameters():
                if "visual" in name or name not in ft_state:
                    param.data.copy_(base_state[name].to(device=param.device, dtype=param.dtype))
                else:
                    blended = alpha * ft_state[name].float() + (1.0 - alpha) * base_state[name].float()
                    param.data.copy_(blended.to(device=param.device, dtype=param.dtype))

        gate = run_full_no_dumber_gate(work_model, tok, str(snap_dir), tag=tag, device=device)
        gen = eval_generative_tracks(
            work_model,
            tok,
            data_dir,
            holdout_path,
            tag=tag,
            splits=sweep_splits,
            include_holdout=True,
            include_rewrite=True,
            device=device,
        )
        sweep_results[alpha_key] = {
            "gate": gate,
            "extract_splits": gen["extract_splits"],
            "rewrite": gen["rewrite"],
        }
        (out_dir / "arm2b_wise_sweep.json").write_text(
            json.dumps(sweep_results, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Export champion checkpoint at `args.champion_alpha`
    champ_alpha = float(args.champion_alpha)
    with torch.no_grad():
        for name, param in work_model.named_parameters():
            if "visual" in name or name not in ft_state:
                param.data.copy_(base_state[name].to(device=param.device, dtype=param.dtype))
            else:
                blended = champ_alpha * ft_state[name].float() + (1.0 - champ_alpha) * base_state[name].float()
                param.data.copy_(blended.to(device=param.device, dtype=param.dtype))

    ckpt_dir = out_dir / f"s5_nano_champion_wise{int(round(champ_alpha * 100))}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(work_model.config, "text_config") and hasattr(work_model.config.text_config, "mtp_num_hidden_layers"):
        work_model.config.text_config.mtp_num_hidden_layers = 0
    work_model.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    for extra in ("preprocessor_config.json", "video_preprocessor_config.json", "image_processor_config.json", "chat_template.jinja"):
        src = snap_dir / extra
        if src.exists():
            shutil.copy2(str(src), str(ckpt_dir / extra))

    # Enforce greedy decoding defaults matching benchmark evaluation
    gen_cfg_path = ckpt_dir / "generation_config.json"
    if gen_cfg_path.exists():
        gcfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
        for k in ("temperature", "top_k", "top_p", "min_p"):
            gcfg.pop(k, None)
        gcfg["do_sample"] = False
        gen_cfg_path.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")

    # Full Track 1 / Track 2 (all 7 splits) / Track 3 / No-Dumber Gate evaluation
    vis_check = verify_vision_tower_intact(work_model, device=device)
    gate_after = run_full_no_dumber_gate(
        work_model, tok, str(snap_dir), tag=f"champion-WISE-{int(round(champ_alpha * 100))}", device=device
    )
    decide_m = eval_code_readout_decide(work_model, tok, data_dir, tag="champion-wise45", device=device)
    gen_full = eval_generative_tracks(
        work_model, tok, data_dir, holdout_path, tag="champion-wise45", device=device
    )

    full_res = {
        "arm": "arm2b_wise45_schulman_all_layer_lora128_wise45_merged",
        "technique": (
            f"Schulman All-Layer LoRA r=128 (200 Attn+GDN+MLP) + CPT + DFT + Zero-VRAM Base-KL + "
            f"SDFT + GSPO/SAPO + WISE-{int(round(champ_alpha * 100))} "
            f"({champ_alpha:.2f}*FT + {1.0 - champ_alpha:.2f}*Base pi_0) -> 0 serving overhead, 100% Omni-Modal!"
        ),
        "checkpoint": str(ckpt_dir),
        "vision_preservation": vis_check,
        "no_dumber_gate_after": gate_after,
        "decide": decide_m,
        "extract_splits": gen_full["extract_splits"],
        "rewrite": gen_full["rewrite"],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "arm2b_wise45_full_results.json").write_text(
        json.dumps(full_res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[WISE-Merge] DONE -> {ckpt_dir} & {out_dir / 'arm2b_wise45_full_results.json'}", flush=True)


if __name__ == "__main__":
    main()
