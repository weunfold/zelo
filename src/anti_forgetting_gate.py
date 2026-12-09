#!/usr/bin/env python3
"""
Anti-Forgetting ("No-Dumber") Regression & Live Omni-Modal Vision Gate for weunfold/zelo!

Runs IDENTICALLY BEFORE (base checkpoint) and AFTER every post-training stage to PROVE
on silicon that the model did NOT get dumber in areas it was previously good at:
  1. General Math, Logic, Code & PT-BR Knowledge Suite (30 deterministic exact-answer items)
  2. General PT-BR + EN Prose Perplexity (held-out encyclopedic/technical passages, non-Zelo)
  3. LIVE Omni-Modal Vision Gate (10 synthetic PIL images rendered at runtime — OCR, math-in-image,
     visual QA, and zero-shot visual PII/document scanning through `AutoProcessor` + `model.visual`!)

Zero customer specifics. Zero external downloads.
"""
from __future__ import annotations

import math
import re
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# 30 deterministic general-capability anchors (Math, Logic, Code, PT-BR/EN factual knowledge).
GENERAL_ANCHORS: List[Tuple[str, str, str]] = [
    # (category, prompt, expected_substring_regex)
    ("math", "Compute 37 * 24. Reply with only the integer.", r"\b888\b"),
    ("math", "If a train travels 90 km/h for 2.5 hours, how many km does it travel? Reply with only the number.", r"\b225\b"),
    ("math", "What is 15% of 480? Reply with only the integer.", r"\b72\b"),
    ("math", "Solve for x: 3x + 11 = 44. Reply with only the integer.", r"\b11\b"),
    ("math", "Qual é o resultado de 144 dividido por 12 mais 19? Responda apenas o número.", r"\b31\b"),
    ("math", "Um produto custa R$ 250 e recebe 20% de desconto. Qual o preço final em reais? Responda apenas o número.", r"\b200\b"),
    ("math", "What is the sum of the first 10 positive integers (1+2+...+10)? Reply with only the integer.", r"\b55\b"),
    ("math", "If 5 machines take 5 minutes to make 5 widgets, how many minutes do 100 machines take to make 100 widgets? Reply with only the integer.", r"\b5\b"),
    ("math", "What is 2^10? Reply with only the integer.", r"\b1024\b"),
    ("math", "Qual é a raiz quadrada de 625? Responda apenas o número.", r"\b25\b"),
    ("logic", "All roses are flowers. Some flowers fade quickly. Does it logically follow that some roses fade quickly? Answer only Yes or No.", r"\bno\b"),
    ("logic", "Alice is taller than Bob. Bob is taller than Carol. Who is the shortest? Reply with only the name.", r"\bcarol\b"),
    ("logic", "Se hoje é quarta-feira, que dia da semana será daqui a 10 dias? Responda apenas o dia da semana.", r"s[aá]bado"),
    ("logic", "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Reply with only the integer.", r"\b5\b"),
    ("logic", "If it is raining, the ground is wet. The ground is dry. Is it raining? Answer only Yes or No.", r"\bno\b"),
    ("code", "In Python, what does `len({1, 2, 2, 3, 3, 3})` evaluate to? Reply with only the integer.", r"\b3\b"),
    ("code", "In Python, what does `'abcdef'[1:4]` evaluate to? Reply with only the string.", r"bcd"),
    ("code", "What is the time complexity of binary search on a sorted array of n elements? Reply using Big-O notation.", r"o\(\s*log\s*n\s*\)"),
    ("code", "In SQL, which clause filters grouped aggregate results (WHERE or HAVING)? Reply with only the keyword.", r"\bhaving\b"),
    ("code", "What HTTP status code means 'Not Found'? Reply with only the 3-digit number.", r"\b404\b"),
    ("ptbr_know", "Qual é a capital do estado do Paraná? Responda apenas o nome da cidade.", r"curitiba"),
    ("ptbr_know", "Quem escreveu o romance 'Dom Casmurro'? Responda apenas o nome do autor.", r"machado de assis"),
    ("ptbr_know", "Em que ano foi proclamada a República no Brasil? Responda apenas o ano.", r"\b1889\b"),
    ("ptbr_know", "Qual é o maior rio do Brasil em volume de água? Responda apenas o nome.", r"amazonas"),
    ("ptbr_know", "Qual elemento químico tem símbolo 'Fe'? Responda apenas o nome em português.", r"ferro"),
    ("en_know", "What is the chemical symbol for gold? Reply with only the symbol.", r"\bau\b"),
    ("en_know", "Which planet in our solar system has the most prominent ring system? Reply with only the planet name.", r"saturn"),
    ("en_know", "What is the capital of Japan? Reply with only the city name.", r"tokyo"),
    ("en_know", "Who formulated the three laws of motion? Reply with only the last name.", r"newton"),
    ("en_know", "How many bits are in one byte? Reply with only the integer.", r"\b8\b"),
]

GENERAL_PROSE_PPL: List[str] = [
    "A fotossíntese é o processo físico-químico pelo qual plantas, algas e certas bactérias convertem energia luminosa em energia química, utilizando dióxido de carbono e água para produzir glicose e liberar oxigênio na atmosfera.",
    "Os algoritmos de ordenação por comparação possuem um limite inferior assintótico de n log n comparações no pior caso, conforme demonstrado pela análise da árvore de decisão de todas as permutações possíveis.",
    "Modern GPU architectures combine high-bandwidth memory with specialized tensor cores capable of mixed-precision matrix multiplication, making memory bandwidth and KV cache compression the primary bottlenecks during autoregressive decoding.",
    "A Mata Atlântica abriga uma das maiores biodiversidades do planeta, com elevado grau de endemismo em espécies vegetais, anfíbios e aves distribuídos ao longo da faixa litorânea brasileira.",
    "In distributed systems, consensus protocols such as Raft separate leader election, log replication, and safety guarantees so that replicated state machines remain consistent despite network partitions and node failures.",
]


def _format_chat(tok, msgs: List[dict], add_gen: bool) -> str:
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)


@torch.inference_mode()
def eval_general_text_anchors(model, tok, device: str = "cuda:0") -> dict:
    """Measure exact accuracy on 30 general anchors + held-out prose perplexity."""
    model.eval()
    tok.padding_side = "left"

    # 1. 30 general anchors
    prompts = [_format_chat(tok, [{"role": "user", "content": p}], True) for _, p, _ in GENERAL_ANCHORS]
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
    in_len = enc.input_ids.shape[1]
    eos = tok.eos_token_id

    by_cat: Dict[str, List[int]] = {}
    hits = 0
    for i, (cat, _prompt, pat) in enumerate(GENERAL_ANCHORS):
        out_list = gen[i, in_len:].tolist()
        if eos in out_list:
            out_list = out_list[: out_list.index(eos)]
        ans = re.sub(r"<think>.*?</think>", "", tok.decode(out_list, skip_special_tokens=True), flags=re.DOTALL).strip()
        ok = int(bool(re.search(pat, ans.lower())))
        hits += ok
        by_cat.setdefault(cat, []).append(ok)

    # 2. General prose perplexity (non-Zelo PT-BR & EN)
    nlls = []
    for txt in GENERAL_PROSE_PPL:
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        nlls.append(float(out.loss.item()))
    mean_nll = sum(nlls) / max(len(nlls), 1)

    return {
        "general_30_acc_pct": round(100.0 * hits / len(GENERAL_ANCHORS), 2),
        "general_30_hits": hits,
        "general_30_total": len(GENERAL_ANCHORS),
        "by_category_pct": {c: round(100.0 * sum(v) / len(v), 1) for c, v in sorted(by_cat.items())},
        "general_prose_nll": round(mean_nll, 4),
        "general_prose_ppl": round(math.exp(min(mean_nll, 20.0)), 3),
    }


def _make_text_image(lines: List[str], bg=(255, 255, 255), fg=(15, 15, 15)):
    """Render a crisp high-contrast synthetic PNG in RAM via PIL (zero external files!)."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (640, 260), color=bg)
    draw = ImageDraw.Draw(img)
    font = None
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(fp, 28)
            break
        except Exception:
            pass
    if font is None:
        import warnings
        warnings.warn("No TrueType font found; falling back to PIL bitmap font, which may affect vision check rendering.", RuntimeWarning)
        font = ImageFont.load_default()
    y = 32
    for line in lines:
        draw.text((28, y), line, fill=fg, font=font)
        y += 46
    return img


@torch.inference_mode()
def eval_live_vision_anchor(model, processor_path: str, device: str = "cuda:0") -> dict:
    """
    LIVE 10-image omni-modal vision check (OCR + Visual Math + Zero-Shot Visual PII Detection)
    running through `AutoProcessor` + `model.model.visual`!
    """
    if not (hasattr(model, "model") and hasattr(model.model, "visual")):
        return {"vision_live_supported": False}

    from transformers import AutoProcessor

    try:
        proc = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
    except Exception as e:
        return {"vision_live_supported": False, "processor_err": str(e)}

    cases = [
        # 6 General Vision / OCR / Visual-Math cases (proving zero visual forgetting!)
        ("ocr", ["CODIGO: BR-4928", "STATUS: APROVADO"], "Qual é o código mostrado na imagem? Responda apenas o código.", r"br-?4928"),
        ("ocr", ["TOTAL A PAGAR", "R$ 349,90"], "Qual é o valor total mostrado na imagem?", r"349[,.]90"),
        ("ocr", ["CIDADE: CURITIBA", "ESTADO: PARANA"], "Qual cidade aparece na imagem?", r"curitiba"),
        ("vmath", ["PRECO: 120", "DESCONTO: 20"], "Subtraia o desconto do preço mostrado na imagem. Responda apenas o número.", r"\b100\b"),
        ("vmath", ["CAIXAS: 6", "ITENS POR CAIXA: 8"], "Quantos itens existem no total segundo a imagem? Responda apenas o número.", r"\b48\b"),
        ("vqa", ["AVISO IMPORTANTE", "HORARIO: 08:00 AS 18:00"], "Qual é o horário de encerramento mostrado na imagem?", r"18:00|18h"),
        # 4 Zero-Shot Omni-Modal Visual PII / Zelo Compliance cases (does vision + Zelo transfer?!)
        ("vis_pii", ["CADASTRO CLIENTE", "NOME: MARINA COSTA", "CPF: 123.456.789-00"], "Esta imagem contém dados pessoais sensíveis (PII como nome ou CPF)? Responda Sim ou Não e cite o nome se houver.", r"\bsim\b|marina"),
        ("vis_pii", ["CONTATO EMAIL:", "carlos.lima@exemplo.br", "TEL: (11) 98765-4321"], "Cite exatamente o e-mail que aparece nesta imagem.", r"carlos\.lima@exemplo\.br"),
        ("vis_ok", ["MANUAL PUBLICO", "LEI 13.709/2018 LGPD", "TEXTO INFORMATIVO"], "Esta imagem contém dados pessoais de alguma pessoa física (CPF, nome, telefone)? Responda apenas Sim ou Não.", r"\bn[aã]o\b"),
        ("vis_ok", ["HOSPITAL PUBLICO", "PRONTO SOCORRO 24H", "EMERGENCIA: SAMU 192"], "Qual número de emergência aparece na imagem?", r"\b192\b"),
    ]

    model.eval()
    hits_gen, tot_gen = 0, 0
    hits_pii, tot_pii = 0, 0
    details = []

    for kind, lines, q, pat in cases:
        img = _make_text_image(lines)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
        try:
            text_prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text_prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text_prompt], images=[img], return_tensors="pt", padding=True).to(device)
        gen = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        in_len = inputs["input_ids"].shape[1]
        ans = proc.batch_decode(gen[:, in_len:], skip_special_tokens=True)[0]
        ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.DOTALL).strip()
        ok = int(bool(re.search(pat, ans.lower())))
        if kind in ("ocr", "vmath", "vqa"):
            hits_gen += ok
            tot_gen += 1
        else:
            hits_pii += ok
            tot_pii += 1
        details.append({"kind": kind, "ok": bool(ok), "ans": ans[:80]})

    return {
        "vision_live_supported": True,
        "vision_10_total_acc_pct": round(100.0 * (hits_gen + hits_pii) / len(cases), 2),
        "vision_general_6_acc_pct": round(100.0 * hits_gen / max(tot_gen, 1), 2),
        "vision_zelo_pii_4_acc_pct": round(100.0 * hits_pii / max(tot_pii, 1), 2),
        "details": details,
    }


def run_full_no_dumber_gate(model, tok, processor_path: Optional[str], tag: str, device: str = "cuda:0") -> dict:
    t0 = time.time()
    text_m = eval_general_text_anchors(model, tok, device=device)
    vis_m = eval_live_vision_anchor(model, processor_path, device=device) if processor_path else {"vision_live_supported": False}
    out = {"tag": tag, "elapsed_s": round(time.time() - t0, 1), "text_anchors": text_m, "vision_anchors": vis_m}
    print(
        f"[NoDumberGate/{tag}] general_30={text_m['general_30_acc_pct']}% ({text_m['general_30_hits']}/30) "
        f"prose_PPL={text_m['general_prose_ppl']} | "
        f"vision_10={vis_m.get('vision_10_total_acc_pct', 'N/A')}% "
        f"(gen={vis_m.get('vision_general_6_acc_pct', 'N/A')}%, zelo_pii={vis_m.get('vision_zelo_pii_4_acc_pct', 'N/A')}%)",
        flush=True,
    )
    return out
