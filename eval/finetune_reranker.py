"""Phase 11: LoRA fine-tune of BAAI/bge-reranker-v2-m3 on the Phase 9/10 training pairs.

    python -m eval.finetune_reranker [--epochs 6] [--lr 1e-4] [--rank 16]

Only eval/trainset/train.jsonl is trained on and only eval/trainset/val.jsonl is used for model selection (early stopping on
validation AUC). The held-out test and the real test are NOT read here.

Why LoRA: the reranker has 568M parameters. A full fine-tune needs the weights, their gradients and two Adam moments (roughly
9 GB in fp32); the RTX 3050 has 4 GB. With the base frozen in bf16 (1.1 GB), low-rank adapters on the attention projections
(query/key/value) plus a fully trainable classification head, and gradient checkpointing, it fits.

Inputs are exactly what the reranker sees at inference: the NORMALISED query (Hinglish transliterated, as retrieve.prepare_query
produces it) paired with the chunk text. Loss: binary cross-entropy on the raw logit, so the output stays a logit and the same
refusal machinery applies (the threshold must be re-calibrated for the new model; see eval/compare_rerankers.py).

Outputs: the merged model (fp16) in backend/data/models/<name>/ (not committed: 1.1 GB) and the training log in
eval/results/phase11_finetune.json (curves, chosen step, GPU memory, wall time).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SET = ROOT / "eval" / "trainset"
BASE = "BAAI/bge-reranker-v2-m3"


def load(name):
    return [json.loads(l) for l in (SET / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def auc(scores, labels):
    pos = sorted(s for s, y in zip(scores, labels) if y == 1)
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    import bisect
    # for each negative: positives scoring above it, plus half of the ties
    wins = sum((len(pos) - bisect.bisect_right(pos, n)) + 0.5 * (bisect.bisect_right(pos, n) - bisect.bisect_left(pos, n)) for n in neg)
    return wins / (len(pos) * len(neg))


def top1_accuracy(rows, scores):
    """Answerable queries whose positive outscores every negative of the same query."""
    by_q = {}
    for r, s in zip(rows, scores):
        by_q.setdefault(r["qid"], []).append((r["label"], s))
    ok = n = 0
    for items in by_q.values():
        pos = [s for y, s in items if y == 1]
        neg = [s for y, s in items if y == 0]
        if pos and neg:
            n += 1
            ok += max(pos) > max(neg)
    return ok / n if n else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--name", default="bge-reranker-v2-m3-drishti")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda"
    train, val = load("train"), load("val")
    probe = random.Random(a.seed).sample(train, min(len(val), len(train)))       # a fixed train sample, to watch the train/val gap

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.1, target_modules=["query", "key", "value"],
                     modules_to_save=["classifier"], task_type="SEQ_CLS")
    model = get_peft_model(model, cfg).to(dev)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    for p in model.parameters():                     # adapters and head train in fp32; the frozen base stays bf16
        if p.requires_grad:
            p.data = p.data.float()

    def batches(rows, size, shuffle):
        idx = list(range(len(rows)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), size):
            chunk = [rows[j] for j in idx[i:i + size]]
            enc = tok([r["query_norm"] for r in chunk], [r["passage"] for r in chunk], truncation=True, max_length=a.max_len,
                      padding=True, return_tensors="pt").to(dev)
            yield enc, torch.tensor([float(r["label"]) for r in chunk], device=dev)

    @torch.no_grad()
    def score(rows):
        model.eval()
        out, loss_sum = [], 0.0
        for enc, y in batches(rows, 16, False):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.float().squeeze(-1)
            loss_sum += torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="sum").item()
            out += logits.tolist()
        model.train()
        return out, loss_sum / len(rows)

    def evaluate(step, epoch):
        vs, vl = score(val)
        ps, pl = score(probe)
        rec = {"step": step, "epoch": round(epoch, 2), "val_loss": round(vl, 4), "val_auc": round(auc(vs, [r["label"] for r in val]), 4),
               "val_top1": round(top1_accuracy(val, vs), 4), "train_probe_loss": round(pl, 4), "train_probe_auc": round(auc(ps, [r["label"] for r in probe]), 4),
               "val_pos_below_-3.5": sum(s < -3.5 for s, r in zip(vs, val) if r["label"] == 1),
               "val_neg_above_-3.5": sum(s >= -3.5 for s, r in zip(vs, val) if r["label"] == 0)}
        print(json.dumps(rec), flush=True)
        return rec

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / (a.batch * a.accum))
    total_steps = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * total_steps))) * max(0.0, 1 - s / total_steps))
    eval_every = max(1, steps_per_epoch // a.evals_per_epoch)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    log = [evaluate(0, 0.0)]                          # the pretrained model, before any update
    best = dict(log[0])
    best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items() if "lora_" in k or "modules_to_save" in k}
    bad_evals, step, stop = 0, 0, False
    model.train()
    for epoch in range(a.epochs):
        micro = 0
        for enc, y in batches(train, a.batch, True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.float().squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y) / a.accum
            loss.backward()
            micro += 1
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % eval_every == 0:
                rec = evaluate(step, step / steps_per_epoch)
                log.append(rec)
                if rec["val_auc"] > best["val_auc"] + 0.002:
                    best, bad_evals = dict(rec), 0
                    best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items() if "lora_" in k or "modules_to_save" in k}
                else:
                    bad_evals += 1
                    if bad_evals >= a.patience:
                        stop = True
                        break
        if stop:
            break
    train_seconds = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30

    result = {"base_model": BASE, "hyperparameters": vars(a), "trainable_params": trainable, "total_params": total,
              "train_pairs": len(train), "val_pairs": len(val), "steps_per_epoch": steps_per_epoch, "curve": log, "best": best,
              "stopped_early": stop, "train_seconds": round(train_seconds, 1), "gpu": torch.cuda.get_device_name(0),
              "gpu_peak_allocated_gib": round(peak, 2), "gpu_peak_reserved_gib": round(reserved, 2)}
    if best["step"] == 0:
        result["outcome"] = "no checkpoint beat the pretrained model on validation AUC; nothing saved"
        print("no improvement over the pretrained model on validation; nothing saved")
    else:
        model.load_state_dict({**model.state_dict(), **{k: v.to(dev) for k, v in best_state.items()}})
        merged = model.merge_and_unload()
        out = ROOT / "backend" / "data" / "models" / a.name
        out.mkdir(parents=True, exist_ok=True)
        merged.to(torch.float16).save_pretrained(out)
        tok.save_pretrained(out)
        result["saved_to"] = str(out.relative_to(ROOT))
        print("saved", out)
    (ROOT / "eval" / "results" / "phase11_finetune.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("best", "stopped_early", "train_seconds", "gpu_peak_allocated_gib", "gpu_peak_reserved_gib", "trainable_params")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
