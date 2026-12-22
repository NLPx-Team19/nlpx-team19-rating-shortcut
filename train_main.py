"""Main A-vs-B runs: full training set, frozen rating-free test set, flip probe.

Same data, split, regexes, truncation and optimiser as distilbert_pilot.py; the size is the
planned one (22,500 reviews, 512 tokens = 128 head + 382 tail, 2 epochs, fp16, lr 2e-5, batch 16).
One JSON + one prediction file per run in results/main/; finished runs are skipped on restart.

    python train_main.py --model distilbert --seeds 1 2 3
    python train_main.py --model roberta --seeds 1
"""
import argparse
import gc
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from distilbert_pilot import batches, encode_head_tail, log, set_seed
from ratings import has_rating, invert_x10, scrub
from run_baseline import load_data

DEV = "cuda" if torch.cuda.is_available() else "xpu"
GPU = getattr(torch, DEV)
HUB = {"distilbert": "distilbert/distilbert-base-uncased", "roberta": "FacebookAI/roberta-base"}


@torch.no_grad()
def predict(model, seqs, pad_id, bs=64):
    """Probability of 'positive' per review, in input order."""
    model.eval()
    probs = np.zeros(len(seqs))
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
    for idx, ids, att, _ in batches([seqs[j] for j in order], [0] * len(order), bs, pad_id):
        with torch.autocast(DEV, dtype=torch.float16):
            logits = model(input_ids=ids.to(DEV), attention_mask=att.to(DEV)).logits
        p = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
        for r, k in enumerate(idx):
            probs[order[k]] = p[r]
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=HUB, default="distilbert")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cond", nargs="+", default=["A", "B"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only N train and N test reviews")
    ap.add_argument("--out_dir", default="results/main")
    ap.add_argument("--save_seed", type=int, default=1, help="keep the weights of this seed for the demo")
    a = ap.parse_args()
    assert GPU.is_available(), "needs an NVIDIA (cuda) or Intel (xpu) GPU"
    gpu = GPU.get_device_name(0)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_all, test, source = load_data(Path("data"))
    y_all = [r["label"] for r in train_all]
    tr_idx, dv_idx = train_test_split(np.arange(len(train_all)), test_size=0.1, stratify=y_all, random_state=0)
    tr = [train_all[i] for i in sorted(tr_idx)]
    dv = [train_all[i] for i in sorted(dv_idx)]
    # the frozen files decide; the regexes must reproduce them exactly
    frozen = Path("results/test_rating_free_ids.txt").read_text().split()
    assert [r["id"] for r in test if not has_rating(r["text"])] == frozen and len(frozen) == 21807
    assert {r["id"] for r in dv} == set(Path("results/dev_ids.txt").read_text().split())
    log(f"gpu={gpu} train={len(tr)} dev={len(dv)} test={len(test)} frozen rating-free={len(frozen)}")
    if a.limit:
        rng = random.Random(0)
        tr, dv, test = rng.sample(tr, a.limit), rng.sample(dv, a.limit), rng.sample(test, a.limit)
    frozen = set(frozen)

    tok = AutoTokenizer.from_pretrained(HUB[a.model])
    enc = lambda texts: encode_head_tail(tok, texts, a.max_len)
    y_tr = [r["label"] for r in tr]
    y_dv = np.array([r["label"] for r in dv])
    y_te = np.array([r["label"] for r in test])
    rf = np.array([r["id"] in frozen for r in test])
    inv = [invert_x10(r["text"]) for r in test]
    x10 = np.array([i != r["text"] for i, r in zip(inv, test)])
    te_seqs = enc([r["text"] for r in test])
    rated_idx, x10_idx = np.flatnonzero(~rf), np.flatnonzero(x10)
    scr_seqs = enc([scrub(test[i]["text"]) for i in rated_idx])
    inv_seqs = enc([inv[i] for i in x10_idx])
    log(f"encoded; rated test={len(rated_idx)} x/10 flip-probe={len(x10_idx)}")

    for seed in a.seeds:
        for cond in a.cond:
            name = f"{a.model}_{cond}_seed{seed}"
            res_path = out / f"{name}.json"
            if res_path.exists():
                log("skip finished", name)
                continue
            f = scrub if cond == "B" else (lambda t: t)
            tr_seqs, dv_seqs = enc([f(r["text"]) for r in tr]), enc([f(r["text"]) for r in dv])
            set_seed(seed)
            GPU.reset_peak_memory_stats()
            model = AutoModelForSequenceClassification.from_pretrained(HUB[a.model], num_labels=2).float().to(DEV)
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
            steps = a.epochs * ((len(tr_seqs) + a.bs - 1) // a.bs)
            sched = get_linear_schedule_with_warmup(opt, 0, steps)
            scaler = torch.amp.GradScaler(DEV)
            order = random.Random(seed)
            t0, step, run_loss = time.time(), 0, 0.0
            for ep in range(a.epochs):
                model.train()
                for _, ids, att, y in batches(tr_seqs, y_tr, a.bs, tok.pad_token_id, order):
                    with torch.autocast(DEV, dtype=torch.float16):
                        loss = model(input_ids=ids.to(DEV), attention_mask=att.to(DEV), labels=y.to(DEV)).loss
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    run_loss += loss.detach()
                    if step % 100 == 0 or step == steps:
                        el = time.time() - t0
                        n = step % 100 or 100
                        log(f"{name} ep{ep} {step}/{steps} loss {float(run_loss) / n:.4f} eta {el / step * (steps - step) / 60:.1f} min")
                        run_loss = 0.0
            train_min = (time.time() - t0) / 60
            t1 = time.time()
            pad = tok.pad_token_id
            p_dv, p_te = predict(model, dv_seqs, pad), predict(model, te_seqs, pad)
            p_scr, p_inv = predict(model, scr_seqs, pad), predict(model, inv_seqs, pad)
            ok = (p_te >= .5) == y_te
            flips = (p_inv >= .5) != (p_te[x10_idx] >= .5)
            mean = lambda v: float(np.mean(v)) if len(v) else None
            res = dict(model=HUB[a.model], cond=cond, seed=seed, smoke=bool(a.limit),
                       dev_acc=mean((p_dv >= .5) == y_dv), test_rating_free_acc=mean(ok[rf]),
                       test_rated_acc=mean(ok[~rf]),
                       test_rated_scrubbed_acc=mean((p_scr >= .5) == y_te[rated_idx]),
                       flip_rate=mean(flips), flips=int(flips.sum()), n_flip_probe=len(x10_idx),
                       n_train=len(tr), n_dev=len(dv), n_test_rating_free=int(rf.sum()), n_test_rated=int((~rf).sum()),
                       settings=dict(epochs=a.epochs, max_len=a.max_len, lr=a.lr, bs=a.bs, weight_decay=0.0,
                                     warmup=0, clip=1.0, precision="fp16"),
                       train_minutes=round(train_min, 1), eval_minutes=round((time.time() - t1) / 60, 1), gpu=gpu,
                       peak_gpu_gb=round(GPU.max_memory_allocated() / 2**30, 2), source=source,
                       versions=dict(python=platform.python_version(), torch=torch.__version__,
                                     transformers=transformers.__version__, numpy=np.__version__))
            inv_p = dict(zip(x10_idx.tolist(), p_inv))
            scr_p = dict(zip(rated_idx.tolist(), p_scr))
            with open(out / f"{name}_test_preds.jsonl", "w") as fh:
                for i, r in enumerate(test):
                    d = dict(id=r["id"], gold=r["label"], pred=int(p_te[i] >= .5), prob_pos=round(float(p_te[i]), 5),
                             rating_free=bool(rf[i]))
                    if i in scr_p: d["prob_pos_scrubbed"] = round(float(scr_p[i]), 5)
                    if i in inv_p: d["prob_pos_inverted"] = round(float(inv_p[i]), 5)
                    fh.write(json.dumps(d) + "\n")
            with open(out / f"{name}_dev_preds.jsonl", "w") as fh:
                for r, p in zip(dv, p_dv):
                    fh.write(json.dumps(dict(id=r["id"], gold=r["label"], pred=int(p >= .5), prob_pos=round(float(p), 5))) + "\n")
            if seed == a.save_seed and not a.limit:
                model.half().save_pretrained(f"models/{a.model}_{cond}")
                tok.save_pretrained(f"models/{a.model}_{cond}")
            # written last and atomically: its existence means the run is complete
            tmp = res_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, indent=2))
            os.replace(tmp, res_path)
            log("DONE", name, {k: res[k] for k in ("dev_acc", "test_rating_free_acc", "test_rated_acc", "flip_rate", "train_minutes")})
            del model, opt, sched, scaler
            gc.collect()
            GPU.empty_cache()
    log("ALL DONE")


if __name__ == "__main__":
    main()
