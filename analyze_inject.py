"""Injection ablation (DistilBERT): B = 0% of reviews with a rating, I50 / I100 = true star rating appended
to 50% / 100% of train and dev. Same test and rule as analyze_main.py. Writes results/inject/summary.md."""
import json
from pathlib import Path
import numpy as np
def load(p):
    r = json.loads(Path(f"{p}.json").read_text()); rows = [x for x in map(json.loads, open(f"{p}_test_preds.jsonl")) if x["rating_free"]]
    return r, np.array([x["pred"] == x["gold"] for x in rows]), np.array([x["pred"] for x in rows]), [x["id"] for x in rows]
S = (1, 2, 3); R = {(c, s): load(f"results/{'main' if c in 'AB' else 'inject'}/distilbert_{c}_seed{s}") for c in ("B", "A", "I50", "I100") for s in S}
assert len({tuple(v[3]) for v in R.values()}) == 1, "review order differs"
f = lambda v: f"{100*np.mean(v):.2f} ± {100*np.std(v, ddof=1):.2f} ({' / '.join(f'{100*x:.1f}' for x in v)})"
L = ["# Rating injection, DistilBERT, 3 seeds (%, mean ± sample std, then each seed)", "", "| ratings in training | dev | rating-free test | predicts positive, rating-free test | flip rate |", "|---|---|---|---|---|"]
for c, n in (("B", "0% (B)"), ("A", "about 13%, as written (A)"), ("I50", "50%"), ("I100", "100%")):
    L.append(f"| {n} | {f([R[c,s][0]['dev_acc'] for s in S])} | {f([R[c,s][1].mean() for s in S])} | {f([R[c,s][2].mean() for s in S])} | {f([R[c,s][0]['flip_rate'] for s in S])} |")
L += ["", "Difference to B on the rating-free test, paired bootstrap (10,000 resamples of reviews):", ""]
for c in ("I50", "I100"):
    d = np.stack([R[c, s][1].astype(np.float32) - R["B", s][1] for s in S]); m = 100 * d.mean(1); d = d.mean(0); rng = np.random.default_rng(0); n = len(d)
    lo, hi = np.percentile(np.concatenate([d[rng.integers(0, n, (250, n))].mean(1) for _ in range(40)]) * 100, [2.5, 97.5])
    real = abs(m.mean()) > m.std(ddof=1) and (lo > 0 or hi < 0)
    L.append(f"- {c} − B: {m.mean():+.2f} points, seed std {m.std(ddof=1):.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}] → {'real' if real else 'NOT real'} by the fixed rule")
Path("results/inject/summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
