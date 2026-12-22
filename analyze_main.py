"""Statistics for the main runs. Decision rule fixed at mid-project: B-A is real only if the mean
exceeds the seed std AND the 95% paired-bootstrap CI (10,000 resamples of reviews) excludes 0;
exact McNemar per seed is the second check; smallest difference called real ~0.2 points."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from run_baseline import mcnemar_exact
D = Path(sys.argv[1] if len(sys.argv) > 1 else "results/main")
runs = defaultdict(dict)
for p in sorted(D.glob("*_seed*.json")):
    r = json.loads(p.read_text()); m = p.stem.split("_")[0]
    rows = [json.loads(l) for l in open(D / f"{p.stem}_test_preds.jsonl")]
    rf = [x for x in rows if x["rating_free"]]
    ok = np.array([x["pred"] == x["gold"] for x in rf])
    assert abs(ok.mean() - r["test_rating_free_acc"]) < 1e-9, p
    runs[m][(r["cond"], r["seed"])] = (r, ok, [x["id"] for x in rf])
def ms(v): return f"{100*np.mean(v):.2f}" + (f" ± {100*np.std(v, ddof=1):.2f}" if len(v) > 1 else " (1 seed)")
L = ["# Main results (accuracy %, mean ± sample std over seeds)", "",
     "| model | cond | seeds | dev | rating-free test | rated test | rated test, scrubbed | flip rate |", "|---|---|---|---|---|---|---|---|"]
S = []
for m, R in runs.items():
    seeds = sorted(s for c, s in R if c == "A" and ("B", s) in R)
    if not seeds: continue
    for c in "AB":
        g = lambda k: ms([R[c, s][0][k] for s in seeds])
        L.append(f"| {m} | {c} | {','.join(map(str,seeds))} | {g('dev_acc')} | {g('test_rating_free_acc')} | {g('test_rated_acc')} | {g('test_rated_scrubbed_acc')} | {g('flip_rate')} |")
    A = np.stack([R["A", s][1] for s in seeds]); B = np.stack([R["B", s][1] for s in seeds])
    ids = {tuple(R[c, s][2]) for c in "AB" for s in seeds}; assert len(ids) == 1, "review order differs"
    d = (B.astype(np.float32) - A).mean(0); rng = np.random.default_rng(0); n = len(d)
    bs = np.concatenate([d[rng.integers(0, n, (250, n))].mean(1) for _ in range(40)]) * 100
    lo, hi = np.percentile(bs, [2.5, 97.5]); diffs = 100 * (B.mean(1) - A.mean(1)); mean = diffs.mean()
    sd = diffs.std(ddof=1) if len(seeds) > 1 else None
    if sd is None: v = "single seed: no seed spread, so descriptive only"
    elif abs(mean) > sd and (lo > 0 or hi < 0): v = "real by the fixed rule" + ("" if abs(mean) >= .2 else ", but below the 0.2-point smallest difference of interest")
    else: v = "NOT real by the fixed rule"
    S += ["", f"## {m}: B − A on {n} rating-free test reviews", "", f"- mean {mean:+.2f} points, seed std {'n/a' if sd is None else f'{sd:.2f}'}, 95% paired CI [{lo:+.2f}, {hi:+.2f}] → **{v}**"]
    for s, a, b, x in zip(seeds, A, B, diffs):
        q, c, p = mcnemar_exact(a, b); S.append(f"- seed {s}: {x:+.2f}; McNemar A-only right {q}, B-only right {c}, p = {p:.3g}")
(D / "summary.md").write_text("\n".join(L + S) + "\n"); print("\n".join(L + S))
