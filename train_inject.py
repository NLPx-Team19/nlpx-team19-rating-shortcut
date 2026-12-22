"""Rating-injection ablation (slide 7): how much does accuracy on rating-free reviews change when
p% of the training reviews end with their true rating?

Every written rating is scrubbed first (= condition B, the 0% point); then "x/10" with the reviewer's
true star rating is appended to a fixed random p% of the training and dev reviews (nested: the 50% set is
inside the 100% set). The natural ~13% point is condition A. Everything else is train_main.py unchanged.
Stars come from the file names in the original aclImdb_v1.tar.gz, matched to the HuggingFace rows by text.

    python train_inject.py --pct 50 100 --seeds 1 2 3
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ratings import find_ratings, scrub
from run_baseline import ensure_extracted, load_data, load_split


def with_stars(train, data_dir):
    """Attach the true star rating to every HuggingFace training row (exact text + label match)."""
    pool = defaultdict(list)
    for r in load_split(ensure_extracted(data_dir), "train"):
        pool[r["text"].strip(), r["label"]].append(r["stars"])
    for r in train:
        r["stars"] = pool[r["text"].strip(), r["label"]].pop(0)  # IndexError = no match: stop, never guess
        assert r["stars"] <= 4 if r["label"] == 0 else r["stars"] >= 7
    assert not any(pool.values()), "archive reviews left over"
    return train


def inject(train, pct):
    chosen = set(np.random.default_rng(0).permutation(len(train))[:round(len(train) * pct / 100)].tolist())
    out = []
    for i, r in enumerate(train):
        t = scrub(r["text"])
        out.append({**r, "text": f"{t} {r['stars']}/10" if i in chosen else t})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="results/inject")
    ap.add_argument("--check", action="store_true", help="only build and check the injected data (no GPU)")
    a = ap.parse_args()
    train, test, source = load_data(Path("data"))
    train = with_stars(train, Path("data"))
    data = {p: inject(train, p) for p in a.pct}
    for p, d in data.items():
        n = sum(r["text"].endswith(f" {r['stars']}/10") for r in d)
        seen = sum(any(m.pattern == "x10_slash" for m in find_ratings(r["text"])) for r in d)
        print(f"{p}%: rating appended to {n}/{len(d)}, found again by the regex in {seen}; e.g. ...{d[0]['text'][-60:]!r}", flush=True)
        assert n == round(len(d) * p / 100)
    if a.check:
        return
    import train_main
    for s in a.seeds:
        for p in a.pct:
            train_main.load_data = lambda _dir, d=data[p]: (d, test, source + f" + star ratings of aclImdb_v1 on {p}%")
            sys.argv = ["train_main.py", "--model", "distilbert", "--cond", f"I{p}", "--seeds", str(s),
                        "--out_dir", a.out_dir, "--limit", str(a.limit)]
            train_main.main()


if __name__ == "__main__":
    main()
