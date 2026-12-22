"""Draw 40 random errors (default_rng(0), like the Word-A sample) of the final transformer on the rating-free test
set and compare its errors with Word-A's. Writes results/main/errors_{run}.jsonl (texts are for annotation)."""
import json, re, sys
import numpy as np, pyarrow.parquet as pq
from pathlib import Path
from ratings import clean_html
run = sys.argv[1]; data = Path(sys.argv[2] if len(sys.argv) > 2 else "data"); M = Path("results/main")
load = lambda f: {r["id"]: r for r in map(json.loads, open(f)) if r["rating_free"]}
P, W = load(M / f"{run}_test_preds.jsonl"), load(M / "word_A_test_preds.jsonl")
texts = [clean_html(t) for t in pq.read_table(data / "test-00000-of-00001.parquet").column("text").to_pylist()]
err = [i for i in P if P[i]["pred"] != P[i]["gold"]]; we = {i for i in W if W[i]["pred"] != W[i]["gold"]}
fn = sum(P[i]["gold"] for i in err)
print(f"{run}: {len(err)} errors ({fn} false neg, {len(err)-fn} false pos); Word-A {len(we)}; both wrong {len(we & set(err))}; "
      f"Word-A errors fixed {len(we - set(err))}; new errors {len(set(err) - we)}")
old = [json.loads(l)["id"] for l in open("results/errors_sample.jsonl")]
print("of the 40 sampled Word-A errors, now right:", sum(P[i]["pred"] == P[i]["gold"] for i in old), [i for i in old if P[i]["pred"] == P[i]["gold"]])
conf = np.array([abs(P[i]["prob_pos"] - .5) * 2 for i in err]); print("errors with confidence >= 0.8:", round(float((conf >= .8).mean()), 3))
pick = sorted(np.random.default_rng(0).choice(len(err), 40, replace=False))
with open(M / f"errors_{run}.jsonl", "w") as f:
    for n, k in enumerate(pick, 1):
        i = err[k]; t = texts[int(i[5:])]
        f.write(json.dumps(dict(n=n, id=i, gold=["neg", "pos"][P[i]["gold"]], prob_pos=P[i]["prob_pos"], word_a_wrong=i in we, n_words=len(t.split()), text=re.sub(r"\S+@\S+", "[email]", t))) + "\n")
