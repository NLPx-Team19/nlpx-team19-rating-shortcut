"""Per-review test predictions of the TF-IDF word baseline (A and B, dev seed 0), for the
baseline-vs-final error comparison. Same features and C as run_baseline.py."""
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from ratings import has_rating, scrub
from run_baseline import load_data, make_lr, word_vec
tr_all, test, _ = load_data(Path("data"))
idx, _ = train_test_split(np.arange(len(tr_all)), test_size=0.1, stratify=[r["label"] for r in tr_all], random_state=0)
tr = [tr_all[i] for i in sorted(idx)]
Path("results/main").mkdir(parents=True, exist_ok=True)
for cond, f in (("A", lambda t: t), ("B", scrub)):
    v = word_vec(); X = v.fit_transform([f(r["text"]) for r in tr])
    m = make_lr(32.0).fit(X, [r["label"] for r in tr])
    p = m.predict_proba(v.transform([r["text"] for r in test]))[:, 1]
    rf = np.array([not has_rating(r["text"]) for r in test]); y = np.array([r["label"] for r in test])
    print(cond, "rating-free acc", round(100 * ((p >= .5) == y)[rf].mean(), 2), "(repo: A 90.42, B 90.53)")
    with open(f"results/main/word_{cond}_test_preds.jsonl", "w") as fh:
        for r, q, z in zip(test, p, rf):
            fh.write(json.dumps(dict(id=r["id"], gold=r["label"], pred=int(q >= .5), prob_pos=round(float(q), 5), rating_free=bool(z))) + "\n")
