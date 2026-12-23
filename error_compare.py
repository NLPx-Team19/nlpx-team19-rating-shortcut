"""Slide 8: 40 categorised errors of DistilBERT A (seed 1) next to the 40 Word-A errors -> results/main/error_analysis_distilbert.md"""
import csv, json
from collections import Counter
from pathlib import Path
run = "distilbert_A_seed1"; M = Path("results/main")
S = {r["id"]: r for r in map(json.loads, open(M / f"errors_{run}.jsonl"))}
rows = list(csv.DictReader(open("annotations/error_categories_distilbert.csv"))); old = list(csv.DictReader(open("annotations/error_categories.csv")))
desc = json.load(open("annotations/category_descriptions.json"))
assert [r["id"] for r in rows] == [s["id"] for s in S.values()] and len(rows) == len(old) == 40
new, was = Counter(r["category"] for r in rows), Counter(r["category"] for r in old); assert set(new) | set(was) <= set(desc)
def load(f): return {r["id"]: r["pred"] != r["gold"] for r in map(json.loads, open(M / f)) if r["rating_free"]}
D, W = load(f"{run}_test_preds.jsonl"), load("word_A_test_preds.jsonl"); d, w = sum(D.values()), sum(W.values()); both = sum(D[i] and W[i] for i in D)
L = ["# Error analysis: DistilBERT condition A, seed 1, vs word TF-IDF condition A (rating-free test set)", "",
     "DistilBERT categories: proposed by Claude, one primary category per review with a reason; all 40 checked and confirmed by Çağla Şener on 2026-12-23. Word-A categories: Claude's first pass from mid-project, checked by Muhsin Lütfü Duysak.", "",
     f"DistilBERT makes {d} errors, Word-A {w}. Both are wrong on {both}; DistilBERT fixes {w-both} Word-A errors and makes {d-both} new ones.",
     f"Of the 40 sampled Word-A errors, DistilBERT gets {sum(not D[r['id']] for r in old)} right.", "",
     "| category | Word-A (40) | DistilBERT-A (40) | example from DistilBERT |", "|---|---|---|---|"]
for c in sorted(desc, key=lambda c: -new[c]):
    ex = next((r for r in rows if r["category"] == c and r["example"]), None)
    L.append(f"| {desc[c]} | {was[c]} | {new[c]} | {ex['id'] + ', gold ' + S[ex['id']]['gold'] + ': ' + ex['note'] if ex else '-'} |")
L += ["", "Both are random samples of 40, so differences of a few reviews between the columns can be chance.",
      "Ratings the regexes missed in this sample: test_23120 ('Overall: B-'), test_02181 (score change told in prose).", "", "| # | id | gold | p(pos) | words | Word-A also wrong | category | note |", "|---|---|---|---|---|---|---|---|"]
L += [f"| {r['n']} | {r['id']} | {S[r['id']]['gold']} | {S[r['id']]['prob_pos']:.2f} | {S[r['id']]['n_words']} | {'yes' if S[r['id']]['word_a_wrong'] else 'no'} | {r['category']} | {r['note']} |" for r in rows]
(M / "error_analysis_distilbert.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L[:22]))
