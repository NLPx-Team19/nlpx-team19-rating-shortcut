"""Real test reviews (rating removed) for demo.py, chosen BECAUSE RoBERTa A flips on them; the page says so."""
import json, sys
import pyarrow.parquet as pq
from ratings import clean_html, scrub
ids = "test_07280 test_06185 test_10529 test_19236 test_21529 test_13821".split()
T = pq.read_table(sys.argv[1] if len(sys.argv) > 1 else "data/test-00000-of-00001.parquet").column("text").to_pylist()
r = {c: json.load(open(f"results/main/roberta_{c}_seed1.json")) for c in "AB"}
rates = (f"Over all {r['A']['n_flip_probe']:,} test reviews with an x/10 rating, turning x into 10-x changes the answer of model A in "
         f"{100*r['A']['flip_rate']:.1f}% and of model B in {100*r['B']['flip_rate']:.1f}% (RoBERTa, seed 1).")
json.dump(dict(rates=rates, examples=[dict(id=i, text=scrub(clean_html(T[int(i[5:])]))) for i in ids]), open("demo_web/ui/examples.json", "w"), indent=1)
print(rates)
