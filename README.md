# Do sentiment models read the review or just the rating?

[![CI](https://github.com/NLPx-Team19/nlpx-team19-rating-shortcut/actions/workflows/ci.yml/badge.svg)](https://github.com/NLPx-Team19/nlpx-team19-rating-shortcut/actions/workflows/ci.yml)

Team 19, CSE 484/654 NLP, Fall 2026. Some IMDb reviews contain their own answer ("7/10", "3 stars"). We trained the same
models with those ratings kept (**A**) and deleted (**B**) and compared them on 21,807 test reviews without a rating.

**Deleting the ratings did not make the models better.** But a model that saw them does lean on them: when we turn 9/10
into 1/10, RoBERTa A changes its answer in 29% of the 2,289 reviews with an x/10 rating, RoBERTa B in 0.6%.

| Accuracy on rating-free reviews, 3 seeds | A, ratings kept | B, ratings deleted | B − A (95% CI) |
|---|---|---|---|
| DistilBERT | 93.27% | 93.27% | +0.01 [−0.10, +0.12], not a real difference |
| RoBERTa | 95.36% | 95.24% | −0.13 [−0.24, −0.02], real but very small |

```mermaid
flowchart LR
  R[50,000 IMDb reviews] --> X[ratings.py<br/>finds the ratings]
  X -->|kept| A[Model A]
  X -->|deleted| B[Model B]
  X -->|reviews without a rating| T[Test set<br/>21,807 reviews]
  A --> P[Predictions]
  B --> P
  T --> P
  P --> S[Statistics, error analysis, demo]
```

## Quick start

**No installation: [team19.dev/demo](https://team19.dev/demo/).** Six reviews work right away; for your own text, the models (499 MB) run in your browser. How: [`demo_web/`](demo_web/README.md).

**On a phone: [live.team19.dev](https://live.team19.dev).** The same models on our server, access on request. How: [`demo_server/`](demo_server/README.md).

The browser version from your own computer. Needs Python 3.11 or newer and git; on Windows, use Git Bash:

```bash
git clone https://github.com/NLPx-Team19/nlpx-team19-rating-shortcut && bash nlpx-team19-rating-shortcut/run.sh demo
```

| Command (inside the folder) | What you get | Needs |
|---|---|---|
| `bash run.sh demo` | the same page and models as team19.dev, from your computer | a browser and about 2.5 GB of free memory; downloads 535 MB the first time |
| `bash run.sh check` | our final tables, recomputed from the saved predictions and compared | CPU |
| `bash run.sh train` | all 18 models trained again, in `rerun/`; our results stay as they are | one GPU with 6 GB or more, about 4.5 h on a T4 |

The two demo models are RoBERTa A and B, seed 1. The [models-web-v1](https://github.com/NLPx-Team19/nlpx-team19-rating-shortcut/releases/tag/models-web-v1)
release has them for the browser, [models-v1](https://github.com/NLPx-Team19/nlpx-team19-rating-shortcut/releases/tag/models-v1) has the same weights for Python.

## Where things are

| Path | What |
|---|---|
| `ratings.py`, `tests/test_ratings.py` | finding and deleting ratings, with tests |
| `run_baseline.py` | TF-IDF baselines |
| `train_main.py`, `train_inject.py` | DistilBERT and RoBERTa runs; the rating-injection ablation |
| `analyze_main.py`, `analyze_inject.py` | statistics |
| `results/main/summary.md`, `results/inject/summary.md` | final tables |
| `results/main/*_test_preds.jsonl` | one prediction per test review and run |
| `annotations/` | error categories |
| `demo_web/` | the demo; both models run in the browser |
| `demo_server/` | the same demo on our server, for phones (live.team19.dev, access on request) |
| `site/` | the project page, [team19.dev](https://team19.dev) |
| `demo.py` | puts page, demo and models together, for GitHub Pages and for `run.sh demo` |

Every push runs the unit tests, recomputes the final tables from the saved predictions, and starts the demo on Linux,
macOS and Windows.

## Baselines

```bash
pip install -r requirements.txt
python run_baseline.py          # CPU only, ~10 min on 2 CPUs; writes results/
python tests/test_ratings.py    # regex unit tests
```

Put the data in `data/` first (not committed: the dataset has no stated licence, so we do not
redistribute it). `bash download_data.sh` downloads both files and checks their SHA-256:

* train-00000-of-00001.parquet `db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c`
* test-00000-of-00001.parquet `b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da`

Data sources:

* **Primary (used for the reported numbers):** HuggingFace mirror
  `huggingface.co/datasets/stanfordnlp/imdb`, config `plain_text`, files
  `data/train-00000-of-00001.parquet` and `data/test-00000-of-00001.parquet`
  (25,000 + 25,000 rows, 12,500/12,500 each; same train/test split as
  Maas et al. 2011, v1.0). Review IDs = row index in each parquet
  (`train_00123`, `test_04567`). This mirror has no star ratings.
* Fallback: the original `aclImdb_v1.tar.gz` (or extracted `aclImdb/`) in `data/`;
  IDs are then `test/pos/123_8.txt` and true star ratings are used in the error analysis.

## What it does

1. `<br />` → space; `ratings.py` finds explicit ratings with 11 precision-first regexes
   (x/10, x out of 10, x/100, x/5, x out of 5/4, star symbols, "3 stars", "give it two stars",
   "give it a 7", "Rating: 7", letter grades). `scrub()` deletes the matched expression.
   Unit tests: `python tests/test_ratings.py`.
2. Splits: train 25,000 → stratified 10% dev (2,500, `random_state=0`) + 22,500 train.
   Frozen primary test set = test reviews with no regex match
   (`results/test_rating_free_ids.txt`); rated test subset in `results/test_rated_ids.txt`;
   dev IDs in `results/dev_ids.txt`.
3. Conditions: A = raw text, B = ratings scrubbed in train and dev. The rating-free test
   set is identical under A and B.
4. Systems: majority class; word 1–2-gram TF-IDF + LR; char_wb 2–5-gram TF-IDF + LR
   (`max_features=500,000` cap for memory). TF-IDF: `sublinear_tf=True, min_df=2`;
   word tokens keep 1-character tokens so "7/10" becomes the bigram "7 10".
   LR: `solver="liblinear"`, `C_word=32`, `C_char=8`: tuned **once** on the dev set
   (condition A, dev seed 0, grid 0.25–128; `python tune_c.py` → `results/c_sweep.json`)
   and then frozen for both conditions and all seeds. The test set was not used for tuning.
   A first run with C=1 for both models is kept in `results/sensitivity_C1/`.
5. Metrics: accuracy on rating-free test (primary), dev, rated test (raw and scrubbed).
   95% bootstrap CI (10,000 resamples of test reviews, `numpy.random.default_rng(0)`),
   paired bootstrap CI for B−A (same resample indices), exact McNemar (binomial on
   discordant pairs, `scipy.stats.binomtest`). LR is deterministic, so the seed spread is
   over dev-split seeds 0, 1, 2 (mean ± std of rating-free test accuracy).
6. Flip probe: on rated test reviews with an x/10 rating, x → 10−x (`invert_x10`);
   fraction of predictions that change.
7. Error analysis: 40 random errors (seed 0) of word model A on the rating-free test set
   → `results/errors_sample.jsonl`; manual categories in `annotations/error_categories.csv`;
   `make_error_analysis.py` (called by `run_baseline.py`) writes `results/error_analysis.md`.

## DistilBERT A-vs-B pilot (mid-project)

`distilbert_pilot.py` fine-tunes `distilbert-base-uncased` on condition A and on condition B
with the same split, regexes and `scrub()` as the baselines. Pilot size (to fit a laptop):
a fixed stratified subset of 2,000 training reviews (identical for A and B), 1 epoch,
max length 256 with head+tail truncation (first 63 + last 191 word pieces; the proposal's
128 + 382 scaled down), lr 2e-5, effective batch 16, linear decay, seeds 1–3.
Evaluated on the full dev split (2,500) and its rating-free part (2,174).

```bash
pip install -r requirements-mac.txt   # torch, transformers, ...
# model files in models/distilbert-base-uncased/: config.json, tokenizer_config.json (committed),
# model.safetensors and vocab.txt (download from huggingface.co/distilbert/distilbert-base-uncased)
for s in 1 2 3; do python distilbert_pilot.py --cond A B --device mps --micro_bs 16 --seed $s; done
```

Writes `results/distilbert_pilot.json` (one entry per condition and seed) and per-review
dev predictions. The pilot ran on an Apple M1 GPU (MPS), about 3 min per run.
The main runs use `train_main.py` with the same pipeline at full size (see below).


## Main runs (final)

```bash
pip install -r requirements-gpu.txt
bash run_main.sh        # one GPU with >= 6 GB, about 4.5 h on a T4; skips our finished runs, "bash run.sh train" repeats them
```

`train_main.py` fine-tunes `distilbert-base-uncased` and `roberta-base` on conditions A and B with the
full 22,500 training reviews: 512 tokens (first 128 + last 382), 2 epochs, batch 16, lr 2e-5 with linear
decay, fp16, seeds 1-3. It uses the same split, regexes and frozen test IDs as the baselines and stops if
they differ. Outputs in `results/main/`:

* `{model}_{A|B}_seed{s}.json`: scores, settings, time, library versions
* `*_test_preds.jsonl`: `pred`, `prob_pos`, `rating_free`, plus `prob_pos_scrubbed` (rating deleted) and
  `prob_pos_inverted` (x/10 turned into (10-x)/10) for rated reviews
* `summary.md` (`analyze_main.py`): table, paired bootstrap for B-A, exact McNemar
* `error_analysis_distilbert.md` (`sample_errors.py`, `error_compare.py`): 40 random DistilBERT-A errors next
  to the 40 Word-A errors. Claude proposed the categories of both samples; team members
  checked them.

`train_inject.py` is the rating-injection ablation: true star ratings from the original archive are added to
50% or 100% of the training and dev reviews (0% = condition B, about 13% = condition A).
`analyze_inject.py` writes `results/inject/summary.md`. Accuracy on rating-free reviews: 93.27% (B), 92.62% (50%),
63.65% (100%; seeds 77.0 / 50.4 / 63.6).

Runs are seeded but not bit-for-bit deterministic on a GPU. All reported runs used one Tesla T4 on Google Colab.

## Demo

`bash run.sh demo` serves http://127.0.0.1:8019/demo/ on your own computer. After the first start it works without internet. Type a review or take one of the six examples, add a rating with the slider and see which model changes
its answer. The examples were chosen because model A flips on them; the page says so and shows the overall rates.

## Outputs

`results/results.json`, `results/results.md`, `results/error_analysis.md`,
`results/errors_sample.jsonl`, frozen ID files, `results/run.log`.

## Versions and seeds

Python 3.13, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, pyarrow 26.0.1
(`requirements.txt`). Seeds: dev split 0 (primary), 1, 2; bootstrap 0; error sample 0;
LR `random_state=0`. 2 CPUs, < 7 GB RAM.

## Data licence / citation

IMDb Large Movie Review Dataset v1.0 (Maas et al., ACL 2011); no licence stated, the
authors ask to cite the paper. HF card lists licence "other".

## AI use

We used Claude (Anthropic) as an assistant under the team's protocol. It wrote and ran most of the scripts (baselines,
training, ablation, statistics, demo) and proposed the error categories; team members checked them. All numbers come from our own runs.
