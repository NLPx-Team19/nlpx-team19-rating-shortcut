#!/usr/bin/env bash
# Final runs, one command: data, 6 DistilBERT + 6 RoBERTa runs, rating-injection ablation, statistics.
# Needs one GPU with >= 6 GB (about 4.5 h on a T4). Finished runs are skipped, so it can be restarted.
set -euo pipefail
bash download_data.sh
[ -f data/aclImdb_v1.tar.gz ] || curl -L --fail -o data/aclImdb_v1.tar.gz https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
python train_main.py --model distilbert --seeds 1 2 3
python train_main.py --model roberta --seeds 1 2 3
python train_inject.py --pct 50 100 --seeds 1 2 3
python analyze_inject.py
python baseline_preds.py
python analyze_main.py results/main
