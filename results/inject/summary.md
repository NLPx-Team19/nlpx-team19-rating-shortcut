# Rating injection, DistilBERT, 3 seeds (%, mean ± sample std, then each seed)

| ratings in training | dev | rating-free test | predicts positive, rating-free test | flip rate |
|---|---|---|---|---|
| 0% (B) | 92.71 ± 0.26 (92.4 / 92.7 / 93.0) | 93.27 ± 0.10 (93.4 / 93.2 / 93.3) | 51.07 ± 0.12 (51.2 / 51.0 / 51.0) | 0.28 ± 0.15 (0.4 / 0.1 / 0.3) |
| about 13%, as written (A) | 92.87 ± 0.14 (92.7 / 92.9 / 93.0) | 93.27 ± 0.11 (93.3 / 93.1 / 93.3) | 51.17 ± 0.39 (50.7 / 51.3 / 51.5) | 1.72 ± 2.10 (0.9 / 0.2 / 4.1) |
| 50% | 96.28 ± 0.14 (96.2 / 96.4 / 96.2) | 92.62 ± 0.14 (92.8 / 92.6 / 92.5) | 50.64 ± 0.14 (50.5 / 50.6 / 50.8) | 55.54 ± 9.80 (58.5 / 44.6 / 63.5) |
| 100% | 100.00 ± 0.00 (100.0 / 100.0 / 100.0) | 63.65 ± 13.27 (77.0 / 50.4 / 63.6) | 85.08 ± 14.72 (70.3 / 99.7 / 85.3) | 71.09 ± 10.10 (78.3 / 59.5 / 75.4) |

Difference to B on the rating-free test, paired bootstrap (10,000 resamples of reviews):

- I50 − B: -0.66 points, seed std 0.10, 95% CI [-0.82, -0.49] → real by the fixed rule
- I100 − B: -29.63 points, seed std 13.17, 95% CI [-30.20, -29.05] → real by the fixed rule
