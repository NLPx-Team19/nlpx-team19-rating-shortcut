# Main results (accuracy %, mean ± sample std over seeds)

| model | cond | seeds | dev | rating-free test | rated test | rated test, scrubbed | flip rate |
|---|---|---|---|---|---|---|---|
| distilbert | A | 1,2,3 | 92.87 ± 0.14 | 93.27 ± 0.11 | 94.12 ± 0.71 | 93.59 ± 0.23 | 1.72 ± 2.10 |
| distilbert | B | 1,2,3 | 92.71 ± 0.26 | 93.27 ± 0.10 | 93.53 ± 0.10 | 93.48 ± 0.15 | 0.28 ± 0.15 |
| roberta | A | 1,2,3 | 94.65 ± 0.13 | 95.36 ± 0.09 | 97.50 ± 0.10 | 95.21 ± 0.29 | 28.95 ± 0.81 |
| roberta | B | 1,2,3 | 94.15 ± 0.12 | 95.24 ± 0.10 | 95.34 ± 0.31 | 95.05 ± 0.33 | 0.60 ± 0.05 |

## distilbert: B − A on 21807 rating-free test reviews

- mean +0.01 points, seed std 0.05, 95% paired CI [-0.10, +0.12] → **NOT real by the fixed rule**
- seed 1: +0.05; McNemar A-only right 206, B-only right 216, p = 0.661
- seed 2: +0.03; McNemar A-only right 202, B-only right 208, p = 0.805
- seed 3: -0.05; McNemar A-only right 227, B-only right 217, p = 0.669

## roberta: B − A on 21807 rating-free test reviews

- mean -0.13 points, seed std 0.04, 95% paired CI [-0.24, -0.02] → **real by the fixed rule, but below the 0.2-point smallest difference of interest**
- seed 1: -0.08; McNemar A-only right 206, B-only right 188, p = 0.392
- seed 2: -0.14; McNemar A-only right 223, B-only right 193, p = 0.155
- seed 3: -0.16; McNemar A-only right 237, B-only right 202, p = 0.105
