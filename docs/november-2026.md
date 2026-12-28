# Murphy 1 · November 2026 holdout

The original tables and plots use the model’s working name, **G-slim**. Commit `5b3f72c` recorded the model and pass marks before the test. Commit `7727967` added these results.

Model SHA-256 `7d262056ce0ce32f21efc48e40c061da58780778293521f356c127cf7c3ccb52`. The [saved seven-input classifier](../models/murphy-1.json) used pre-move win chance from the unrestricted 5,000-node Stockfish search. Training used all 50,000 October games. The test held the model and its calibration fixed.

The test covered 96,951 positions from 10,000 games played on 2026.11.01 UTC. It excluded all 100 original pilot game IDs.

**5 of 5 pass marks met.**

| Check | Group | Positions | Mean forecast | Actual | Result | 95% interval | Required | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ROC AUC | All | 96,951 | — | — | 0.83096 | [0.82765, 0.83416] | ≥ 0.82000 | PASS |
| Calibration error | All | 96,951 | — | — | 0.585 pp | [0.511 pp, 0.887 pp] | ≤ 1.000 pp | PASS |
| Calibration error | Under 1,200 | 21,296 | — | — | 0.926 pp | [0.827 pp, 1.643 pp] | ≤ 2.000 pp | PASS |
| 30–40% absolute gap | All | 7,261 | 34.901% | 36.069% | 1.168 pp | [0.129 pp, 2.245 pp] | ≤ 3.000 pp | PASS |
| 30–40% absolute gap | Under 1,200 | 2,112 | 35.068% | 37.263% | 2.196 pp | [0.237 pp, 4.126 pp] | ≤ 3.000 pp | PASS |

The [precommitted pass marks](october-2026.md#november-pass-marks) apply to unrounded estimates. The 95% intervals use 1,000 draws of whole games. Calibration error weights absolute mean gaps by bin count over 20 equal-width bins. The forecast check uses the absolute difference between the actual mistake rate and mean prediction for 30% ≤ p < 40%. One pp is one percentage point.

## Scores

The November test had 96,951 positions from 10,000 games, 19.58% mistakes and 9.53% blunders.

95% intervals use 1,000 whole-game bootstrap draws.

| Model | Brier | Log loss | ROC AUC | Average precision |
|---|---|---|---|---|
| G-slim · Seven inputs | 0.1179 [0.1165, 0.1195] | 0.3735 [0.3694, 0.3779] | 0.8310 [0.8277, 0.8342] | 0.5558 [0.5480, 0.5645] |

![Calibration](november-calibration.png)

- For the 4,383 forecasts near 30% (27.5% to <32.5%) from Murphy 1, the mean prediction was 29.8% and the observed rate was 31.4%.

## Mistake rates at the extremes

Within each model, the safest and riskiest 10% each contain one tenth of the held-out positions rounded down. Ties follow the original row order.

| Model | Group | Positions | Mistakes | Observed rate |
|---|---|---:|---:|---:|
| G-slim | safest | 9,695 | 108 | 1.11% |
| G-slim | riskiest | 9,695 | 6,275 | 64.72% |

## Risk within each mover rating band

ROC AUC uses every position in the band. Each model ranks the positions again within that band. The two observed mistake rates use equal-sized groups rounded down as above. A dash marks an undefined statistic.

| Rating | Model | Positions | ROC AUC | Positions per group | Safest 10% | Riskiest 10% |
|---|---|---:|---:|---:|---:|---:|
| <1000 | G-slim | 9,759 | 0.8145 | 975 | 2.56% | 76.21% |
| [1000, 1200) | G-slim | 11,537 | 0.8115 | 1,153 | 1.82% | 67.74% |
| [1200, 1400) | G-slim | 14,425 | 0.8088 | 1,442 | 2.50% | 64.91% |
| [1400, 1600) | G-slim | 16,312 | 0.8270 | 1,631 | 1.53% | 64.44% |
| [1600, 1800) | G-slim | 15,892 | 0.8359 | 1,589 | 0.88% | 60.73% |
| [1800, 2000) | G-slim | 13,037 | 0.8352 | 1,303 | 1.30% | 57.71% |
| [2000, 2200) | G-slim | 9,168 | 0.8298 | 916 | 0.55% | 49.67% |
| ≥2200 | G-slim | 6,821 | 0.8221 | 682 | 1.47% | 44.13% |

## Mistake rates by share of initial time left

Divide the mover's previous clock reading by the starting time. Increments can raise this above 100%. A zero starting time gives an undefined share. Intervals include the lower bound and exclude the upper bound.

| Share | Positions | Mistakes | Observed rate |
|---|---:|---:|---:|
| <5% | 906 | 194 | 21.41% |
| [5%, 10%) | 1,151 | 221 | 19.20% |
| [10%, 25%) | 2,937 | 633 | 21.55% |
| [25%, 50%) | 8,285 | 1,710 | 20.64% |
| [50%, 75%) | 17,186 | 3,893 | 22.65% |
| [75%, 100%) | 59,895 | 11,443 | 19.11% |
| ≥100% | 6,591 | 891 | 13.52% |

![Rates by rating, time left and share of initial time](november-rates.png)

## Observed rates by rating and time

| Measure | Band | Positions | Mistake rate |
|---|---|---:|---:|
| Rating | <1000 | 9,759 | 31.01% |
| Rating | [1000, 1200) | 11,537 | 24.51% |
| Rating | [1200, 1400) | 14,425 | 22.06% |
| Rating | [1400, 1600) | 16,312 | 19.54% |
| Rating | [1600, 1800) | 15,892 | 17.57% |
| Rating | [1800, 2000) | 13,037 | 15.39% |
| Rating | [2000, 2200) | 9,168 | 13.08% |
| Rating | ≥2200 | 6,821 | 11.20% |
| Seconds left | <10 | 728 | 19.92% |
| Seconds left | [10, 30) | 1,807 | 21.47% |
| Seconds left | [30, 60) | 2,560 | 20.08% |
| Seconds left | [60, 120) | 8,570 | 20.97% |
| Seconds left | [120, 300) | 44,157 | 18.14% |
| Seconds left | [300, 600) | 34,746 | 21.03% |
| Seconds left | ≥600 | 4,383 | 18.75% |

## Calibration across the full probability range

Each model groups positions by its own forecast. Bins include their lower edge and exclude their upper edge, except the last bin includes 100%. The mean is the average forecast in the bin. The observed rate is the share of positions labeled as mistakes. A dash marks an empty bin. Rates based on few positions can vary sharply.

![Calibration for all positions and lower-rated movers](november-range_calibration.png)

### All test positions · 96,951

| Forecast bin | G-slim mistakes | G-slim mean | G-slim observed |
|---|---:|---:|---:|
| 0%–<5% | 731 of 28,915 | 2.76% | 2.53% |
| 5%–<10% | 1,259 of 16,868 | 7.19% | 7.46% |
| 10%–<15% | 1,230 of 9,799 | 12.41% | 12.55% |
| 15%–<20% | 1,494 of 7,798 | 17.32% | 19.16% |
| 20%–<25% | 1,258 of 5,661 | 22.45% | 22.22% |
| 25%–<30% | 1,454 of 5,056 | 27.48% | 28.76% |
| 30%–<35% | 1,291 of 3,741 | 32.52% | 34.51% |
| 35%–<40% | 1,328 of 3,520 | 37.43% | 37.73% |
| 40%–<45% | 1,388 of 3,240 | 42.39% | 42.84% |
| 45%–<50% | 1,198 of 2,518 | 47.43% | 47.58% |
| 50%–<55% | 1,148 of 2,135 | 52.39% | 53.77% |
| 55%–<60% | 1,072 of 1,868 | 57.49% | 57.39% |
| 60%–<65% | 1,142 of 1,784 | 62.45% | 64.01% |
| 65%–<70% | 1,036 of 1,510 | 67.39% | 68.61% |
| 70%–<75% | 795 of 1,091 | 72.25% | 72.87% |
| 75%–<80% | 623 of 787 | 77.38% | 79.16% |
| 80%–<85% | 412 of 518 | 82.28% | 79.54% |
| 85%–<90% | 122 of 137 | 86.72% | 89.05% |
| 90%–<95% | 4 of 5 | 90.52% | 80.00% |
| 95%–100% | 0 of 0 | — | — |

### Mover rating below 1,200 · 21,296

| Forecast bin | G-slim mistakes | G-slim mean | G-slim observed |
|---|---:|---:|---:|
| 0%–<5% | 95 of 3,105 | 3.03% | 3.06% |
| 5%–<10% | 282 of 3,760 | 7.05% | 7.50% |
| 10%–<15% | 249 of 1,937 | 12.37% | 12.85% |
| 15%–<20% | 350 of 1,931 | 17.43% | 18.13% |
| 20%–<25% | 295 of 1,382 | 22.43% | 21.35% |
| 25%–<30% | 411 of 1,380 | 27.49% | 29.78% |
| 30%–<35% | 347 of 1,012 | 32.48% | 34.29% |
| 35%–<40% | 440 of 1,100 | 37.45% | 40.00% |
| 40%–<45% | 435 of 975 | 42.56% | 44.62% |
| 45%–<50% | 381 of 812 | 47.41% | 46.92% |
| 50%–<55% | 406 of 758 | 52.35% | 53.56% |
| 55%–<60% | 369 of 627 | 57.53% | 58.85% |
| 60%–<65% | 387 of 627 | 62.49% | 61.72% |
| 65%–<70% | 412 of 604 | 67.42% | 68.21% |
| 70%–<75% | 330 of 461 | 72.23% | 71.58% |
| 75%–<80% | 299 of 383 | 77.46% | 78.07% |
| 80%–<85% | 262 of 324 | 82.38% | 80.86% |
| 85%–<90% | 100 of 113 | 86.81% | 88.50% |
| 90%–<95% | 4 of 5 | 90.52% | 80.00% |
| 95%–100% | 0 of 0 | — | — |
