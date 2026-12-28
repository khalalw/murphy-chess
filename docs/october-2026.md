# Murphy 1 · October 2026 validation and pilot

How likely is a rated blitz or rapid player to make a mistake on the next move? A **mistake** costs the mover at least 10 percentage points of win chance. A **blunder** costs at least 20 and also counts as a mistake.

[Full October results](#october-2026-validation) · [By rating](#risk-within-each-rating-band) · [Coverage](#what-the-eight-move-cap-leaves-out) · [Calibration](#calibration-across-the-full-range) · [Earlier experiment](#maia-and-stockfish-on-a-fixed-october-sample) · [Reproduce](#reproduce-the-october-results)

## The frozen model

Murphy 1 was called **G-slim** during development. The historical tables use that name throughout. After model selection, the final fit used **all 487,393 positions from 50,000 October games**. The [saved model](../models/murphy-1.json) takes pre-move win chance from **local Stockfish**. The [November report](november-2026.md) covers the single holdout test of this file.

### Why the local version was accepted

**The local version missed the 0.003 ROC AUC loss limit.** The change was **−0.0041**. The experiment stopped at the limit. The decision to accept the local version came **before opening the full November holdout**, for three reasons.

- Lichess pre-move win chance also enters the mistake label. That shared measurement may explain part of its advantage.
- The Lichess evaluation is unavailable for Chess.com games. Local Stockfish can score positions from either platform.
- Calibration was about the same overall and below 1,200. Both paired intervals for the change in calibration error include zero.

Only the pre-move win chance input changed. The comparison used the mover’s cached score from the unrestricted 5,000-node Stockfish search, so it required no new October searches. These results use the same 96,435 validation positions and 1,000 paired draws of whole games. Errors are in percentage points (pp).

| October validation | Lichess | Local | Local − Lichess [95% interval] |
|---|---:|---:|---:|
| ROC AUC | 0.83483 | 0.83072 | −0.00411 [−0.00490, −0.00319] |
| Brier | 0.11305 | 0.11409 | +0.00104 [+0.00083, +0.00120] |
| Log loss | 0.36051 | 0.36415 | +0.00364 [+0.00292, +0.00423] |
| Average precision | 0.55620 | 0.54782 | −0.00839 [−0.01008, −0.00650] |
| Calibration error, overall | 0.332 pp | 0.354 pp | +0.022 [−0.153, +0.196] pp |
| Calibration error, under 1,200 | 1.348 pp | 1.142 pp | −0.205 [−0.630, +0.430] pp |

### November pass marks

Commit `5b3f72c` fixed these five checks and the model file before the holdout opened. Commit `7727967` added the results. **All five must pass.** Each decision uses the unrounded point estimate. The 95% intervals from 1,000 whole-game bootstrap draws describe uncertainty.

| Check | Overall | Mover rating below 1,200 |
|---|---:|---:|
| ROC AUC | ≥ 0.82 | — |
| Calibration error | ≤ 1 percentage point | ≤ 2 percentage points |
| Absolute gap between the actual mistake rate and the mean forecast for 30–40% forecasts | ≤ 3 percentage points | ≤ 3 percentage points |

Calibration error is the position-weighted mean of absolute gaps between predicted and observed rates in 20 equal-width bins. Each bin includes its lower edge. The last includes 100%. For the 30–40% check, pool all forecasts with `0.30 ≤ p < 0.40` within each group. An undefined check fails.

The final test verified the saved JSON against the SHA-256 in [config.toml](../config.toml) and scored 10,000 new November games. It excluded the 100 retired pilot game IDs and checked for overlap with October. The model stayed fixed, without refitting or recalibration. The protocol requires reporting every check, including any failures. Game links and row-level files stay local.

### Swift export and parity

The 100-tree JSON is 150,165 bytes. Its SHA-256 is `7d262056ce0ce32f21efc48e40c061da58780778293521f356c127cf7c3ccb52`. The Python JSON reader and [Swift reader](../Swift/Murphy1.swift) each matched scikit-learn on every October position, with maximum absolute error below 1.7 × 10⁻¹⁶.

Load with `let model = try Murphy1(contentsOf: url)`, then call `try model.predict(inputs)` with seven finite doubles ordered as `rating`, `win_chance` (0–100), `mistake_chance` (0–1), `top_probability`, `top_gap`, `entropy` (nats) and `moves_at_5pct`. The output is the probability of a mistake. Maia and Stockfish still supply the inputs.

In an independent workspace with the [October caches](#reproduce-the-october-results), `python -m murphy.local_eval` reproduces the input comparison and exits with a failure status at the missed limit. The following optional commands retrain the model on October to check the export against scikit-learn and both readers. The exporter refuses to overwrite a different saved model. These steps are unnecessary for prediction.

```sh
OMP_NUM_THREADS=1 python -m murphy.export --parity-csv
swiftc -O -module-cache-path .cache/swift-modules Swift/Murphy1.swift Swift/CheckPredictions.swift -o .cache/CheckPredictions
.cache/CheckPredictions models/murphy-1.json < .cache/predictions.csv
```

## October 2026 validation

**The original model comparisons below use Lichess pre-move win chance.** G-slim met the selection criteria on this split. Its seven inputs gave 0.83483 ROC AUC versus 0.83891 for G-lite. The paired difference was **−0.00408 [−0.00470, −0.00347]**, inside the 0.005 tolerance. Both models still require Maia and Stockfish.

Calibration was less certain. The selection rule allowed an increase of up to 0.5 percentage points in weighted absolute calibration error. G-slim improved by 0.130 points overall and worsened by 0.356 below 1,200. Both estimates pass, but the under-1,200 interval allows worsening of up to 0.674 points. The November protocol therefore included separate checks for that group.

The sample contains **487,393 positions from 50,000 October games**. The sampled positions, row order, labels and game assignments matched the previous run exactly. Replaying each history reproduced all six fields of the saved FEN in every position. A through F retained their original settings, scores and intervals. Selection used October games only.

| Split | Games | Positions | Mistake rate | Blunder rate |
|---|---:|---:|---:|---:|
| Training | 40,111 | 390,958 | 18.57% | 8.73% |
| Validation | 9,889 | 96,435 | 18.68% | 8.80% |

### Validation scores

| Model | Brier ↓ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ |
|---|---:|---:|---:|---:|
| A · Training mean | 0.1519 | 0.4816 | 0.5000 | 0.1868 |
| B · Smoothed bands | 0.1492 | 0.4727 | 0.5955 | 0.2417 |
| C · Logistic regression | 0.1492 | 0.4724 | 0.5975 | 0.2435 |
| C+ · Boosting with win chance | 0.1412 | 0.4439 | 0.6944 | 0.3187 |
| D · C+ with board features | 0.1384 | 0.4350 | 0.7165 | 0.3459 |
| E · D with clocks, opponent rating and exchanges | 0.1366 | 0.4293 | 0.7297 | 0.3614 |
| F · E with Maia-3 5M | 0.1320 | 0.4142 | 0.7589 | 0.4009 |
| G · F with mistake chance | **0.1123** | **0.3573** | **0.8391** | **0.5601** |
| G-lite · G without clock inputs | 0.1124 | 0.3574 | 0.8389 | 0.5600 |
| G-slim · Seven inputs | 0.1130 | 0.3605 | 0.8348 | 0.5562 |

<details>
<summary>95% intervals for each model</summary>

| Model | Brier | Log loss | ROC AUC | Average precision |
|---|---:|---:|---:|---:|
| A | [0.1500, 0.1538] | [0.4770, 0.4859] | [0.5000, 0.5000] | [0.1837, 0.1897] |
| B | [0.1474, 0.1510] | [0.4683, 0.4771] | [0.5902, 0.6009] | [0.2359, 0.2470] |
| C | [0.1473, 0.1510] | [0.4680, 0.4769] | [0.5921, 0.6027] | [0.2372, 0.2497] |
| C+ | [0.1395, 0.1430] | [0.4394, 0.4483] | [0.6900, 0.6987] | [0.3114, 0.3254] |
| D | [0.1367, 0.1402] | [0.4307, 0.4395] | [0.7122, 0.7205] | [0.3381, 0.3528] |
| E | [0.1350, 0.1384] | [0.4251, 0.4339] | [0.7257, 0.7337] | [0.3539, 0.3683] |
| F | [0.1304, 0.1336] | [0.4099, 0.4184] | [0.7550, 0.7627] | [0.3932, 0.4085] |
| G | [0.1108, 0.1138] | [0.3530, 0.3616] | [0.8359, 0.8424] | [0.5517, 0.5684] |
| G-lite | [0.1108, 0.1139] | [0.3531, 0.3617] | [0.8358, 0.8421] | [0.5514, 0.5686] |
| G-slim | [0.1115, 0.1146] | [0.3562, 0.3648] | [0.8317, 0.8381] | [0.5478, 0.5646] |

</details>

### What did each step add?

Adding mistake chance to F produced the largest AUC gain, **+0.08022**. Removing the four clock inputs changed AUC by **−0.00018**, with all four paired intervals including zero. Reducing the model further to seven inputs cost some accuracy on every metric. G-slim still identified 6,211 mistakes in its highest-risk group, 30 fewer than G-lite.

The table gives the first model’s score minus the second’s. Negative changes improve Brier and log loss. Positive changes improve ROC AUC and average precision. The bootstrap resampled all 9,889 validation games with replacement 1,000 times. Every model and rating band shared the same draws. The fitted models stayed fixed. The 2.5th and 97.5th percentiles of the within-draw differences give the interval.

| Difference | Brier ↓ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ |
|---|---:|---:|---:|---:|
| D − C+ | −0.00279 [−0.00305, −0.00252] | −0.00892 [−0.00972, −0.00807] | +0.02213 [+0.02000, +0.02418] | +0.02720 [+0.02327, +0.03119] |
| E − D | −0.00179 [−0.00202, −0.00155] | −0.00563 [−0.00630, −0.00497] | +0.01325 [+0.01172, +0.01492] | +0.01548 [+0.01234, +0.01850] |
| F − E | −0.00466 [−0.00506, −0.00428] | −0.01515 [−0.01627, −0.01403] | +0.02913 [+0.02697, +0.03148] | +0.03958 [+0.03533, +0.04419] |
| G − F | −0.01964 [−0.02044, −0.01879] | −0.05689 [−0.05900, −0.05471] | +0.08022 [+0.07713, +0.08314] | +0.15916 [+0.15238, +0.16601] |
| G-lite − G | +0.00005 [−0.00006, +0.00015] | +0.00012 [−0.00017, +0.00041] | −0.00018 [−0.00052, +0.00017] | −0.00009 [−0.00121, +0.00099] |
| G-slim − G-lite | +0.00066 [+0.00052, +0.00080] | +0.00308 [+0.00260, +0.00353] | −0.00408 [−0.00470, −0.00347] | −0.00380 [−0.00534, −0.00239] |

### Mistake rates in the safest and riskiest 10%

Each model ranks the same 96,435 validation positions. Each group contains 9,643 positions. Ties follow row order. The test recomputes rankings and group sizes in each bootstrap draw.

| Model | Safest 10% | Riskiest 10% |
|---|---:|---:|
| D | 2.37% (229 mistakes) | 40.61% (3,916 mistakes) |
| E | 2.29% (221 mistakes) | 42.36% (4,085 mistakes) |
| F | 1.39% (134 mistakes) | 47.12% (4,544 mistakes) |
| G | 0.90% (87 mistakes) | 64.87% (6,255 mistakes) |
| G-lite | 0.91% (88 mistakes) | 64.72% (6,241 mistakes) |
| G-slim | 1.24% (120 mistakes) | 64.41% (6,211 mistakes) |

| Difference in percentage points | Safest 10% | Riskiest 10% |
|---|---:|---:|
| G − F | −0.49 [−0.73, −0.29] | +17.74 [+16.66, +18.79] |
| G-lite − G | +0.01 [−0.06, +0.10] | −0.15 [−0.52, +0.16] |
| G-slim − G-lite | +0.33 [+0.10, +0.53] | −0.31 [−0.63, +0.08] |

### Risk within each rating band

G improved ROC AUC over F in all eight bands. G-slim’s overall 0.005 tolerance does not hold for every band. Its largest observed gap was **−0.00699** at 2,200 and above.

ROC AUC uses all positions in the band. Each model ranks positions within that band, with group sizes rounded down.

| Mover rating | Positions | D | E | F | G | G-lite | G-slim |
|---|---:|---:|---:|---:|---:|---:|---:|
| Below 1000 | 8,003 | 0.6862 | 0.7027 | 0.7372 | 0.8267 | 0.8265 | 0.8236 |
| [1000, 1200) | 10,526 | 0.6792 | 0.6980 | 0.7348 | 0.8188 | 0.8193 | 0.8149 |
| [1200, 1400) | 13,710 | 0.6971 | 0.7119 | 0.7398 | 0.8333 | 0.8329 | 0.8295 |
| [1400, 1600) | 17,774 | 0.6934 | 0.7124 | 0.7453 | 0.8291 | 0.8291 | 0.8240 |
| [1600, 1800) | 16,737 | 0.7011 | 0.7116 | 0.7442 | 0.8372 | 0.8371 | 0.8321 |
| [1800, 2000) | 13,986 | 0.7144 | 0.7288 | 0.7621 | 0.8508 | 0.8498 | 0.8466 |
| [2000, 2200) | 8,446 | 0.7166 | 0.7272 | 0.7612 | 0.8294 | 0.8288 | 0.8245 |
| ≥2200 | 7,253 | 0.7262 | 0.7360 | 0.7617 | 0.8336 | 0.8348 | 0.8278 |

**Observed mistake rates** run from the safest 10% on the left to the riskiest 10% on the right.

| Mover rating | Per group | D | E | F | G | G-lite | G-slim |
|---|---:|---:|---:|---:|---:|---:|---:|
| Below 1000 | 800 | 5.88% → 53.25% | 5.25% → 57.00% | 4.38% → 60.88% | 2.75% → 79.38% | 2.75% → 79.75% | 3.25% → 79.88% |
| [1000, 1200) | 1,052 | 4.37% → 41.25% | 3.61% → 45.34% | 2.38% → 51.33% | 1.24% → 71.86% | 0.95% → 71.58% | 1.14% → 72.05% |
| [1200, 1400) | 1,371 | 3.36% → 39.46% | 3.21% → 42.16% | 1.82% → 46.97% | 0.88% → 66.89% | 0.88% → 66.74% | 1.46% → 67.40% |
| [1400, 1600) | 1,777 | 2.93% → 38.21% | 2.81% → 40.35% | 1.46% → 46.31% | 1.46% → 64.94% | 1.35% → 65.33% | 1.80% → 64.10% |
| [1600, 1800) | 1,673 | 2.51% → 34.07% | 2.45% → 35.39% | 1.79% → 41.66% | 0.96% → 58.88% | 0.96% → 59.23% | 1.43% → 58.94% |
| [1800, 2000) | 1,398 | 2.29% → 33.12% | 2.00% → 35.84% | 1.22% → 41.56% | 0.64% → 58.80% | 0.57% → 58.30% | 1.07% → 58.58% |
| [2000, 2200) | 844 | 1.18% → 28.44% | 1.30% → 31.52% | 1.07% → 34.95% | 0.59% → 47.04% | 0.47% → 47.63% | 0.71% → 47.63% |
| ≥2200 | 725 | 1.10% → 25.66% | 1.52% → 28.14% | 0.69% → 30.21% | 0.41% → 42.48% | 0.14% → 42.48% | 0.55% → 41.93% |

<details>
<summary>G − F by rating band with paired 95% intervals</summary>

| Rating | Brier ↓ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ |
|---|---:|---:|---:|---:|
| Below 1000 | −0.03111 [−0.03472, −0.02740] | −0.07666 [−0.08555, −0.06796] | +0.08957 [+0.07973, +0.09955] | +0.15807 [+0.13849, +0.17646] |
| [1000, 1200) | −0.02398 [−0.02692, −0.02103] | −0.06272 [−0.06995, −0.05528] | +0.08399 [+0.07423, +0.09322] | +0.16722 [+0.14626, +0.18828] |
| [1200, 1400) | −0.02346 [−0.02590, −0.02099] | −0.06540 [−0.07218, −0.05905] | +0.09355 [+0.08508, +0.10232] | +0.16757 [+0.14833, +0.18667] |
| [1400, 1600) | −0.02010 [−0.02217, −0.01825] | −0.05695 [−0.06222, −0.05214] | +0.08379 [+0.07670, +0.09167] | +0.16066 [+0.14394, +0.17912] |
| [1600, 1800) | −0.01920 [−0.02118, −0.01742] | −0.05854 [−0.06397, −0.05375] | +0.09307 [+0.08591, +0.10089] | +0.17656 [+0.15931, +0.19303] |
| [1800, 2000) | −0.01758 [−0.01949, −0.01553] | −0.05629 [−0.06157, −0.05088] | +0.08872 [+0.08036, +0.09746] | +0.17342 [+0.15222, +0.19246] |
| [2000, 2200) | −0.01009 [−0.01255, −0.00784] | −0.03539 [−0.04225, −0.02913] | +0.06820 [+0.05575, +0.08104] | +0.12190 [+0.09293, +0.15029] |
| ≥2200 | −0.00852 [−0.01068, −0.00652] | −0.03277 [−0.03936, −0.02651] | +0.07194 [+0.05861, +0.08611] | +0.12108 [+0.08988, +0.15374] |

Decile differences are in percentage points (pp).

| Rating | Safest 10% (pp) | Riskiest 10% (pp) |
|---|---:|---:|
| Below 1000 | −1.62 [−2.95, −0.39] | +18.50 [+15.15, +22.14] |
| [1000, 1200) | −1.14 [−2.02, −0.35] | +20.53 [+17.35, +24.20] |
| [1200, 1400) | −0.95 [−1.70, −0.22] | +19.91 [+16.85, +23.07] |
| [1400, 1600) | +0.00 [−0.57, +0.52] | +18.63 [+16.09, +21.26] |
| [1600, 1800) | −0.84 [−1.45, −0.24] | +17.21 [+14.77, +19.87] |
| [1800, 2000) | −0.57 [−1.14, −0.07] | +17.24 [+14.26, +20.16] |
| [2000, 2200) | −0.47 [−1.21, +0.13] | +12.09 [+8.71, +15.87] |
| ≥2200 | −0.28 [−0.87, +0.41] | +12.28 [+8.95, +16.32] |

</details>

<details>
<summary>G-lite − G by rating band with paired 95% intervals</summary>

| Rating | Brier ↓ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ |
|---|---:|---:|---:|---:|
| Below 1000 | −0.00008 [−0.00052, +0.00033] | +0.00017 [−0.00103, +0.00137] | −0.00024 [−0.00129, +0.00087] | +0.00130 [−0.00197, +0.00513] |
| [1000, 1200) | −0.00009 [−0.00041, +0.00023] | −0.00061 [−0.00148, +0.00030] | +0.00048 [−0.00048, +0.00142] | +0.00127 [−0.00130, +0.00393] |
| [1200, 1400) | +0.00012 [−0.00014, +0.00041] | +0.00020 [−0.00047, +0.00096] | −0.00045 [−0.00127, +0.00033] | +0.00114 [−0.00171, +0.00352] |
| [1400, 1600) | +0.00001 [−0.00022, +0.00026] | +0.00020 [−0.00046, +0.00090] | −0.00002 [−0.00094, +0.00080] | −0.00170 [−0.00402, +0.00093] |
| [1600, 1800) | −0.00005 [−0.00029, +0.00020] | −0.00009 [−0.00081, +0.00065] | −0.00010 [−0.00108, +0.00085] | +0.00080 [−0.00231, +0.00433] |
| [1800, 2000) | +0.00040 [+0.00015, +0.00068] | +0.00096 [+0.00024, +0.00174] | −0.00096 [−0.00199, +0.00000] | −0.00379 [−0.00774, +0.00023] |
| [2000, 2200) | +0.00010 [−0.00024, +0.00043] | +0.00040 [−0.00054, +0.00137] | −0.00062 [−0.00212, +0.00084] | −0.00376 [−0.00974, +0.00292] |
| ≥2200 | −0.00012 [−0.00059, +0.00027] | −0.00064 [−0.00202, +0.00063] | +0.00120 [−0.00147, +0.00377] | +0.00185 [−0.00558, +0.01040] |

Decile differences are in percentage points (pp).

| Rating | Safest 10% (pp) | Riskiest 10% (pp) |
|---|---:|---:|
| Below 1000 | +0.00 [−0.65, +0.74] | +0.38 [−1.32, +1.41] |
| [1000, 1200) | −0.29 [−0.66, +0.09] | −0.29 [−1.27, +0.67] |
| [1200, 1400) | +0.00 [−0.22, +0.22] | −0.15 [−1.16, +0.94] |
| [1400, 1600) | −0.11 [−0.50, +0.28] | +0.39 [−0.33, +1.20] |
| [1600, 1800) | +0.00 [−0.18, +0.18] | +0.36 [−0.66, +1.27] |
| [1800, 2000) | −0.07 [−0.28, +0.42] | −0.50 [−1.36, +0.49] |
| [2000, 2200) | −0.12 [−0.49, +0.00] | +0.59 [−1.06, +1.54] |
| ≥2200 | −0.28 [−0.71, +0.00] | +0.00 [−1.83, +1.14] |

</details>

<details>
<summary>G-slim − G-lite by rating band with paired 95% intervals</summary>

| Rating | Brier ↓ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ |
|---|---:|---:|---:|---:|
| Below 1000 | +0.00080 [+0.00018, +0.00139] | +0.00275 [+0.00078, +0.00456] | −0.00291 [−0.00462, −0.00116] | −0.00017 [−0.00425, +0.00380] |
| [1000, 1200) | +0.00095 [+0.00049, +0.00145] | +0.00367 [+0.00220, +0.00528] | −0.00444 [−0.00626, −0.00274] | −0.00301 [−0.00680, +0.00055] |
| [1200, 1400) | +0.00083 [+0.00047, +0.00121] | +0.00340 [+0.00216, +0.00460] | −0.00336 [−0.00486, −0.00192] | −0.00890 [−0.01183, −0.00550] |
| [1400, 1600) | +0.00086 [+0.00053, +0.00114] | +0.00374 [+0.00252, +0.00488] | −0.00516 [−0.00670, −0.00349] | −0.00406 [−0.00736, −0.00108] |
| [1600, 1800) | +0.00065 [+0.00031, +0.00098] | +0.00340 [+0.00212, +0.00464] | −0.00501 [−0.00688, −0.00306] | −0.00443 [−0.00818, −0.00056] |
| [1800, 2000) | +0.00027 [−0.00009, +0.00065] | +0.00199 [+0.00072, +0.00330] | −0.00326 [−0.00522, −0.00128] | −0.00008 [−0.00563, +0.00506] |
| [2000, 2200) | +0.00040 [−0.00004, +0.00084] | +0.00227 [+0.00046, +0.00400] | −0.00427 [−0.00754, −0.00078] | +0.00111 [−0.00635, +0.00774] |
| ≥2200 | +0.00035 [−0.00017, +0.00088] | +0.00266 [+0.00065, +0.00483] | −0.00699 [−0.01184, −0.00268] | −0.00433 [−0.01417, +0.00589] |

Decile differences are in percentage points (pp).

| Rating | Safest 10% (pp) | Riskiest 10% (pp) |
|---|---:|---:|
| Below 1000 | +0.50 [−0.49, +1.36] | +0.12 [−1.38, +1.70] |
| [1000, 1200) | +0.19 [−0.50, +0.72] | +0.48 [−0.68, +1.23] |
| [1200, 1400) | +0.58 [+0.00, +1.25] | +0.66 [−0.45, +1.51] |
| [1400, 1600) | +0.45 [−0.00, +1.04] | −1.24 [−2.05, −0.33] |
| [1600, 1800) | +0.48 [−0.12, +0.99] | −0.30 [−1.34, +0.42] |
| [1800, 2000) | +0.50 [−0.14, +1.06] | +0.29 [−0.94, +1.12] |
| [2000, 2200) | +0.24 [−0.23, +0.82] | +0.00 [−1.15, +1.36] |
| ≥2200 | +0.41 [−0.14, +1.09] | −0.55 [−1.58, +1.52] |

</details>

### What the eight-move cap leaves out

Unscored probability is one minus the summed Maia probability of the moves searched. Each percentage in the last three columns counts positions **strictly above** the indicated threshold. The shortlist reached 95% coverage in 3,229 of 8,003 positions below 1,000 (40.35%) and 6,135 of 7,253 at 2,200 and above (84.59%).

| Mover rating | Positions | Mean unscored | Over 5% | Over 10% | Over 20% |
|---|---:|---:|---:|---:|---:|
| Below 1000 | 8,003 | 9.23% | 59.65% | 35.89% | 9.11% |
| [1000, 1200) | 10,526 | 7.09% | 46.61% | 22.34% | 3.81% |
| [1200, 1400) | 13,710 | 6.37% | 40.72% | 17.69% | 2.48% |
| [1400, 1600) | 17,774 | 5.90% | 35.76% | 14.85% | 2.06% |
| [1600, 1800) | 16,737 | 5.36% | 30.94% | 11.38% | 1.25% |
| [1800, 2000) | 13,986 | 4.88% | 25.09% | 8.21% | 0.84% |
| [2000, 2200) | 8,446 | 4.56% | 20.33% | 6.81% | 0.53% |
| ≥2200 | 7,253 | 4.14% | 15.41% | 4.69% | 0.32% |

**G’s gain did not clearly shrink below 1,200.** ROC AUC rose by 0.08483 below 1,200 and 0.08306 at 1,200 and above. The difference in gains was **+0.00177 [−0.00592, +0.00939]**. The eight-move cap stays in place. These results give no clear reason for a 16-move trial.

<details>
<summary>G’s gain over F below and above 1,200 with paired 95% intervals</summary>

Positive values in this table favor G. The comparison subtracts G from F for Brier and log loss, and F from G for ROC AUC and average precision. Each draw includes whole games, even when the two players fall on opposite sides of 1,200. The last row subtracts the higher group’s gain from the lower group’s gain within each draw.

| Mover rating | ROC AUC | Brier | Log loss | Average precision |
|---|---:|---:|---:|---:|
| Below 1200 | +0.08483 [+0.07801, +0.09153] | +0.02706 [+0.02477, +0.02936] | +0.06874 [+0.06293, +0.07449] | +0.16051 [+0.14681, +0.17482] |
| At least 1200 | +0.08306 [+0.07959, +0.08677] | +0.01788 [+0.01699, +0.01873] | +0.05407 [+0.05162, +0.05645] | +0.16170 [+0.15310, +0.17049] |
| Lower − higher | +0.00177 [−0.00592, +0.00939] | +0.00918 [+0.00676, +0.01161] | +0.01467 [+0.00838, +0.02105] | −0.00118 [−0.01771, +0.01417] |

</details>

**Adding unscored probability to G did not establish a gain.** The ROC AUC change was **+0.00013 [−0.00017, +0.00041]**. All four paired score intervals included zero. G-slim therefore omits this feature.

<details>
<summary>Extra feature test on the same October split with 95% intervals</summary>

| Metric | G | G + unscored | Paired difference |
|---|---:|---:|---:|
| Brier | 0.11234 [0.11078, 0.11384] | 0.11233 [0.11076, 0.11384] | −0.00001 [−0.00008, +0.00006] |
| Log loss | 0.35731 [0.35300, 0.36161] | 0.35717 [0.35286, 0.36140] | −0.00014 [−0.00036, +0.00010] |
| ROC AUC | 0.83909 [0.83590, 0.84238] | 0.83922 [0.83619, 0.84242] | +0.00013 [−0.00017, +0.00041] |
| Average precision | 0.56009 [0.55169, 0.56845] | 0.56087 [0.55254, 0.56918] | +0.00078 [−0.00001, +0.00155] |
| Safest 10% (pp) | 0.902 [0.714, 1.080] | 0.861 [0.675, 1.058] | −0.041 [−0.124, +0.062] |
| Riskiest 10% (pp) | 64.866 [63.796, 65.857] | 64.866 [63.733, 65.827] | +0.000 [−0.290, +0.228] |

</details>

### Calibration across the full range

Each model groups positions by its own forecasts in 20 equal-width bins. Expected calibration error (ECE) is the mean absolute gap between each bin’s mean forecast and its observed mistake rate, weighted by bin size. The table gives errors in **percentage points**. The last column shows the paired change and 95% interval.

| Group | Measure | G-lite | G-slim | G-slim − G-lite |
|---|---:|---:|---:|---:|
| All positions | ECE | 0.462 | 0.332 | −0.130 [−0.279, +0.067] |
| All positions | Absolute error below 5% | 0.268 | 0.129 | −0.139 [−0.232, −0.035] |
| Below 1200 | ECE | 0.991 | 1.348 | +0.356 [−0.263, +0.674] |
| Below 1200 | Absolute error below 5% | 0.514 | 0.352 | −0.162 [−0.466, +0.181] |

**Forecasts below 5%.** G-slim slightly overpredicted risk overall and underpredicted it for players below 1,200. Each cell shows mean forecast → observed mistake rate (position count).

| Mover rating | G | G-lite | G-slim |
|---|---:|---:|---:|
| All positions | 2.41% → 2.17% (31,439) | 2.39% → 2.13% (31,420) | 2.46% → 2.33% (30,882) |
| Below 1200 | 2.66% → 3.19% (3,858) | 2.64% → 3.16% (3,832) | 2.77% → 3.12% (3,689) |

<details>
<summary>All positions · Full-range calibration in 5-point bins</summary>

Mean forecast → observed mistake rate (position count). Bins include the lower edge and exclude the upper edge, except the last bin includes 100%. A dash marks an empty bin. High-end bins with few observations are noisy.

| Forecast | G | G-lite | G-slim |
|---|---:|---:|---:|
| 0%–5% | 2.41% → 2.17% (31,439) | 2.39% → 2.13% (31,420) | 2.46% → 2.33% (30,882) |
| 5%–10% | 7.37% → 7.39% (14,917) | 7.37% → 7.34% (14,651) | 7.37% → 7.53% (14,344) |
| 10%–15% | 12.38% → 12.68% (10,179) | 12.36% → 12.73% (10,381) | 12.39% → 12.38% (11,585) |
| 15%–20% | 17.39% → 17.58% (7,786) | 17.38% → 17.67% (7,942) | 17.26% → 17.63% (7,710) |
| 20%–25% | 22.40% → 23.54% (5,897) | 22.38% → 23.80% (5,663) | 22.39% → 22.64% (5,456) |
| 25%–30% | 27.43% → 28.19% (4,481) | 27.45% → 27.41% (4,600) | 27.49% → 27.81% (4,840) |
| 30%–35% | 32.43% → 33.01% (3,660) | 32.46% → 33.21% (3,625) | 32.47% → 33.35% (3,727) |
| 35%–40% | 37.46% → 37.48% (3,130) | 37.42% → 36.83% (3,188) | 37.42% → 36.35% (3,279) |
| 40%–45% | 42.43% → 40.50% (2,812) | 42.43% → 40.59% (2,801) | 42.43% → 41.86% (2,726) |
| 45%–50% | 47.41% → 45.48% (2,368) | 47.43% → 47.08% (2,428) | 47.42% → 47.46% (2,379) |
| 50%–55% | 52.46% → 52.43% (2,058) | 52.45% → 51.02% (1,970) | 52.44% → 51.11% (2,019) |
| 55%–60% | 57.44% → 57.60% (1,823) | 57.52% → 57.95% (1,867) | 57.47% → 57.26% (1,804) |
| 60%–65% | 62.42% → 63.01% (1,787) | 62.48% → 62.37% (1,807) | 62.47% → 63.43% (1,679) |
| 65%–70% | 67.43% → 67.81% (1,482) | 67.39% → 67.72% (1,490) | 67.37% → 67.94% (1,444) |
| 70%–75% | 72.38% → 74.68% (1,157) | 72.37% → 75.04% (1,142) | 72.34% → 76.11% (1,084) |
| 75%–80% | 77.33% → 80.55% (843) | 77.35% → 79.98% (819) | 77.33% → 79.26% (781) |
| 80%–85% | 82.35% → 83.33% (474) | 82.17% → 83.91% (460) | 82.15% → 81.89% (497) |
| 85%–90% | 86.75% → 87.77% (139) | 86.83% → 88.17% (169) | 87.09% → 85.96% (171) |
| 90%–95% | 90.62% → 100.00% (3) | 91.16% → 83.33% (12) | 91.24% → 92.86% (28) |
| 95%–100% | — | — | — |

</details>

<details>
<summary>Below 1200 · Full-range calibration in 5-point bins</summary>

Mean forecast → observed mistake rate (position count). Bins include the lower edge and exclude the upper edge, except the last bin includes 100%. A dash marks an empty bin. High-end bins with few observations are noisy.

| Forecast | G | G-lite | G-slim |
|---|---:|---:|---:|
| 0%–5% | 2.66% → 3.19% (3,858) | 2.64% → 3.16% (3,832) | 2.77% → 3.12% (3,689) |
| 5%–10% | 7.39% → 7.56% (2,355) | 7.41% → 7.75% (2,323) | 7.37% → 8.74% (2,230) |
| 10%–15% | 12.45% → 13.57% (1,820) | 12.47% → 12.77% (1,817) | 12.55% → 11.94% (1,994) |
| 15%–20% | 17.47% → 17.17% (1,561) | 17.48% → 18.12% (1,645) | 17.29% → 18.27% (1,697) |
| 20%–25% | 22.42% → 22.85% (1,339) | 22.40% → 22.66% (1,284) | 22.38% → 20.83% (1,253) |
| 25%–30% | 27.51% → 27.66% (1,063) | 27.48% → 27.20% (1,044) | 27.58% → 29.21% (1,147) |
| 30%–35% | 32.48% → 34.65% (889) | 32.44% → 33.62% (922) | 32.40% → 31.16% (889) |
| 35%–40% | 37.45% → 37.69% (788) | 37.46% → 36.31% (818) | 37.49% → 37.06% (877) |
| 40%–45% | 42.42% → 36.64% (756) | 42.46% → 36.92% (734) | 42.61% → 37.48% (715) |
| 45%–50% | 47.43% → 45.75% (671) | 47.56% → 48.29% (673) | 47.49% → 49.43% (696) |
| 50%–55% | 52.47% → 52.75% (654) | 52.52% → 50.73% (617) | 52.35% → 51.89% (636) |
| 55%–60% | 57.40% → 58.82% (544) | 57.47% → 57.26% (585) | 57.44% → 55.44% (561) |
| 60%–65% | 62.49% → 61.18% (541) | 62.61% → 62.16% (547) | 62.51% → 65.44% (489) |
| 65%–70% | 67.54% → 68.43% (548) | 67.51% → 67.16% (545) | 67.35% → 66.60% (521) |
| 70%–75% | 72.35% → 74.72% (447) | 72.38% → 75.45% (448) | 72.43% → 74.35% (425) |
| 75%–80% | 77.38% → 81.69% (366) | 77.33% → 83.97% (343) | 77.26% → 83.05% (348) |
| 80%–85% | 82.38% → 87.97% (241) | 82.21% → 87.39% (230) | 82.18% → 85.54% (242) |
| 85%–90% | 86.91% → 88.24% (85) | 86.95% → 89.38% (113) | 87.27% → 91.18% (102) |
| 90%–95% | 90.62% → 100.00% (3) | 91.36% → 88.89% (9) | 91.23% → 100.00% (18) |
| 95%–100% | — | — | — |

</details>

### Calibration near 30%

This separate check centers a bin at 30% and includes forecasts from 27.5% to below 32.5%. A always predicts 18.57%, outside this range.

| Model | Positions | Mean forecast | Observed rate |
|---|---:|---:|---:|
| B | 4,319 | 30.5% | 30.7% |
| C | 4,844 | 29.3% | 29.4% |
| C+ | 12,049 | 29.8% | 29.4% |
| D | 10,346 | 29.9% | 29.8% |
| E | 9,594 | 29.9% | 30.8% |
| F | 7,616 | 29.9% | 30.7% |
| G | 4,094 | 29.9% | 29.7% |
| G-lite | 4,075 | 29.9% | 29.2% |
| G-slim | 4,268 | 29.8% | 29.8% |

<details>
<summary>Calibration near 30% by rating band</summary>

Mean forecast → observed rate with position count in parentheses.

| Mover rating | D | E | F | G | G-lite | G-slim |
|---|---:|---:|---:|---:|---:|---:|
| Below 1000 | 30.0% → 30.6% (988) | 30.1% → 30.2% (1,075) | 29.9% → 30.4% (708) | 29.8% → 30.7% (473) | 29.8% → 30.1% (469) | 29.8% → 32.7% (468) |
| [1000, 1200) | 30.0% → 30.1% (1,737) | 30.0% → 31.3% (1,612) | 30.0% → 28.8% (1,146) | 29.9% → 31.9% (518) | 30.0% → 30.4% (527) | 29.7% → 29.7% (602) |
| [1200, 1400) | 30.0% → 30.8% (2,079) | 29.9% → 29.7% (1,801) | 29.9% → 31.0% (1,288) | 29.9% → 27.6% (684) | 29.8% → 29.1% (687) | 29.7% → 29.6% (736) |
| [1400, 1600) | 29.9% → 29.4% (2,486) | 29.8% → 31.0% (2,033) | 29.9% → 30.8% (1,629) | 29.9% → 29.0% (854) | 29.8% → 28.4% (816) | 29.7% → 28.0% (825) |
| [1600, 1800) | 29.7% → 29.3% (1,677) | 29.8% → 31.3% (1,586) | 29.9% → 30.6% (1,309) | 29.9% → 30.9% (602) | 29.9% → 28.6% (630) | 29.9% → 29.5% (643) |
| [1800, 2000) | 29.6% → 29.2% (934) | 29.7% → 31.6% (996) | 29.9% → 33.4% (877) | 29.8% → 30.0% (473) | 29.8% → 29.7% (454) | 29.9% → 29.3% (460) |
| [2000, 2200) | 29.6% → 28.0% (314) | 29.6% → 29.5% (359) | 29.7% → 29.1% (467) | 29.9% → 27.6% (268) | 29.9% → 30.0% (273) | 29.9% → 30.8% (276) |
| ≥2200 | 29.6% → 28.2% (131) | 29.4% → 31.1% (132) | 29.6% → 31.2% (192) | 30.1% → 30.6% (222) | 29.8% → 27.9% (219) | 30.1% → 31.8% (258) |

</details>

### Mistake rates by share of starting time left

The share is the mover’s previous clock reading divided by the initial seconds. Increments can push it above 100%. These unadjusted rates do not fall steadily as the share increases. Each band includes its lower bound and excludes its upper bound.

| Time left | Positions | Mistakes | Observed rate |
|---|---:|---:|---:|
| Below 5% | 940 | 197 | 20.96% |
| [5%, 10%) | 1,257 | 259 | 20.60% |
| [10%, 25%) | 3,225 | 640 | 19.84% |
| [25%, 50%) | 8,657 | 1,720 | 19.87% |
| [50%, 75%) | 17,015 | 3,615 | 21.25% |
| [75%, 100%) | 57,913 | 10,616 | 18.33% |
| ≥100% | 7,428 | 967 | 13.02% |

### Mistake rates by rating and time left

The observed mistake rate fell from 30.3% below 1,000 rating to 10.7% at 2,200 and above. Clock bands showed a less consistent pattern. These are unadjusted rates across validation positions.

<details>
<summary>Validation counts and rates by band</summary>

Each interval includes its lower bound and excludes its upper bound.

| Mover rating | Positions | Mistake rate |
|---|---:|---:|
| Below 1000 | 8,003 | 30.3% |
| [1000, 1200) | 10,526 | 23.5% |
| [1200, 1400) | 13,710 | 20.9% |
| [1400, 1600) | 17,774 | 19.2% |
| [1600, 1800) | 16,737 | 17.0% |
| [1800, 2000) | 13,986 | 15.2% |
| [2000, 2200) | 8,446 | 12.9% |
| At least 2200 | 7,253 | 10.7% |

| Seconds left | Positions | Mistake rate |
|---|---:|---:|
| Below 10 | 734 | 20.8% |
| [10, 30) | 1,957 | 20.8% |
| [30, 60) | 2,787 | 19.9% |
| [60, 120) | 8,470 | 20.7% |
| [120, 300) | 45,193 | 17.5% |
| [300, 600) | 32,157 | 19.7% |
| At least 600 | 5,137 | 17.6% |

</details>

## Maia and Stockfish on a fixed October sample

<details>
<summary>Earlier 30,000 training and 10,000 validation positions</summary>

**Adding mistake chance to F raised ROC AUC from 0.7518 to 0.8307.** In the 1,000 positions each model ranked riskiest, the combined model found 618 mistakes compared with 430 for F. The paired interval for the safest group includes zero.

- Training had 30,000 positions from 3,078 games with mistakes on 18.49% of positions.
- Validation had 10,000 positions from 1,026 games with mistakes on 18.70% of positions.

Both boosters were refit from scratch on the same 30,000 positions. All three estimates were scored against the original October labels on the same 10,000 validation positions. Each 10% group contains 1,000 positions, with ties broken by seeded sample order.

| Model | Brier ↓ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ | Safest 10% | Riskiest 10% |
|---|---:|---:|---:|---:|---:|---:|
| Mistake chance | 0.1218 | 0.9500 | 0.8134 | 0.5085 | 4.40% | 61.60% |
| F | 0.1343 | 0.4196 | 0.7518 | 0.3767 | 1.60% | 43.00% |
| F + chance | 0.1153 | 0.3658 | 0.8307 | 0.5380 | 1.10% | 61.80% |

Mistake chance alone ranked positions well, but its extreme forecasts hurt log loss. It predicted zero on 4,063 positions that included 165 mistakes, and one on 31 positions that included nine moves below the mistake threshold. The safest 1,000 for this estimate are a seeded subset of the 4,063 tied at zero. Log loss clips probabilities only at machine precision.

### Paired differences on the sample

Each estimate includes a 95% interval from the same 1,000 whole-game bootstrap draws. Each draw ranks positions again for each model. The last two rows give differences in percentage points (pp). A lower observed rate is better in the safest group, and a higher one is better in the riskiest group.

| Metric | F + chance − F | F − Mistake chance | F + chance − Mistake chance |
|---|---:|---:|---:|
| Brier ↓ | −0.01898 [−0.02191, −0.01634] | +0.01250 [+0.00892, +0.01661] | −0.00648 [−0.00813, −0.00471] |
| Log loss ↓ | −0.05376 [−0.06133, −0.04690] | −0.53039 [−0.62141, −0.44162] | −0.58415 [−0.67501, −0.49968] |
| ROC AUC ↑ | +0.07888 [+0.06916, +0.08859] | −0.06163 [−0.07504, −0.04866] | +0.01725 [+0.01185, +0.02266] |
| Average precision ↑ | +0.16129 [+0.14044, +0.18312] | −0.13181 [−0.15677, −0.10721] | +0.02949 [+0.01710, +0.04144] |
| Safest 10% (pp) | −0.50 [−1.10, +0.10] | −2.80 [−4.11, −1.30] | −3.30 [−4.51, −1.90] |
| Riskiest 10% (pp) | +18.80 [+15.34, +22.20] | −18.60 [−22.20, −14.61] | +0.20 [−1.71, +2.30] |

<details>
<summary>95% intervals for individual estimates</summary>

| Metric | Mistake chance | F | F + chance |
|---|---:|---:|---:|
| Brier ↓ | 0.1218 [0.1165, 0.1266] | 0.1343 [0.1294, 0.1394] | 0.1153 [0.1106, 0.1199] |
| Log loss ↓ | 0.9500 [0.8589, 1.0466] | 0.4196 [0.4070, 0.4328] | 0.3658 [0.3526, 0.3785] |
| ROC AUC ↑ | 0.8134 [0.8024, 0.8244] | 0.7518 [0.7388, 0.7636] | 0.8307 [0.8201, 0.8408] |
| Average precision ↑ | 0.5085 [0.4824, 0.5336] | 0.3767 [0.3526, 0.4001] | 0.5380 [0.5099, 0.5646] |
| Safest 10% (%) | 4.40 [3.02, 5.61] | 1.60 [0.80, 2.42] | 1.10 [0.50, 1.90] |
| Riskiest 10% (%) | 61.60 [58.17, 64.80] | 43.00 [39.66, 46.50] | 61.80 [58.32, 65.40] |

</details>

<details>
<summary>How mistake chance works and how long it took</summary>

1. Within each existing October split, shuffle games with seed 42. Accept a permutation when a prefix of complete games supplies the exact target. The sample retains every previously sampled position from each chosen game. No labels enter selection.
2. Starting with Maia’s most likely legal move, keep moves until their probabilities sum to at least 95% or eight moves have been selected. Across 40,000 positions the mean was **5.78 moves** covering **94.15%**. In **34.25%** of positions, eight moves covered less than 95%.
3. Run Stockfish 19 on the pre-move FEN with **5,000 nodes per search**. The unrestricted search supplies the best move and its score. Reuse that score if the move is shortlisted. Search each other candidate separately from the same FEN with only that move allowed at the root. Six single-threaded workers clear search state before every search.
4. Convert scores to the mover’s win chance with the same formula as the labels. Sum the Maia probabilities of candidates that lose at least 10 percentage points and divide by the total shortlisted probability. The standalone estimate has no calibration step. F + chance adds this one value to F. The played move never enters this calculation.

A limited search can misjudge moves, and a forced search can even score above the unrestricted search. The estimate conditions on the moves covered, so it ignores any risk in the omitted probability mass.

The first 200 Stockfish evaluations took **4.37 s**, projecting **14 min 35 s** for 40,000. Actual Stockfish time including the benchmark was **10 min 26 s**. Preparing Maia’s shortlists took another **23.52 s**. An independent replay of 307 searches from 50 positions reproduced every best move and score.

</details>

</details>

## Pilot

<details>
<summary>Earlier October pilot results · 400 games</summary>

The pilot games are included in the full run. Their training and validation assignments stayed fixed.

The pilot sampled 3,888 positions from the original 400 October 2026 games. The split assigned 317 games to training (3,086 positions, 19.31% mistakes) and 83 to validation (802 positions, 21.07% mistakes). These are validation scores for comparing features.

| Model | Brier ↓ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ |
|---|---:|---:|---:|---:|
| A · Training mean | 0.1666 | 0.5159 | 0.5000 | 0.2107 |
| B · Smoothed bands | **0.1648** | 0.5110 | 0.5658 | 0.2537 |
| C · Logistic regression | 0.1650 | **0.5100** | 0.5726 | 0.2438 |
| C+ · Boosting with win chance | 0.1682 | 0.5468 | 0.6573 | **0.3187** |
| D · Boosting with board features | 0.1699 | 0.5405 | **0.6639** | 0.3162 |

### What do the extra board features add?

C+ and D share the same gradient boosting settings. The comparison subtracted C+ from D in each of 1,000 bootstrap draws. Each draw sampled **whole October validation games** with replacement and kept the fitted models fixed. All four 95% percentile intervals include zero.

| Metric | D − C+ | Paired 95% interval | Favors D when |
|---|---:|---:|---|
| Brier | +0.00172 | [−0.00692, +0.00984] | Negative |
| Log loss | −0.00631 | [−0.03105, +0.01908] | Negative |
| ROC AUC | +0.00659 | [−0.02549, +0.03717] | Positive |
| Average precision | −0.00247 | [−0.04744, +0.04036] | Positive |

<details>
<summary>95% intervals for each model</summary>

| Model | Brier | Log loss | ROC AUC | Average precision |
|---|---:|---:|---:|---:|
| A | [0.1453, 0.1884] | [0.4663, 0.5667] | [0.5000, 0.5000] | [0.1760, 0.2462] |
| B | [0.1445, 0.1865] | [0.4640, 0.5628] | [0.5186, 0.6115] | [0.2124, 0.3029] |
| C | [0.1443, 0.1871] | [0.4612, 0.5623] | [0.5200, 0.6237] | [0.2073, 0.2951] |
| C+ | [0.1455, 0.1898] | [0.4754, 0.6157] | [0.6142, 0.7031] | [0.2678, 0.3891] |
| D | [0.1465, 0.1928] | [0.4681, 0.6084] | [0.6208, 0.7068] | [0.2634, 0.3862] |

</details>

**Calibration near 30%.** C+ averaged 29.9% predicted against 30.0% observed across 40 validation positions. D averaged 29.8% predicted against 38.1% observed across 42 positions. Both bins cover predictions from 27.5% to below 32.5%.

</details>

## Reproduce the October results

Use Python 3.12, [uv](https://docs.astral.sh/uv/) and local Stockfish 19. Put `stockfish` on your PATH or set `experiment.engine` in [config.toml](../config.toml). This run used Python 3.12.16, [pinned packages](../requirements.txt) and seed 42.

```sh
uv venv --python 3.12
uv pip sync requirements.txt
source .venv/bin/activate
OMP_NUM_THREADS=1 python -m pytest -q

# Prepare the October split and verify Maia on this machine.
python -m murphy.reproduce
python -m murphy.policy benchmark
python -m murphy.policy compute

# Recreate the original sample before starting the full search.
python -m murphy.sample_cache benchmark
python -m murphy.sample_cache compute

# Score the remaining positions and compare on October only.
python -m murphy.chance
python -m murphy.reproduce --reuse --through G-slim
```

**Order matters for reproducing the original inputs.** Use a fresh workspace and finish both `sample_cache` steps before the first `murphy.chance` run. The [earlier sample](#maia-and-stockfish-on-a-fixed-october-sample) contains 30,000 training and 10,000 validation positions from complete games. The benchmark generates shortlists and scores the first 200 positions. The compute step handles the remaining 39,800. The full search reuses those 40,000 results when the inputs, settings and Stockfish binary match. Starting the full search first would group Maia inputs into different batches, which can slightly change floating-point probabilities. Hardware can also affect the last digits.

**Resume a stopped search** by repeating `python -m murphy.chance`. It verifies the cached Maia inputs and checks for existing work under `data/full/chance/`. Completed search batches of up to 500 positions are written atomically. The cache key includes the ordered pre-move inputs, policy settings, Stockfish binary hash and scoring settings. An assembled array is available only after checking alignment, coverage and the normalized risk for every row.

The full run reused 40,000 verified positions from the earlier experiment. Checking Maia’s shortlists for all 487,393 took **4 min 7 s**. Stockfish searched the other 447,393 in **1 h 55 min 15 s**. The coverage comparison and G-slim needed no new searches.

The original run wrote tables, plots and ten linked examples in `reports/full/validation/summary.md`. It also produced `metrics.csv`, `rating_metrics.csv`, `risk.csv`, `decile_intervals.csv`, `range_calibration.csv`, `calibration_error.csv` and the paired coverage analysis in `coverage/summary.md`. Git ignores `reports/`, `data/` and `.cache/`.

For an independent reproduction of the [November results](november-2026.md), `python -m murphy.reproduce --final` uses the frozen file. The original test ran once. A reproduction on the same games cannot serve as a fresh holdout.

Commit `7727967` retains the original scripts and instructions for the sample comparison, coverage analysis, interaction tests and pilot. The current `sample_cache` commands preserve the intermediate searches needed for the full run.

The universal lock targets Python 3.12 on Apple Silicon macOS and x86-64 Ubuntu with NVIDIA. The Ubuntu environment needs a compatible host driver. Regenerate it with `uv pip compile --universal --python-version 3.12 requirements.in -o requirements.txt`.

### Models and inputs

- **A** predicts the training mistake rate. **B** smooths each rating and time band toward A using `(mistakes + 20 × A) / (positions + 20)`. Unseen pairs get A.
- **C** fits logistic regression on mover rating, seconds left, increment and move number. **C+** uses gradient boosting on those four inputs plus pre-move win chance. **D** adds legal move count, material advantage and check status.
- **E** adds starting seconds, the opponent’s previous clock and rating, and two [static exchange evaluations](../murphy/exchange.py). These measure the best net capture gain available now to the mover and after a hypothetical pass to the opponent. Either side may stop recapturing on the same square. The search accounts for pins, x-rays, en passant and capture promotions. It values pawns, knights, bishops, rooks and queens at 1, 3, 3, 5 and 9. A pass clears en passant rights and excludes king targets even when the mover is in check.
- **F** adds four summaries of Maia’s distribution over legal moves only. They are the highest probability, the gap to the runner-up, entropy in nats and the number of moves with probability at least 5%. C+ through G-slim share [identical boosting settings](../murphy/models.py) with 100 iterations and early stopping disabled.
- **G** adds mistake chance to F. Take the shortest prefix of Maia’s highest-probability legal moves covering at least 95%, capped at eight. Give Stockfish 5,000 nodes per search on the same pre-move FEN. Reuse the unrestricted best move’s score if shortlisted. For each other candidate, restrict the root to that move. A loss of at least 10 win-chance points counts as a mistake. Divide the total Maia probability of those mistakes by the probability searched.
- **G-lite** removes exactly four inputs from G, namely `time_left`, `initial_time`, `increment` and `opponent_time_left`. It keeps move number.
- **G-slim** uses mover rating, pre-move win chance, mistake chance and the four Maia summaries. Maia itself still receives both players’ ratings and the same board history. The model drops explicit material, exchange and legal move features, but computing its inputs still requires engine searches on new positions.

### Maia verification and timing

The [adapter](../murphy/policy.py) downloads the pinned [official Maia-3 source](https://github.com/CSSLab/maia3/tree/1e13597c42d4858b7cfd7cfdae01e297263364b2) (AGPL-3.0) and [5M checkpoint](https://huggingface.co/UofTCSSLab/Maia3-5M/tree/b6559de2398d7140b985f28fd2c19fb5e47ddabe) at runtime. It verifies both SHA-256 hashes from [config.toml](../config.toml) before loading them, including cached copies. Upstream code and weights stay out of Git. Murphy uses Maia for inference only.

The adapter supplies the actual mover and opponent ratings and eight boards, oldest first. Each board uses the side to move’s perspective, flipping ranks for Black. Twelve piece planes per board and a zero ponder flag give 97 values per square. Only legal moves enter the softmax.

On 200 seeded October positions, the Apple GPU and the official CPU engine agreed on every legal move set and **200/200 top moves**. The largest absolute probability difference was **3.6443 × 10⁻⁶**, below the 0.0001 tolerance. After warm-up, 1,000 positions took **0.59 s**, projecting **4 min 47 s** for all 487,393. The full pass took **3 min 57 s**. The cache stores the four summaries in resumable chunks keyed by ordered pre-move inputs, policy settings and adapter code.

### Data and leakage checks

- The [reader](../murphy/source.py) streams and decompresses bounded ranges of the [Lichess standard rated archives](https://database.lichess.org/standard/) under [CC0](https://database.lichess.org/). It checks for `%eval` and `%clk` before parsing, skips BOT players and keeps [blitz and rapid](https://lichess.org/faq#time-controls). This extraction scanned 672,845 games and read 207.63 MiB in 3 min 5 s. The reader discards usernames and raw games. Public game links can identify players.
- The [extractor](../murphy/positions.py) skips the first ten plies and requires multiple legal moves, pre-move win chance of 10–90%, adjacent evaluations and the mover’s previous clock. It samples up to ten positions uniformly per game without rebalancing. A fixed hash of the seed and game ID assigns whole games to training or validation.
- Win chance is `100 / (1 + exp(-0.00368208 × cp))` with centipawns clamped to ±1,000 from the mover’s perspective. Mate maps to 0 or 100. Only the label uses the post-move evaluation. Each player’s time comes from their own previous move. Missing opponent clocks stay null.
- `history_fen` is the full position seven plies earlier, or the starting position for shorter histories. Replaying the last seven UCI moves from `last_8_moves` must reproduce `fen`. Short histories repeat the earliest board on the left. `move_played` stays in the raw Parquet for auditing. It never enters feature generation, Maia, model fitting, scoring or reports.

## Limits

Analyzed games are not a random sample. Streaming from the beginning covers only the first days of the month. All 50,000 games here were played on October 1, 2026 (UTC). The position cap reduces the weight of long games. The intervals measure variation across validation games for fixed fitted models. Repeated feature selection on this split can make the scores optimistic.

The local input makes scoring Chess.com positions possible. These results measure performance on analyzed Lichess games only. The labels and the 10–90% eligibility filter still use Lichess evaluations.
