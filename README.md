# blunder-predictor

How likely is a rated blitz or rapid player to make a mistake on the next move? A **mistake** costs the mover at least 10 percentage points of win chance. A **blunder** costs at least 20 and also counts as a mistake.

[Full October results](#october-2026-validation) · [By rating](#risk-within-each-rating-band) · [Maia and Stockfish](#maia-and-stockfish-on-a-fixed-october-sample) · [Reproduce](#reproduce-the-october-results)

## October 2026 validation

**F led the full October comparison on all four metrics.** When F ranked a position in its riskiest 10%, the player made a mistake **47.12%** of the time. In the safest 10%, the rate was **1.39%**. Across all validation positions it was **18.68%**.

We re-extracted **487,393 positions from 50,000 October games**. The sampled positions, row order, labels and game assignments matched the previous run exactly. Replaying each history reproduced all six fields of the saved FEN in every position. A through D kept the same settings and reproduced all previous scores and intervals. November remains reserved for final evaluation.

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
| F · E with Maia-3 5M | **0.1320** | **0.4142** | **0.7589** | **0.4009** |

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

</details>

### What did each step add?

E raised ROC AUC by **0.01325** over D. The four Maia features in F added another **0.02913**. Both steps improved every metric, and all eight paired 95% intervals exclude zero. Each comparison measures the added features together.

| Metric | D − C+ | E − D | F − E |
|---|---:|---:|---:|
| Brier ↓ | −0.00279 [−0.00305, −0.00252] | −0.00179 [−0.00202, −0.00155] | −0.00466 [−0.00506, −0.00428] |
| Log loss ↓ | −0.00892 [−0.00972, −0.00807] | −0.00563 [−0.00630, −0.00497] | −0.01515 [−0.01627, −0.01403] |
| ROC AUC ↑ | +0.02213 [+0.02000, +0.02418] | +0.01325 [+0.01172, +0.01492] | +0.02913 [+0.02697, +0.03148] |
| Average precision ↑ | +0.02720 [+0.02327, +0.03119] | +0.01548 [+0.01234, +0.01850] | +0.03958 [+0.03533, +0.04419] |

Each cell gives the change and its 95% interval. Negative changes improve Brier and log loss. Positive changes improve ROC AUC and average precision. We resampled whole validation games with replacement 1,000 times, keeping the models fixed. Each draw used the same games for every model. We subtracted scores within each draw and took the 2.5th and 97.5th percentiles.

### Mistake rates in the safest and riskiest 10%

Each model ranks the same 96,435 positions by predicted risk. Each group contains 9,643 positions, rounding down to the nearest whole position. Ties follow row order.

| Model | Safest 10% | Riskiest 10% |
|---|---:|---:|
| D | 2.37% (229 mistakes) | 40.61% (3,916 mistakes) |
| E | 2.29% (221 mistakes) | 42.36% (4,085 mistakes) |
| F | 1.39% (134 mistakes) | 47.12% (4,544 mistakes) |

### Risk within each rating band

Each model ranked positions separately **within each mover rating band**. In all eight bands, F had the highest ROC AUC, the lowest observed mistake rate in the safest 10% and the highest rate in the riskiest 10%.

**ROC AUC** uses every validation position in each band.

| Mover rating | Positions | D | E | F |
|---|---:|---:|---:|---:|
| Below 1000 | 8,003 | 0.6862 | 0.7027 | 0.7372 |
| [1000, 1200) | 10,526 | 0.6792 | 0.6980 | 0.7348 |
| [1200, 1400) | 13,710 | 0.6971 | 0.7119 | 0.7398 |
| [1400, 1600) | 17,774 | 0.6934 | 0.7124 | 0.7453 |
| [1600, 1800) | 16,737 | 0.7011 | 0.7116 | 0.7442 |
| [1800, 2000) | 13,986 | 0.7144 | 0.7288 | 0.7621 |
| [2000, 2200) | 8,446 | 0.7166 | 0.7272 | 0.7612 |
| ≥2200 | 7,253 | 0.7262 | 0.7360 | 0.7617 |

**Observed mistake rates** run from the safest 10% on the left to the riskiest 10% on the right. Group sizes round down within each band. Ties follow the original row order.

| Mover rating | Positions per group | D | E | F |
|---|---:|---:|---:|---:|
| Below 1000 | 800 | 5.88% → 53.25% | 5.25% → 57.00% | 4.38% → 60.88% |
| [1000, 1200) | 1,052 | 4.37% → 41.25% | 3.61% → 45.34% | 2.38% → 51.33% |
| [1200, 1400) | 1,371 | 3.36% → 39.46% | 3.21% → 42.16% | 1.82% → 46.97% |
| [1400, 1600) | 1,777 | 2.93% → 38.21% | 2.81% → 40.35% | 1.46% → 46.31% |
| [1600, 1800) | 1,673 | 2.51% → 34.07% | 2.45% → 35.39% | 1.79% → 41.66% |
| [1800, 2000) | 1,398 | 2.29% → 33.12% | 2.00% → 35.84% | 1.22% → 41.56% |
| [2000, 2200) | 844 | 1.18% → 28.44% | 1.30% → 31.52% | 1.07% → 34.95% |
| ≥2200 | 725 | 1.10% → 25.66% | 1.52% → 28.14% | 0.69% → 30.21% |

### Calibration near 30%

For forecasts from 27.5% to below 32.5%, F predicted 29.9% on average and players made mistakes 30.7% of the time. A always predicted 18.57%, outside this range.

<details>
<summary>Calibration by model</summary>

| Model | Positions | Mean forecast | Observed rate |
|---|---:|---:|---:|
| B | 4,319 | 30.5% | 30.7% |
| C | 4,844 | 29.3% | 29.4% |
| C+ | 12,049 | 29.8% | 29.4% |
| D | 10,346 | 29.9% | 29.8% |
| E | 9,594 | 29.9% | 30.8% |
| F | 7,616 | 29.9% | 30.7% |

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

C+ and D share the same gradient boosting settings. We subtracted C+ from D within each of 1,000 bootstrap draws, resampling **whole October validation games** with replacement and keeping the fitted models fixed. All four 95% percentile intervals include zero.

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

From the project root, use Python 3.12 and [uv](https://docs.astral.sh/uv/). This run used Python 3.12.16, [pinned packages](requirements.txt) and [seed 42](config.toml).

```sh
uv venv --python 3.12
uv pip sync requirements.txt
source .venv/bin/activate
OMP_NUM_THREADS=1 python -m pytest -q -k 'not final'

# Stream October, run A through D, then add E on the same rows.
python -m blunder_predictor full
python -m blunder_predictor full --reuse --through E

# Check Maia against the official engine and time 1,000 positions first.
python -m blunder_predictor.policy benchmark
python -m blunder_predictor.policy compute
python -m blunder_predictor full --reuse --through F
```

The last command reproduces all seven models offline once the features are cached. Open `reports/full/validation/summary.md` for plots, tables and ten linked examples. The CSVs in the same directory include `metrics.csv`, `risk.csv`, `rating_risk.csv` and `time_share.csv`. Git ignores `reports/`, `data/` and `.cache/`.

### Run the Maia and Stockfish experiment

Run the October commands above first. Install Stockfish locally and place `stockfish` on your PATH or set `experiment.engine` in [config.toml](config.toml) to the executable path. This run used Stockfish 19.

```sh
python -m blunder_predictor.experiment benchmark
python -m blunder_predictor.experiment compute
python -m blunder_predictor.experiment report
```

The benchmark times the first 200 randomly ordered positions and prints the projected runtime. The second command resumes from cached batches under `data/full/experiment/`. It reuses the benchmark and verifies Maia’s regenerated summaries against the F cache. The third command reads the scores, refits the two boosters and writes `reports/full/experiment/summary.md` and CSV tables. The original validation report stays separate.

The universal lock targets Python 3.12 on Apple Silicon macOS and x86-64 Ubuntu with NVIDIA. The Ubuntu environment needs a compatible host driver. Regenerate the lock with `uv pip compile --universal --python-version 3.12 requirements.in -o requirements.txt`.

### Models and inputs

- **A** predicts the training mistake rate. **B** smooths each rating and time band toward A using `(mistakes + 20 × A) / (positions + 20)`. Unseen pairs get A.
- **C** fits logistic regression on mover rating, seconds left, increment and move number. **C+** uses gradient boosting on those four inputs plus pre-move win chance. **D** adds legal move count, material advantage and check status.
- **E** adds starting seconds, the opponent’s previous clock and rating, and two [static exchange evaluations](blunder_predictor/exchange.py). These measure the best net capture gain available now to the mover and after a hypothetical pass to the opponent. Either side may stop recapturing on the same square. The search accounts for pins, x-rays, en passant and capture promotions. It values pawns, knights, bishops, rooks and queens at 1, 3, 3, 5 and 9. A pass clears en passant rights and excludes king targets even when the mover is in check.
- **F** adds four summaries of Maia’s distribution over legal moves only. They are the highest probability, the gap to the runner-up, entropy in nats and the number of moves with probability at least 5%. C+ through F share [identical boosting settings](blunder_predictor/models.py) with 100 iterations and early stopping disabled.

### Maia verification and timing

The [adapter](blunder_predictor/policy.py) downloads the pinned [official Maia-3 source](https://github.com/CSSLab/maia3/tree/1e13597c42d4858b7cfd7cfdae01e297263364b2) (AGPL-3.0) and [5M checkpoint](https://huggingface.co/UofTCSSLab/Maia3-5M/tree/b6559de2398d7140b985f28fd2c19fb5e47ddabe) at runtime. It verifies both SHA-256 hashes from [config.toml](config.toml) before loading them, including cached copies. Upstream code and weights stay out of Git. We only ran inference.

The adapter follows Blunderstudy’s `Scripts/validation/maia_coreml/convert.py` input format. It supplies the actual mover and opponent ratings and eight boards, oldest first. Each board uses the side to move’s perspective, flipping ranks for Black. Twelve piece planes per board and a zero ponder flag give 97 values per square. Only legal moves enter the softmax.

On 200 seeded October positions, the Apple GPU and the official CPU engine agreed on every legal move set and **200/200 top moves**. The largest absolute probability difference was **3.6443 × 10⁻⁶**, below the 0.0001 tolerance. After warm-up, 1,000 positions took **0.59 s**, projecting **4 min 47 s** for all 487,393. The full pass took **3 min 57 s**. The cache stores the four summaries in resumable chunks keyed by ordered pre-move inputs, policy settings and adapter code.

### Data and leakage checks

- The [reader](blunder_predictor/source.py) streams and decompresses bounded ranges of the [Lichess standard rated archives](https://database.lichess.org/standard/) under [CC0](https://database.lichess.org/). It checks for `%eval` and `%clk` before parsing, skips BOT players and keeps [blitz and rapid](https://lichess.org/faq#time-controls). This extraction scanned 672,845 games and read 207.63 MiB in 3 min 5 s. We omit usernames and raw games. Public game links can identify players.
- The [extractor](blunder_predictor/positions.py) skips the first ten plies and requires multiple legal moves, pre-move win chance of 10–90%, adjacent evaluations and the mover’s previous clock. It samples up to ten positions uniformly per game without rebalancing. A fixed hash of the seed and game ID assigns whole games to training or validation.
- Win chance is `100 / (1 + exp(-0.00368208 × cp))` with centipawns clamped to ±1,000 from the mover’s perspective. Mate maps to 0 or 100. Only the label uses the post-move evaluation. Each player’s time comes from their own previous move. Missing opponent clocks stay null.
- `history_fen` is the full position seven plies earlier, or the starting position for shorter histories. Replaying the last seven UCI moves from `last_8_moves` must reproduce `fen`. Short histories repeat the earliest board on the left. `move_played` stays in the raw Parquet for auditing. It never enters feature generation, Maia, model fitting, scoring or reports.

## Limits

Analyzed games are not a random sample. Streaming from the beginning covers only the first days of the month. All 50,000 games here were played on October 1, 2026 (UTC). The position cap reduces the weight of long games. The intervals measure variation across validation games for fixed fitted models. Repeated feature selection on this split can make the scores optimistic.

E and F are available only for October validation. The separate November evaluation remains reserved for after feature selection and excludes the 100 games seen in the original November pilot.
