# blunder-predictor

How likely is a rated blitz or rapid player to make a mistake on the next move? A **mistake** costs the mover at least 10 percentage points of win chance. A **blunder** costs at least 20 and also counts as a mistake.

## October 2026 validation

**Model F led on all four metrics.** When F ranked a position in its riskiest 10%, the player made a mistake **47.12%** of the time. In the safest 10%, the rate was **1.39%**. Across all validation positions it was **18.68%**.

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

The last command reproduces all seven models offline once the features are cached. Open `reports/full/validation/summary.md` for plots, tables and ten linked examples. The CSVs in the same directory include `metrics.csv`, `risk.csv` and `time_share.csv`. Git ignores `reports/`, `data/` and `.cache/`.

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
