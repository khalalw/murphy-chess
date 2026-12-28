# blunder-predictor

How likely is a rated blitz or rapid player to make a mistake on the next move? A **mistake** costs the mover at least 10 percentage points of win chance. A **blunder** costs at least 20 and also counts as a mistake.

## October 2026 validation

**Model D led all four metrics** on held-out October games. Adding legal move count, material advantage and check status to C+ raised ROC AUC from 0.6944 to 0.7165. November remains reserved for final evaluation.

The run sampled **487,393 positions from 50,000 games**. A fixed hash of the seed and game ID assigns whole games to training or validation, with no overlap.

| Split | Games | Positions | Mistake rate | Blunder rate |
|---|---:|---:|---:|---:|
| Training | 40,111 | 390,958 | 18.57% | 8.73% |
| Validation | 9,889 | 96,435 | 18.68% | 8.80% |

### Baseline scores

| Model | Brier ↓ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ |
|---|---:|---:|---:|---:|
| A · Training mean | 0.1519 | 0.4816 | 0.5000 | 0.1868 |
| B · Smoothed bands | 0.1492 | 0.4727 | 0.5955 | 0.2417 |
| C · Logistic regression | 0.1492 | 0.4724 | 0.5975 | 0.2435 |
| C+ · Boosting with win chance | 0.1412 | 0.4439 | 0.6944 | 0.3187 |
| D · Boosting with board features | **0.1384** | **0.4350** | **0.7165** | **0.3459** |

<details>
<summary>95% intervals for each model</summary>

| Model | Brier | Log loss | ROC AUC | Average precision |
|---|---:|---:|---:|---:|
| A | [0.1500, 0.1538] | [0.4770, 0.4859] | [0.5000, 0.5000] | [0.1837, 0.1897] |
| B | [0.1474, 0.1510] | [0.4683, 0.4771] | [0.5902, 0.6009] | [0.2359, 0.2470] |
| C | [0.1473, 0.1510] | [0.4680, 0.4769] | [0.5921, 0.6027] | [0.2372, 0.2497] |
| C+ | [0.1395, 0.1430] | [0.4394, 0.4483] | [0.6900, 0.6987] | [0.3114, 0.3254] |
| D | [0.1367, 0.1402] | [0.4307, 0.4395] | [0.7122, 0.7205] | [0.3381, 0.3528] |

</details>

### What do the extra board features add?

C+ and D use identical boosting settings. **All four paired intervals favor D.** This comparison measures the three extra features together.

We resampled whole validation games with replacement 1,000 times, keeping the fitted models fixed. Each draw used the same games for every model. We computed D minus C+ within each draw, then took the 2.5th and 97.5th percentiles for each score and difference.

| Metric | D − C+ | Paired 95% interval | Favors D when |
|---|---:|---:|---|
| Brier | −0.00279 | [−0.00305, −0.00252] | Negative |
| Log loss | −0.00892 | [−0.00972, −0.00807] | Negative |
| ROC AUC | +0.02213 | [+0.02000, +0.02418] | Positive |
| Average precision | +0.02720 | [+0.02327, +0.03119] | Positive |

### Calibration near 30%

Across 10,346 positions where D predicted a mistake probability from 27.5% to below 32.5%, its mean forecast was 29.9% and the observed rate was 29.8%. Model A always predicted 18.57%, outside this range.

| Model | Positions | Mean forecast | Observed rate |
|---|---:|---:|---:|
| B | 4,319 | 30.5% | 30.7% |
| C | 4,844 | 29.3% | 29.4% |
| C+ | 12,049 | 29.8% | 29.4% |
| D | 10,346 | 29.9% | 29.8% |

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

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the project root. The run used Python 3.12.16, [pinned packages](requirements.txt) and [seed 42](config.toml).

```sh
uv venv --python 3.12
uv pip sync requirements.txt
source .venv/bin/activate
python -m pytest -q
python -m blunder_predictor full
```

The run scanned 672,845 games, read 207.63 MiB of compressed data and took 3 minutes 35 seconds. Open `reports/full/validation/summary.md` for calibration, mistake rates by rating and time left, and ten linked examples. Use `python -m blunder_predictor full --reuse` for an offline rerun, or replace `full` with `pilot` for 400 games. Git ignores `data/` and `reports/`.

## November evaluation

Use the October validation set to choose features. Once those decisions are fixed, the separate final evaluation refits on all 50,000 October games and scores 10,000 November games. It verifies and excludes the 100 November games seen in the original pilot.

## Saved move columns

Each position in the Parquet files includes two extra fields in UCI coordinate notation. Neither reaches the models.

| Column | Contents |
|---|---|
| `last_8_moves` | The eight preceding plies, oldest first, including moves skipped during sampling. The list ends with the opponent's move. |
| `move_played` | The actual next move from this position, such as `e2e4`. This is an outcome and must never be an input feature. |

## How it works

- **A** predicts the overall training mistake rate. **B** smooths each rating and time band toward A using `(mistakes + 20 × A) / (positions + 20)`. An unseen pair gets A.
- **C** uses mover rating, seconds left, increment and full move number. **C+** uses those inputs plus pre-move win chance. **D** adds legal move count, material advantage in pawns and check status. See [models.py](blunder_predictor/models.py).
- The [reader](blunder_predictor/source.py) streams bounded ranges from the [Lichess standard rated archives](https://database.lichess.org/standard/) under [CC0](https://database.lichess.org/). It decompresses in memory, checks for `%eval` and `%clk` before parsing, skips BOT players and keeps [blitz and rapid](https://lichess.org/faq#time-controls). It stops when enough games yield usable positions. Local files omit usernames and raw games. Public game links can identify players.
- The [extractor](blunder_predictor/positions.py) skips the first ten plies and requires multiple legal moves, a pre-move win chance of 10–90%, adjacent evaluations and the mover's previous clock. It samples up to ten positions uniformly per game without rebalancing.
- Both evaluations use the mover's perspective. Win chance is `100 / (1 + exp(-0.00368208 × cp))` with centipawns clamped to ±1,000. Mate maps to 0 or 100. Only the label uses the post-move evaluation.
- The mover's time comes from their previous move. We also save `initial_time` (base seconds before increments) and `opponent_time_left` (seconds after the opponent's preceding move). Missing opponent clocks stay null. Neither extra column enters any model.

## Limits

Analyzed games are not a random sample. Streaming from the beginning covers only the first days of the month. All 50,000 games in this run were played on October 1, 2026 (UTC). The position cap reduces the weight of long games. The intervals measure sampling variability across validation games for these fitted models.
