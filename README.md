# blunder-predictor

How likely is a rated blitz or rapid player to make a mistake on the next move? A **mistake** costs the mover at least 10 percentage points of win chance. A **blunder** costs at least 20 and also counts as a mistake.

**Feature selection uses October games only.** The same game always goes to the same side of the split. November is reserved for final results. The full run is pending approval.

## October validation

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

## Run October validation

From the project root, use Python 3.12 and [uv](https://docs.astral.sh/uv/). The pilot used CPython 3.12.16, [pinned dependencies](requirements.txt) and seed 42 in [config.toml](config.toml).

```sh
uv venv --python 3.12
uv pip sync requirements.txt
source .venv/bin/activate
python -m pytest -q
python -m blunder_predictor pilot
```

Open `reports/pilot/validation/summary.md` for the tables, calibration plot, mistake rates by rating and clock, and ten linked positions. Use `python -m blunder_predictor pilot --reuse` to rerun offline after extracting the new columns. Git ignores `data/` and `reports/`.

After approval, `python -m blunder_predictor full` runs the same validation on 50,000 October games. Both modes sample positions as before, then hash the seed and game ID to hold out roughly 20% of games. Assignments stay fixed across runs, row order and dataset growth. Choose features using only this validation split.

## Final evaluation

Once features are fixed, `python -m blunder_predictor full --final` refits on all 50,000 October games and evaluates on 10,000 November games. This is the only mode that opens November data. It checks the original 100 November pilot game IDs against a checksum and excludes them before counting test games. Results go to `reports/full/final/`.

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

Analyzed games are not a random sample. Streaming the start covers only the first days of each month, here October 1. The position cap reduces the weight of long games. Only nine validation positions had under ten seconds left. The original pilot trained on all 400 October games, so the new holdout is for development. The final November games remain unseen.
