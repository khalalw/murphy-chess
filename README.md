# blunder-predictor

How likely is a rated blitz or rapid player to make a mistake on the next move? A **mistake** costs the mover at least 10 percentage points of win chance. A **blunder** costs at least 20 and also counts as a mistake.

**500-game pilot complete.** Logistic regression gave the lowest Brier score and log loss. The pilot was too small to tell whether adding legal move count, material and check status helped gradient boosting. The full run is pending approval.

## Pilot results

We trained on 400 October 2026 games (3,888 positions, 19.68% mistakes) and tested on 100 November games (955 positions, 19.27% mistakes). The rerun took 5.20 seconds and read 2.25 MiB of compressed data.

| Model | Brier ↓ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ |
|---|---:|---:|---:|---:|
| A · Training mean | 0.1556 | 0.4901 | 0.5000 | 0.1927 |
| B · Smoothed bands | 0.1530 | 0.4812 | 0.5909 | 0.2450 |
| C · Logistic regression | **0.1517** | **0.4775** | 0.6194 | 0.2697 |
| C+ · Boosting with win chance | 0.1576 | 0.4959 | **0.6461** | 0.2794 |
| D · Boosting with board features | 0.1583 | 0.5027 | 0.6444 | **0.2977** |

### What do the extra board features add?

C+ and D share the same gradient boosting settings. We subtracted C+ from D within each of 1,000 bootstrap draws, resampling **whole November games** with replacement and keeping the fitted models fixed. All four 95% percentile intervals include zero.

| Metric | D − C+ | Paired 95% interval | Favors D when |
|---|---:|---:|---|
| Brier | +0.00078 | [−0.00461, +0.00666] | Negative |
| Log loss | +0.00675 | [−0.01081, +0.02512] | Negative |
| ROC AUC | −0.00167 | [−0.03137, +0.02784] | Positive |
| Average precision | +0.01834 | [−0.02032, +0.05289] | Positive |

<details>
<summary>95% intervals for each model</summary>

| Model | Brier | Log loss | ROC AUC | Average precision |
|---|---:|---:|---:|---:|
| A | [0.1374, 0.1740] | [0.4479, 0.5329] | [0.5000, 0.5000] | [0.1627, 0.2231] |
| B | [0.1358, 0.1708] | [0.4404, 0.5231] | [0.5379, 0.6417] | [0.1966, 0.3061] |
| C | [0.1343, 0.1698] | [0.4372, 0.5199] | [0.5694, 0.6687] | [0.2179, 0.3321] |
| C+ | [0.1392, 0.1774] | [0.4471, 0.5497] | [0.6077, 0.6855] | [0.2334, 0.3374] |
| D | [0.1402, 0.1773] | [0.4511, 0.5591] | [0.6032, 0.6867] | [0.2412, 0.3614] |

</details>

**Calibration near 30%.** Among the 63 positions where C+ predicted a mistake probability between 27.5% and 32.5%, the mean forecast was 29.9% and the observed rate was 23.8%. For D, the corresponding figures were 30.0% predicted and 24.6% observed across 61 positions.

## Reproduce the pilot

From the project root, use Python 3.12 and [uv](https://docs.astral.sh/uv/). The pilot used CPython 3.12.16, [pinned dependencies](requirements.txt) and seed 42 in [config.toml](config.toml).

```sh
uv venv --python 3.12
uv pip sync requirements.txt
source .venv/bin/activate
python -m pytest -q
python -m blunder_predictor pilot
```

Open `reports/pilot/summary.md` for the tables, calibration plot, mistake rates by rating and clock, and ten linked positions. The same directory contains CSVs with bin counts and example FENs. Use `python -m blunder_predictor pilot --reuse` to rerun offline from the local Parquet files. Git ignores `data/` and `reports/`.

After approval, `python -m blunder_predictor full` targets 50,000 October games and 10,000 **other** November games. It verifies the 100 pilot IDs against a checksum, skips them before counting test games and checks for overlap even on cached runs. A fresh clone can reconstruct the IDs from the November archive.

## How it works

- **A** predicts the overall training mistake rate. **B** smooths each rating and time band toward A using `(mistakes + 20 × A) / (positions + 20)`. An unseen pair gets A.
- **C** uses mover rating, seconds left, increment and full move number. **C+** uses those inputs plus pre-move win chance. **D** adds legal move count, material advantage in pawns and check status. See [models.py](blunder_predictor/models.py).
- The [reader](blunder_predictor/source.py) streams bounded ranges from the [Lichess standard rated archives](https://database.lichess.org/standard/) under [CC0](https://database.lichess.org/). It decompresses in memory, checks for `%eval` and `%clk` before parsing, skips BOT players and keeps [blitz and rapid](https://lichess.org/faq#time-controls). It stops when enough games yield usable positions. Local files omit usernames and raw games. Public game links can identify players.
- The [extractor](blunder_predictor/positions.py) skips the first ten plies and requires multiple legal moves, a pre-move win chance of 10–90%, adjacent evaluations and the mover's previous clock. It samples up to ten positions uniformly per game without rebalancing.
- Both evaluations use the mover's perspective. Win chance is `100 / (1 + exp(-0.00368208 × cp))` with centipawns clamped to ±1,000. Mate maps to 0 or 100. Only the label uses the post-move evaluation.
- The mover's time comes from their previous move. We also save `initial_time` (base seconds before increments) and `opponent_time_left` (seconds after the opponent's preceding move). Missing opponent clocks stay null. Neither extra column enters any model.

## Limits

Analyzed games are not a random sample. Streaming the start covers only the first days of each month, here October 1 and November 1. The position cap reduces the weight of long games. Only eight November positions had under ten seconds left, so that band's rate is especially uncertain.
