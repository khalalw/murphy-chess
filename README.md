# blunder-predictor

Estimate whether the next move will cost the mover at least 10 percentage points of win chance. Five baselines train on October 2026 and predict November 2026.

## Run

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The pilot used CPython 3.12.16. All package versions are pinned in `requirements.txt`. Settings and the random seed live in [config.toml](config.toml).

```sh
uv venv --python 3.12
uv pip sync requirements.txt
source .venv/bin/activate
python -m pytest -q
python -m blunder_predictor pilot
```

Use `python -m blunder_predictor pilot --reuse` to rerun offline. After pilot approval, `python -m blunder_predictor full` targets 50,000 training and 10,000 test games. Each mode has its own ignored directories under `data/` and `reports/`. Open the generated `summary.md` for charts, metrics and ten random linked positions. The matching CSV files include bin counts and example FENs.

The full run skips the 100 November pilot games by ID and continues until 10,000 other usable games qualify. It verifies the original ID set against a checksum in the config, rejects overlap even on cached runs, and leaves October training unchanged. If the pilot data is absent, an online run reconstructs the IDs from the November prefix.

## Pilot results

The rerun took 5.20 s and read 2.25 MiB of compressed data. October supplied 3,888 positions from 400 games (19.68% mistakes). November supplied 955 from 100 games (19.27% mistakes).

Brackets give 95% percentile intervals from 1,000 draws of **whole November games** with replacement. Each draw uses the same games for all five fitted models. The final row subtracts C+ from D within each draw. Negative differences favor D for Brier and log loss. Positive differences favor D for ROC AUC and average precision.

| Model | Brier | Log loss | ROC AUC | Average precision |
|---|---|---|---|---|
| A · Training mean | 0.1556 [0.1374, 0.1740] | 0.4901 [0.4479, 0.5329] | 0.5000 [0.5000, 0.5000] | 0.1927 [0.1627, 0.2231] |
| B · Smoothed bands | 0.1530 [0.1358, 0.1708] | 0.4812 [0.4404, 0.5231] | 0.5909 [0.5379, 0.6417] | 0.2450 [0.1966, 0.3061] |
| C · Logistic regression | 0.1517 [0.1343, 0.1698] | 0.4775 [0.4372, 0.5199] | 0.6194 [0.5694, 0.6687] | 0.2697 [0.2179, 0.3321] |
| C+ · Boosting with win chance | 0.1576 [0.1392, 0.1774] | 0.4959 [0.4471, 0.5497] | 0.6461 [0.6077, 0.6855] | 0.2794 [0.2334, 0.3374] |
| D · Boosting with board features | 0.1583 [0.1402, 0.1773] | 0.5027 [0.4511, 0.5591] | 0.6444 [0.6032, 0.6867] | 0.2977 [0.2412, 0.3614] |
| D - C+ · Paired difference | +0.00078 [-0.00461, +0.00666] | +0.00675 [-0.01081, +0.02512] | -0.00167 [-0.03137, +0.02784] | +0.01834 [-0.02032, +0.05289] |

All four paired intervals include zero. The pilot leaves the value of D's three extra features uncertain. C had the lowest Brier score and log loss. For predictions from 27.5% to below 32.5%, the observed rate was 23.8% for C+ (63 positions) and 24.6% for D (61 positions).

## Baselines

- **A** predicts the overall training mistake rate.
- **B** smooths each rating and time band toward A using `(mistakes + 20 × A) / (positions + 20)`. An unseen pair gets A.
- **C** fits logistic regression on mover rating, seconds left, increment and full move number.
- **C+** uses histogram gradient boosting with C's inputs plus pre-move win chance.
- **D** uses the same boosting settings as C+ and adds legal move count, material advantage in pawns and check status.

## Data and labels

The reader requests a bounded range from each [Lichess standard rated archive](https://database.lichess.org/standard/) under [CC0](https://database.lichess.org/). It decompresses in memory, checks for `%eval` and `%clk` before PGN parsing, skips BOT players and keeps [blitz and rapid](https://lichess.org/faq#time-controls). It closes the stream as soon as enough distinct games yield at least one row. No raw games or usernames are saved. Public game links can identify players.

After ply 10, keep positions with multiple legal moves, a pre-move win chance of 10–90%, adjacent evaluations and the mover's previous clock. Sample up to ten uniformly per game without rebalancing. Convert both White evaluations to the mover's perspective with `100 / (1 + exp(-0.00368208 × cp))`, clamping to ±1,000 cp. Mate scores map to 0 or 100. A drop of ≥10 points is a mistake and ≥20 is also a blunder.

Only the label uses the post-move evaluation. We also save `initial_time` (base seconds before increments) and `opponent_time_left` (seconds after the opponent's preceding move) for later analysis. A missing opponent clock stays null. Neither column enters any model.

## Limits

Analyzed games are not a random sample. Streaming the start covers only the first days of each month, here October 1 and November 1. The ten-position cap gives long games less weight than keeping every move. Small bands are noisy, especially below ten seconds (eight November positions).
