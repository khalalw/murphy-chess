# blunder-predictor

Estimate whether the next move will cost the mover at least 10 percentage points of win chance. Four baselines train on October 2026 and predict November 2026.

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

## Pilot results

The reader took 2.70 s for 400 October games (3,888 positions, 19.68% mistakes) and 1.52 s for 100 November games (955 positions, 19.27% mistakes). The first run took 34.68 s including imports, the Matplotlib font cache and plotting. It read 2.25 MiB of compressed data.

November scores use 95% percentile intervals from 1,000 draws of **whole test games** with replacement, holding the fitted models fixed. Lower is better for Brier and log loss. Higher is better for ROC AUC and average precision.

| Model | Brier | Log loss | ROC AUC | Average precision |
|---|---|---|---|---|
| A · Training mean | 0.1556 [0.1374, 0.1740] | 0.4901 [0.4479, 0.5329] | 0.5000 [0.5000, 0.5000] | 0.1927 [0.1627, 0.2231] |
| B · Rating × clock | 0.1534 [0.1358, 0.1707] | 0.5173 [0.4484, 0.6150] | 0.5908 [0.5380, 0.6421] | 0.2510 [0.2006, 0.3096] |
| C · Logistic regression | 0.1517 [0.1343, 0.1698] | 0.4775 [0.4372, 0.5199] | 0.6194 [0.5694, 0.6687] | 0.2697 [0.2179, 0.3321] |
| D · Gradient boosting | 0.1583 [0.1402, 0.1773] | 0.5027 [0.4511, 0.5591] | 0.6444 [0.6032, 0.6867] | 0.2977 [0.2412, 0.3614] |

C had the lowest losses and D ranked mistakes best in this small sample. Among D's 61 predictions from 27.5% to below 32.5%, the mean prediction was 30.0% and the observed rate was 24.6%.

## Data and labels

The reader requests a bounded range from each [Lichess standard rated archive](https://database.lichess.org/standard/) under [CC0](https://database.lichess.org/). It decompresses in memory, checks for `%eval` and `%clk` before PGN parsing, skips BOT players and keeps [blitz and rapid](https://lichess.org/faq#time-controls). It closes the stream as soon as enough distinct games yield at least one row. No raw games or usernames are saved. Public game links can identify players.

After ply 10, keep positions with multiple legal moves, a pre-move win chance of 10–90%, adjacent evaluations and the mover's previous clock. Sample up to ten uniformly per game without rebalancing. Convert both White evaluations to the mover's perspective with `100 / (1 + exp(-0.00368208 × cp))`, clamping to ±1,000 cp. Mate scores map to 0 or 100. A drop of ≥10 points is a mistake and ≥20 is also a blunder.

A predicts the training mean. B uses the training rate in each rating and clock band, falling back to A for unseen pairs. C uses rating, seconds left, increment and full move number. D adds pre-move win chance, legal move count, material advantage in pawns and check status. Only the label uses the post-move evaluation.

## Limits

Analyzed games are not a random sample. Streaming the start covers only the first days of each month, here October 1 and November 1. The position cap gives long games less weight than keeping every move. Small bands are noisy, especially below ten seconds (eight November positions). The pilot overlaps the planned full sample, so keep model settings fixed for that comparison.
