# Murphy 1 model card

Murphy 1 estimates the probability that a typical player at a given Lichess rating will make a mistake on the next move. The prediction applies to the player whose turn it is. A forecast of 30% means that about 30 in 100 similar decisions are expected to be mistakes.

The [model file](models/murphy-1.json) contains 100 gradient-boosted trees. Its working name was G-slim. The Python and [Swift](Swift/Murphy1.swift) readers return a probability between 0 and 1.

**SHA-256** `7d262056ce0ce32f21efc48e40c061da58780778293521f356c127cf7c3ccb52`

## Intended use

Murphy can help select positions for post-game review, build practice sets and study how often players make mistakes. Its estimates describe typical players at a rating. They cannot predict what one particular person will do, establish cheating or identify the best move. Avoid using Murphy for assistance during live play.

## What counts as a mistake?

A mistake costs the mover at least 10 percentage points of win chance. A loss of at least 20 points also counts as a blunder. The model predicts the broader mistake category.

The label uses adjacent Lichess evaluations, both from the mover’s perspective. For a score in centipawns, win chance is `100 / (1 + exp(−0.00368208 × cp))`, with the score limited to ±1,000. Forced mate gives 100 or 0. Subtracting the post-move chance from the pre-move chance gives the loss. The played move, post-move evaluation and result never enter the predictor.

## Seven inputs

| Input in JSON order | Meaning |
|---|---|
| `rating` | Mover’s rating on the Lichess scale |
| `win_chance` | Mover’s pre-move win chance, 0–100, from an unrestricted local Stockfish 19 search |
| `mistake_chance` | Share of the searched Maia probability assigned to mistakes, 0–1 |
| `top_probability` | Probability of Maia’s most likely legal move, 0–1 |
| `top_gap` | Difference between the two highest legal move probabilities, 0–1 |
| `entropy` | Entropy of Maia’s legal move distribution in nats |
| `moves_at_5pct` | Number of legal moves with probability at least 5% |

Scoring a board requires Maia-3 5M and Stockfish 19. Maia uses both players’ ratings and eight boards ending at the current position. The opponent rating defaults to the mover’s rating. Missing history repeats the earliest supplied board. Leaving out recent moves makes the estimate less accurate.

Stockfish uses 5,000 nodes per search. Murphy takes moves in decreasing order of Maia probability until they cover at least 95% or the list reaches eight moves. Stockfish scores each from the original position, reusing its unrestricted score for the best move. Murphy divides the probability of mistakes among the selected moves by the total probability covered. This intermediate estimate is just one input to the final forecast.

## Training and evaluation data

The source is the [Lichess standard rated archive](https://database.lichess.org/standard/) under CC0. Samples contain analyzed blitz and rapid games with clocks and no BOT players. The extractor skips the first 10 plies and positions with only one legal move. It requires adjacent evaluations, the mover’s previous clock reading and pre-move Lichess win chance from 10% through 90%. It samples at most 10 eligible positions per game without rebalancing.

| Stage | Date (UTC) | Games | Positions |
|---|---|---:|---:|
| October training split | October 1, 2026 | 40,111 | 390,958 |
| October validation split | October 1, 2026 | 9,889 | 96,435 |
| Final fit on both October splits | October 1, 2026 | 50,000 | 487,393 |
| November holdout | November 1, 2026 | 10,000 | 96,951 |

Model selection used whole games from October only. The [October comparison](docs/october-2026.md#why-the-local-version-was-accepted) found that local Stockfish reduced ROC AUC by 0.0041, exceeding the initial 0.003 limit. The decision to accept this loss preceded the full November test. Local scoring works without Lichess annotations, avoids using the same pre-move measurement as the label and showed similar calibration.

## November results

The test excluded 100 previously seen pilot games and used the frozen model once. Mistakes occurred on 19.58% of positions. Murphy met all five [precommitted pass marks](docs/october-2026.md#november-pass-marks). Intervals use 1,000 bootstrap draws of whole games. Calibration error averages the absolute gaps between mean forecasts and observed rates in 20 equal-width bins, weighted by position count. One pp is one percentage point.

| Check | Estimate | 95% interval | Required |
|---|---:|---:|---:|
| ROC AUC | 0.83096 | 0.82765–0.83416 | ≥ 0.82 |
| Calibration error overall | 0.585 pp | 0.511–0.887 pp | ≤ 1 pp |
| Calibration error under 1,200 | 0.926 pp | 0.827–1.643 pp | ≤ 2 pp |
| Absolute gap for 30–40% forecasts overall | 1.168 pp | 0.129–2.245 pp | ≤ 3 pp |
| Absolute gap for 30–40% forecasts under 1,200 | 2.196 pp | 0.237–4.126 pp | ≤ 3 pp |

The Brier score was 0.1179, log loss 0.3735 and average precision 0.5558. Mistakes occurred in 1.11% of the safest tenth and 64.72% of the riskiest tenth. The [full test report](docs/november-2026.md) includes the calibration plots, rating bands and time breakdowns.

## Limits

- **One day per month.** Training covered one day of Lichess blitz and rapid games. Testing covered one later day. The streams start at the beginning of each month, and analyzed games are a selected sample.
- **Rating scale.** Both ratings use the Lichess scale. Performance on other platforms, rating systems, speeds and untested position types remains uncertain.
- **Under 1,200.** Murphy slightly underestimated risk on the 2,112 forecasts from 30% inclusive to 40% exclusive. The mean forecast was 35.068% and the observed rate was 37.263%. The gap met the limit, but the interval extends above 3 points.
- **Search and context.** A limited search can misjudge a move, and the eight-move cap can leave more than 5% of Maia’s probability unscored. The final model has no clock input or player-specific history beyond the recent board sequence.
