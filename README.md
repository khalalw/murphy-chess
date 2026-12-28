# Murphy 1

How likely is a player to make a mistake on the next move? Murphy estimates that probability from a chess position and a Lichess rating. A **mistake** costs the player at least 10 percentage points of win chance.

Use Murphy after a game to find decisions that tend to trip up players at a similar rating.

## Try a position

Install [uv](https://docs.astral.sh/uv/) and put [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) on your PATH as `stockfish`. From the repository root, set up Python 3.12 and the pinned dependencies.

```sh
uv venv --python 3.12
uv pip sync requirements.txt
source .venv/bin/activate
```

White is in check after 6…Bb4+ in the Italian Game. Try this position with a 1500-rated player.

```sh
python -m murphy "r1bqk2r/pppp1ppp/2n2n2/8/1bBPP3/5N2/PP3PPP/RNBQK2R w KQkq - 1 7" --rating 1500
```

```text
Murphy 1 estimates a 2.74% chance of a mistake.
```

The first run downloads Maia-3’s pinned source and 5M checkpoint and verifies their SHA-256 hashes. Single-position prediction runs on CPU.

The opponent’s rating defaults to the player’s. Use `--opponent-rating 1550` to override it. For more accurate predictions, supply the moves leading to the position with `--moves` in UCI notation, oldest first. For the example above, append the following arguments.

```text
--moves e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d4 e5d4 c3d4 c5b4
```

For a shorter history, provide `--history-fen` with the board before the first supplied move. The moves must reach the current FEN. Maia uses the last seven plies and repeats the earliest available board when needed.

## How it works

Maia estimates which legal moves a player might choose. Stockfish scores the best move and up to eight likely moves at 5,000 nodes each. Murphy combines the probability assigned to mistakes with the player’s rating, win chance and four summaries of Maia’s predictions. The [seven-input model](MODEL_CARD.md) contains 100 boosted trees. A [Swift reader](Swift/Murphy1.swift) scores the same [JSON](models/murphy-1.json).

## Results and limits

On **96,951 positions from 10,000 November games**, Murphy reached **0.83096 ROC AUC** and **0.585 percentage points of calibration error**. Mistakes occurred in 1.11% of the safest tenth of positions and 64.72% of the riskiest tenth.

Training and testing each covered one day of analyzed Lichess blitz and rapid games. Ratings use the Lichess scale. The estimate describes typical players at a rating. It cannot predict an individual’s habits. Below 1200, forecasts of 30–40% slightly understated risk.

[October results and reproduction](docs/october-2026.md) · [November test](docs/november-2026.md) · [Release verification](docs/release-checks.md)

## Related work

[The original Maia paper](https://arxiv.org/abs/2006.01855) studied predicting human chess moves at different skill levels. [Assessing Human Error Against a Benchmark of Perfection](https://arxiv.org/abs/1606.04956) examined mistakes in chess positions with known optimal play.

[AGPL-3.0](LICENSE) · [Credits and third-party licenses](NOTICE.md)
