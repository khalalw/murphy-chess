# Murphy 1

How likely is a player to make a mistake on the next move? Murphy estimates that probability from a chess position and a Lichess rating. A **mistake** costs the player at least 10 percentage points of win chance.

Use Murphy after a game to find decisions that tend to trip up players at a similar rating.

## Setup

Murphy supports **Apple silicon Macs** and **x86-64 Linux**. Install [uv](https://docs.astral.sh/uv/) and put [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) on your PATH as `stockfish`. From the repository root, set up Python 3.12 and the pinned dependencies.

```sh
uv venv --python 3.12
uv pip sync requirements.txt
source .venv/bin/activate
```

The first run downloads Maia-3’s pinned source and 5M checkpoint and verifies their SHA-256 hashes. Single-position prediction runs on CPU.

## Try the Elephant Trap

White is about to play move six. **6.Nxd5** looks like it wins a pawn but loses a piece. After 6…Nxd5 7.Bxd8 Bb4+, White must play 8.Qd2 and give the queen back.

```sh
python -m murphy "r1bqkb1r/pppn1ppp/5n2/3p2B1/3P4/2N5/PP2PPPP/R2QKBNR w KQkq - 0 6" \
  --rating 1500 \
  --moves d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 b8d7 c4d5 e6d5
```

```text
Murphy 1 estimates a 61% chance of a mistake.
```

Change `--rating` to see how the risk varies. The opponent’s rating defaults to the player’s. Use `--opponent-rating` to set it separately.

| Lichess rating | Chance of a mistake |
|---:|---:|
| 1000 | 69.17% |
| 1500 | 60.65% |
| 2000 | 34.61% |

The CLI rounds to whole percentages. Add `--full-precision` for all digits. The table shows two decimal places.

**Include recent moves whenever possible.** At 1500, omitting `--moves` changes the estimate from **60.65% to 36.19%**. Without history, Maia sees eight copies of the same board.

Supply moves in UCI notation, oldest first. For a partial game, set `--history-fen` to the position before the first supplied move. The moves must reach the current FEN. Maia uses the last seven plies and repeats the earliest available board when needed.

## How it works

Maia estimates which legal moves a player might choose. Stockfish scores the best move and up to eight likely moves at 5,000 nodes each. Murphy combines the probability assigned to mistakes with the player’s rating, win chance and four summaries of Maia’s predictions. The [seven-input model](MODEL_CARD.md) contains 100 boosted trees. A [Swift reader](Swift/Murphy1.swift) scores the same [JSON](models/murphy-1.json).

## Results and limits

On **96,951 positions from 10,000 November games**, Murphy reached **0.83096 ROC AUC** and **0.585 percentage points of calibration error**. Mistakes occurred in 1.11% of the safest tenth of positions and 64.72% of the riskiest tenth.

Pick two positions at random, one where the player made a mistake and one where the player avoided a mistake. ROC AUC measures how often Murphy ranks the first as riskier, counting ties as half. Murphy scored about 83%. A score of 0.5 means guessing and 1.0 means perfect ranking.

Training and testing each covered one day of analyzed Lichess blitz and rapid games. Ratings use the Lichess scale. The estimate describes typical players at a rating. It cannot predict an individual’s habits. Below 1200, forecasts of 30–40% slightly understated risk.

[October results and reproduction](docs/october-2026.md) · [November test](docs/november-2026.md) · [Release verification](docs/release-checks.md)

## Related work

[The original Maia paper](https://arxiv.org/abs/2006.01855) studied move prediction at different skill levels. It also predicted blunders, defined as a drop of at least 10 percentage points in win chance. [Assessing Human Error Against a Benchmark of Perfection](https://arxiv.org/abs/1606.04956) examined mistakes in chess positions with known optimal play.

[AGPL-3.0](LICENSE) · [Credits and third-party licenses](NOTICE.md)
