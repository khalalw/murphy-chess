# Credits and licenses

Murphy 1 code and the released classifier use the [GNU Affero General Public License, version 3](LICENSE). The Python predictor loads Maia-3 code under that license. Murphy downloads the upstream code and weights at runtime. The release contains only the Murphy classifier as a model asset.

## Maia-3

The University of Toronto Computational Social Science Lab developed [Maia-3](https://github.com/CSSLab/maia3). Murphy loads the [pinned source](https://github.com/CSSLab/maia3/tree/1e13597c42d4858b7cfd7cfdae01e297263364b2) under [AGPL-3.0](https://github.com/CSSLab/maia3/blob/1e13597c42d4858b7cfd7cfdae01e297263364b2/LICENSE) and the [Maia3-5M checkpoint](https://huggingface.co/UofTCSSLab/Maia3-5M/tree/b6559de2398d7140b985f28fd2c19fb5e47ddabe). The [upstream model card](https://huggingface.co/UofTCSSLab/Maia3-5M) refers to the repository for code and weight licensing. Its CC BY 4.0 designation applies to the paper.

Daniel Monroe, George Eilender, Philip Chalmers, Zhenwei Tang and Ashton Anderson describe the architecture in [Chessformer: A Unified Architecture for Chess Modeling](https://arxiv.org/abs/2605.19091) (2026).

## Games and chess software

- [Lichess](https://database.lichess.org/) provides the standard rated game archives, clocks and analysis used for labels under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The repository excludes the source games.
- The [Stockfish developers](https://github.com/official-stockfish/Stockfish/blob/sf_19/AUTHORS) maintain [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19), distributed under [GPL-3.0](https://github.com/official-stockfish/Stockfish/blob/sf_19/Copying.txt). Murphy communicates with a separate local executable over UCI.
- Niklas Fiekas and contributors maintain [python-chess](https://python-chess.readthedocs.io/en/latest/#license) under [GPL-3.0-or-later](https://github.com/niklasf/python-chess/blob/master/LICENSE.txt). It supplies board representation, legal moves, PGN handling and UCI communication.
