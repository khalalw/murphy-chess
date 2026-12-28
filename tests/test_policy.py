"""Policy adapter tests use synthetic logits, no downloads or archived games."""

import hashlib

import chess
import numpy as np
import pyarrow as pa
import pytest

from blunder_predictor import policy


def test_tokens_follow_each_frames_mover_and_repeat_the_first():
    board = chess.Board()
    board.push_uci("e2e4")
    history, legal, own, other = policy.encode((board.fen(), chess.STARTING_FEN, ["e2e4"], 1111, 2222))
    tokens = policy._tokens([history])
    assert tokens.shape == (1, 64, 97) and tokens.dtype == np.float32
    assert not tokens[:, :, -1].any()
    frames = tokens[0, :, :96].reshape(64, 8, 12)
    for t in range(7):
        np.testing.assert_array_equal(frames[:, t], frames[:, 0])
        assert frames[chess.E2, t, 0] and frames[chess.E7, t, 6]
    assert frames[chess.E2, 7, 0] and frames[chess.E5, 7, 6]  # Black to move
    assert not frames[chess.E7, 7].any()
    assert legal["e7e5"] == 64 * chess.E2 + chess.E4
    assert (own, other) == (1111, 2222)


def test_seven_plies_only_and_mismatch_rejected():
    board = chess.Board()
    moves = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6".split()
    board.push_uci(moves[0])
    root = board.fen()
    for uci in moves[1:]:
        board.push_uci(uci)
    row = (board.fen(), root, moves, 1200, 1670)
    assert policy.encode(row) == policy.encode((board.fen(), root, moves[1:], 1200, 1670))
    with pytest.raises(ValueError, match="reconstruct"):
        policy.encode((root, root, moves, 1200, 1670))


def test_legal_promotion_indices_and_no_mass_on_impossible_moves():
    import torch

    board = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    rows = [policy.encode((b.fen(), b.fen(), [], 1200, 1777)) for b in (board, board.mirror())]
    for (_, moves, _, _), prefix in zip(rows, ("a7a8", "a2a1")):
        assert prefix not in moves
        assert [moves[prefix + x] for x in "qrbn"] == [4096, 4097, 4098, 4099]

    def fake_model(tokens, own, opponent):
        assert own.tolist() == [1200, 1200] and opponent.tolist() == [1777, 1777]
        logits = torch.zeros((2, 4352))
        logits[:, 0] = 10000  # invalid a1-a1
        logits[:, 4099] = 1
        return (logits,)

    for moves, probs in policy.distributions(fake_model, "cpu", rows):
        assert probs.sum() == pytest.approx(1)
        assert list(moves)[probs.argmax()].endswith("n")
        assert probs.max() == pytest.approx(np.e / (np.e + len(moves) - 1))


def test_policy_summaries_use_all_legal_moves_and_include_five_percent():
    top, gap, entropy, count = policy.summarize(np.array([0.05, 0.33, 0.6, 0.02, 0]))
    assert top == pytest.approx(0.60)
    assert gap == pytest.approx(0.27)
    p = np.array([0.05, 0.33, 0.6, 0.02])
    assert entropy == pytest.approx(-np.dot(p, np.log(p)))
    assert count == 3


def test_reference_gate_checks_probabilities_and_legal_keys(config):
    refs = [{"e2e4": 0.6, "d2d4": 0.4}]
    settings = config["policy"]
    predicted = [(refs[0], np.array([0.7, 0.3]))]
    assert not policy.compare(predicted, refs, settings)["passed"]
    with pytest.raises(ValueError, match="legal move set"):
        policy.compare([({"d2d4": 1}, np.array([1.0]))], refs, settings)


def test_asset_rejects_wrong_hash_before_loading(tmp_path):
    path = tmp_path / "fixture.pt"
    path.write_bytes(b"fixture")
    assert policy.asset(path, "unused", hashlib.sha256(b"fixture").hexdigest()) == path
    with pytest.raises(ValueError, match="SHA-256"):
        policy.asset(path, "unused", "0" * 64)


def test_policy_never_consumes_move_played_or_labels(config):
    table = pa.table({"fen": ["first", "second"], "history_fen": ["root", "root"],
                      "last_8_moves": [["e2e4"], ["d2d4"]], "rating": [1234, 1500],
                      "opponent_rating": [1555, 1350]})
    other = table.append_column("move_played", pa.array(["e7e5", "b8c6"]))
    other = other.append_column("mistake", pa.array([1, 0]))
    assert policy.INPUTS == table.column_names
    assert policy._rows(table) == policy._rows(other)
    key = policy.cache_key(table, config["policy"])
    assert key == policy.cache_key(other, config["policy"])
    assert key != policy.cache_key(table.take([1, 0]), config["policy"])
    assert key != policy.cache_key(table.set_column(4, "opponent_rating", pa.array([1555, 1300])),
                                  config["policy"])
