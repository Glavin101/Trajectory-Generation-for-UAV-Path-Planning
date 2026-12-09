"""Tests for tokenizer.py: encode/decode roundtrip, PAD/MASK handling, cell_id math."""
import numpy as np
import pytest

from uav_path_planning.tokenizer import Tokenizer


@pytest.fixture
def tok():
    return Tokenizer(height=5, width=5, max_len=10)


class TestCellId:
    def test_cell_to_id(self, tok):
        assert tok._cell_id((0, 0)) == 0
        assert tok._cell_id((0, 4)) == 4
        assert tok._cell_id((1, 0)) == 5
        assert tok._cell_id((4, 4)) == 24

    def test_id_to_cell_roundtrip(self, tok):
        for r in range(5):
            for c in range(5):
                cid = tok._cell_id((r, c))
                rc = tok.cell_to_rc[cid]
                assert tuple(rc) == (r, c)


class TestVocabSize:
    def test_vocab_size(self, tok):
        assert tok.vocab_size == 27  # 5*5 + 2

    def test_mask_id(self, tok):
        assert tok.mask_id == 25

    def test_pad_id(self, tok):
        assert tok.pad_id == 26


class TestEncodeDecode:
    def test_roundtrip_simple(self, tok):
        path = [(0, 0), (1, 1), (2, 2)]
        tokens = tok.encode(path)
        decoded = tok.decode(tokens)
        assert decoded[0] == (0, 0)
        assert decoded[-1] == (2, 2)

    def test_start_goal_pinned(self, tok):
        path = [(3, 1), (4, 2)]
        tokens = tok.encode(path)
        assert tokens[tok.start_pos] == tok._cell_id((3, 1))
        assert tokens[tok.goal_pos] == tok._cell_id((4, 2))

    def test_interior_preserved(self, tok):
        path = [(0, 0), (1, 1), (2, 2), (3, 3)]
        tokens = tok.encode(path)
        decoded = tok.decode(tokens)
        assert decoded == path

    def test_pad_dropped_on_decode(self, tok):
        path = [(0, 0), (4, 4)]
        tokens = tok.encode(path)
        decoded = tok.decode(tokens)
        assert len(decoded) == 2
        assert decoded[0] == (0, 0)
        assert decoded[-1] == (4, 4)

    def test_mask_dropped_on_decode(self, tok):
        tokens = np.array([tok._cell_id((0, 0)), tok.mask_id, tok._cell_id((4, 4))] + [tok.pad_id] * 7)
        decoded = tok.decode(tokens)
        assert (0, 0) in decoded
        assert (4, 4) in decoded
        assert len(decoded) == 2

    def test_encode_output_shape(self, tok):
        path = [(0, 0), (1, 1)]
        tokens = tok.encode(path)
        assert tokens.shape == (tok.max_len,)
        assert tokens.dtype == np.int64

    def test_truncation_when_too_long(self, tok):
        """Interior waypoints beyond num_interior should be truncated."""
        long_path = [(0, 0)] + [(i, i) for i in range(1, 20)] + [(4, 4)]
        tokens = tok.encode(long_path)
        non_pad = (tokens != tok.pad_id).sum()
        assert non_pad <= tok.max_len

    def test_two_cell_path(self, tok):
        """Start and goal only, no interior."""
        path = [(0, 0), (4, 4)]
        tokens = tok.encode(path)
        decoded = tok.decode(tokens)
        assert decoded == path