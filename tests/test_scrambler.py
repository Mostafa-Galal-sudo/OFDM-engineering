"""Scrambler: involution, determinism, maximal-length period."""

import numpy as np
import pytest

from ofdm.scrambler import DEFAULT_SEED, descramble, pn_bits, scramble


def test_scramble_is_involutive():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, size=4096, dtype=np.uint8)
    for seed in (DEFAULT_SEED, 0b0000001, 0b1111111):
        np.testing.assert_array_equal(descramble(scramble(bits, seed), seed), bits)


def test_scrambler_is_not_identity():
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, size=4096, dtype=np.uint8)
    out = scramble(bits)
    assert np.count_nonzero(out != bits) > 1000


def test_scrambler_is_deterministic_per_seed():
    bits = np.zeros(512, dtype=np.uint8)
    np.testing.assert_array_equal(scramble(bits), scramble(bits))
    assert not np.array_equal(scramble(bits), scramble(bits, seed=0b1111111))


def test_pn_sequence_is_maximal_length():
    pn = pn_bits(254)
    np.testing.assert_array_equal(pn[:127], pn[127:254])
    assert set(np.unique(pn[:127])).issubset({0, 1})
    ones = int(pn[:127].sum())
    assert 60 <= ones <= 68, f"unbalanced sequence: {ones} ones in one period"


def test_pn_bits_shape_and_dtype():
    pn = pn_bits(10)
    assert pn.shape == (10,)
    assert pn.dtype == np.uint8


def test_all_zero_seed_is_rejected():
    with pytest.raises(ValueError):
        pn_bits(10, seed=0)
