"""BPSK / QPSK mapping: constellation, power, Gray property, round trip."""

import numpy as np
import pytest

from ofdm.config import Modulation
from ofdm.mapper import bits_to_symbols, constellation, symbols_to_bits


def test_bpsk_constellation():
    points = constellation(Modulation.BPSK)
    np.testing.assert_allclose(points, [1.0, -1.0])
    assert np.mean(np.abs(points) ** 2) == pytest.approx(1.0)


def test_qpsk_constellation_has_unit_power():
    points = constellation(Modulation.QPSK)
    assert points.size == 4
    assert np.mean(np.abs(points) ** 2) == pytest.approx(1.0)
    # all four quadrants, one point each
    assert np.unique(np.sign(points.real)).size == 2
    assert np.unique(np.sign(points.imag)).size == 2


def test_qpsk_mapping_is_gray_coded():
    bits = np.array([0, 0, 1, 0, 0, 1, 1, 1], dtype=np.uint8)
    sym = bits_to_symbols(bits, Modulation.QPSK)
    expected = constellation(Modulation.QPSK)
    np.testing.assert_allclose(sym, expected)


def test_nearest_neighbours_differ_by_one_bit():
    points = constellation(Modulation.QPSK)
    for i, p in enumerate(points):
        for j, q in enumerate(points):
            if i >= j:
                continue
            if abs(p - q) < 1.5:  # adjacent, not diagonal
                bi = symbols_to_bits(np.array([p]), Modulation.QPSK)
                bj = symbols_to_bits(np.array([q]), Modulation.QPSK)
                assert np.count_nonzero(bi != bj) == 1


@pytest.mark.parametrize("mod", [Modulation.BPSK, Modulation.QPSK])
def test_mapping_round_trip(mod):
    rng = np.random.default_rng(11)
    n_bits = 4096
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    bits = bits[: n_bits - (n_bits % mod.bits_per_symbol)]
    sym = bits_to_symbols(bits, mod)
    np.testing.assert_array_equal(symbols_to_bits(sym, mod), bits)


@pytest.mark.parametrize("mod", [Modulation.BPSK, Modulation.QPSK])
def test_symbol_power_is_unity(mod):
    rng = np.random.default_rng(12)
    n = 5000 * mod.bits_per_symbol
    bits = rng.integers(0, 2, size=n, dtype=np.uint8)
    sym = bits_to_symbols(bits, mod)
    assert np.mean(np.abs(sym) ** 2) == pytest.approx(1.0, rel=0.02)


def test_bad_bit_count_is_rejected():
    with pytest.raises(ValueError):
        bits_to_symbols(np.zeros(5, dtype=np.uint8), Modulation.QPSK)
