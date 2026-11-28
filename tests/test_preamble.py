"""Preamble structure and SIGNAL field (ER-02)."""

import numpy as np
import pytest

from ofdm.config import Modulation, Numerology
from ofdm.preamble import (
    DATA_OFFSET,
    LTF_CP_SAMPLES,
    LTF_S1_OFFSET,
    PREAMBLE_SAMPLES,
    SIGNAL_OFFSET,
    STF_SAMPLES,
    STF_SUBCARRIERS,
    build_preamble,
    decode_signal_bits,
    ltf_grid,
    ltf_section,
    ltf_time,
    signal_bits,
    signal_symbol,
    stf_time,
)
from ofdm.subcarrier import N_FFT, to_bins


@pytest.fixture
def num():
    return Numerology()


def test_frame_offsets_are_consistent():
    assert STF_SAMPLES == 160
    assert LTF_CP_SAMPLES == 32
    assert LTF_S1_OFFSET == 192
    assert SIGNAL_OFFSET == 320
    assert DATA_OFFSET == 400
    assert PREAMBLE_SAMPLES == 320


def test_stf_has_twelve_nonzero_subcarriers():
    assert len(STF_SUBCARRIERS) == 12
    assert STF_SUBCARRIERS == (-24, -20, -16, -12, -8, -4, 4, 8, 12, 16, 20, 24)


def test_stf_time_is_periodic_and_unit_power(num):
    x = stf_time(num)
    assert x.size == 160
    assert np.allclose(x, np.roll(x, 16))
    assert np.mean(np.abs(x) ** 2) == pytest.approx(1.0)


def test_ltf_grid_is_bpsk_with_dc_null(num):
    grid = ltf_grid(num)
    active = np.abs(grid) > 0
    assert np.count_nonzero(active) == 52
    assert np.allclose(np.abs(grid[active]), 1.0)
    assert grid[0] == 0
    # the LTF occupies every used subcarrier except DC, including pilots
    used = [k for k in range(-26, 27) if k != 0]
    assert np.all(active[to_bins(used)])


def test_ltf_section_structure(num):
    section = ltf_section(num)
    assert section.size == 160
    s1, s2 = ltf_time(num)
    np.testing.assert_allclose(section[:32], s1[-32:])
    np.testing.assert_allclose(section[32:96], s1)
    np.testing.assert_allclose(section[96:160], s2)
    np.testing.assert_allclose(s1, s2)


def test_preamble_length(num):
    assert build_preamble(num).size == 320


@pytest.mark.parametrize("mod", [Modulation.BPSK, Modulation.QPSK])
@pytest.mark.parametrize("n_bytes", [1, 100, 1000, 4095])
def test_signal_field_round_trip(mod, n_bytes):
    bits = signal_bits(mod, n_bytes)
    assert bits.size == 24
    assert decode_signal_bits(bits) == (mod, n_bytes)


def test_signal_parity_detects_corruption():
    bits = signal_bits(Modulation.QPSK, 1000)
    corrupted = bits.copy()
    corrupted[5] ^= 1
    assert decode_signal_bits(corrupted) is None


def test_signal_field_rejects_out_of_range_length():
    with pytest.raises(ValueError):
        signal_bits(Modulation.QPSK, 4096)


def test_signal_symbol_length_and_power(num):
    x = signal_symbol(Modulation.QPSK, 1000, num)
    assert x.size == 80
    # the CP copies 16 samples whose instantaneous power differs from the
    # symbol average, so unity is approached but not exact per symbol
    assert np.mean(np.abs(x) ** 2) == pytest.approx(1.0, rel=0.03)
