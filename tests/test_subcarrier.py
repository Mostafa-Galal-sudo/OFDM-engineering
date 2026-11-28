"""Subcarrier layout invariants (ER-01)."""

import numpy as np
import pytest

from ofdm.subcarrier import (
    DATA_BINS,
    DATA_SUBCARRIERS,
    DC_SUBCARRIER,
    N_ACTIVE,
    N_DATA,
    N_FFT,
    N_PILOT,
    NULL_BINS,
    NULL_SUBCARRIERS,
    PILOT_BINS,
    PILOT_SUBCARRIERS,
    allocate,
    extract_data,
    extract_pilots,
    pilot_polarity,
    to_bins,
)


def test_counts_match_80211a():
    assert N_DATA == 48
    assert N_PILOT == 4
    assert N_ACTIVE == 52
    assert len(NULL_SUBCARRIERS) == 12
    assert N_DATA + N_PILOT + len(NULL_SUBCARRIERS) == N_FFT


def test_layout_partitions_the_grid():
    bins = np.concatenate([DATA_BINS, PILOT_BINS, NULL_BINS])
    assert bins.size == N_FFT
    assert np.unique(bins).size == N_FFT
    assert set(np.unique(bins)) == set(range(N_FFT))


def test_dc_and_guards_are_null():
    assert DC_SUBCARRIER in NULL_SUBCARRIERS
    for k in (-32, -31, -27, 27, 28, 31):
        assert k in NULL_SUBCARRIERS
    assert DC_SUBCARRIER not in DATA_SUBCARRIERS
    assert DC_SUBCARRIER not in PILOT_SUBCARRIERS


def test_pilots_are_where_the_standard_puts_them():
    assert PILOT_SUBCARRIERS == (-21, -7, 7, 21)
    assert set(DATA_SUBCARRIERS).isdisjoint(PILOT_SUBCARRIERS)
    assert len(set(DATA_SUBCARRIERS)) == N_DATA


def test_bin_mapping_handles_negative_indices():
    assert to_bins([-1])[0] == 63
    assert to_bins([-32])[0] == 32
    assert to_bins([31])[0] == 31


def test_allocate_extract_round_trip():
    rng = np.random.default_rng(7)
    data = rng.normal(size=N_DATA) + 1j * rng.normal(size=N_DATA)
    pilots = np.array([1.0, -1.0, 1.0, 1.0], dtype=np.complex128)

    grid = allocate(data, pilots)
    assert grid.shape == (N_FFT,)
    assert np.all(grid[NULL_BINS] == 0)

    np.testing.assert_allclose(extract_data(grid), data)
    np.testing.assert_allclose(extract_pilots(grid), pilots)


def test_allocate_rejects_wrong_sizes():
    with pytest.raises(ValueError):
        allocate(np.zeros(N_DATA - 1))
    with pytest.raises(ValueError):
        allocate(np.zeros(N_DATA), np.zeros(N_PILOT + 1))


def test_pilot_polarity_is_bpsk():
    p = pilot_polarity(200)
    assert p.shape == (200,)
    assert set(np.unique(p)).issubset({-1.0, 1.0})
    # a degenerate all-ones sequence would defeat its purpose
    assert np.count_nonzero(p < 0) > 50
