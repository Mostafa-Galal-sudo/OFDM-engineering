"""IFFT/FFT and cyclic-prefix core (ER-01)."""

import numpy as np
import pytest

from ofdm.config import Modulation, Numerology
from ofdm.mapper import bits_to_symbols
from ofdm.ofdm import (
    add_cp,
    demodulate,
    modulate,
    remove_cp,
    time_scale,
    unitary_fft,
    unitary_ifft,
)
from ofdm.subcarrier import N_ACTIVE, N_DATA, N_FFT, allocate


@pytest.fixture
def num():
    return Numerology()


def random_grid(rng, n_sym=1):
    """Unit-power QPSK data + unit-power pilots -> grid of unit-power symbols."""
    n_bits = n_sym * N_DATA * Modulation.QPSK.bits_per_symbol
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    data = bits_to_symbols(bits, Modulation.QPSK).reshape(n_sym, N_DATA)
    pilots = np.ones((n_sym, 4), dtype=np.complex128)
    return np.stack([allocate(d, p) for d, p in zip(data, pilots)])


def test_unitary_transform_round_trip(num):
    rng = np.random.default_rng(3)
    grid = rng.normal(size=N_FFT) + 1j * rng.normal(size=N_FFT)
    np.testing.assert_allclose(unitary_fft(unitary_ifft(grid, num), num), grid)


def test_transform_errors_on_wrong_length(num):
    with pytest.raises(ValueError):
        unitary_ifft(np.zeros(N_FFT - 1), num)
    with pytest.raises(ValueError):
        unitary_fft(np.zeros(N_FFT + 1), num)


def test_cp_is_a_copy_of_the_tail(num):
    rng = np.random.default_rng(4)
    x = rng.normal(size=N_FFT) + 1j * rng.normal(size=N_FFT)
    with_cp = add_cp(x, num)
    assert with_cp.size == num.n_samples_sym
    np.testing.assert_allclose(with_cp[: num.n_cp], x[-num.n_cp :])
    np.testing.assert_allclose(remove_cp(with_cp, num), x)


def test_symbol_length(num):
    grid = np.zeros(N_FFT, dtype=np.complex128)
    assert modulate(grid, num).size == 80


def test_modulate_demodulate_round_trip(num):
    rng = np.random.default_rng(5)
    grid = random_grid(rng, n_sym=8)
    recovered = demodulate(modulate(grid, num), num)
    np.testing.assert_allclose(recovered, grid, atol=1e-10)


def test_average_power_is_unity(num):
    rng = np.random.default_rng(6)
    grid = random_grid(rng, n_sym=500)
    samples = modulate(grid, num)
    power = np.mean(np.abs(samples) ** 2)
    assert power == pytest.approx(1.0, rel=0.02), f"average power {power}"


def test_time_scale_matches_active_ratio(num):
    assert time_scale(num.n_fft) == pytest.approx(np.sqrt(N_FFT / N_ACTIVE))


def test_demodulate_rejects_wrong_length(num):
    with pytest.raises(ValueError):
        demodulate(np.zeros(num.n_samples_sym + 1), num)
