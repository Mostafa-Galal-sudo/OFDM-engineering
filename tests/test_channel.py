"""Channel models: presets, Rayleigh taps, power normalisation, AWGN accuracy."""

import numpy as np
import pytest

from ofdm.channel import (
    PRESETS,
    add_awgn,
    apply_channel,
    apply_tdl,
    channel_powers,
    jakes_gains,
    preset_taps,
    realize,
)
from ofdm.config import ChannelConfig, ChannelMode, Numerology


@pytest.fixture
def num():
    return Numerology()


def periodic_tone(n=1024, cycles=50, fs=20e6):
    """A tone with an integer number of cycles in the record (exactly periodic)."""
    f = cycles * fs / n
    return np.exp(2j * np.pi * f * np.arange(n) / fs)


def test_presets_are_normalised():
    for name in PRESETS:
        delays, powers = preset_taps(name)
        assert delays.size == powers.size
        assert np.all(delays >= 0)
        assert powers.sum() == pytest.approx(1.0)


def test_epa_fits_inside_the_cp_eva_does_not(num):
    delays_epa, _ = preset_taps("epa")
    delays_eva, _ = preset_taps("eva")
    assert delays_epa.max() < num.t_cp
    assert delays_eva.max() > num.t_cp


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError):
        preset_taps("nope")


def test_awgn_mode_is_flat_and_deterministic(num):
    cfg = ChannelConfig(mode=ChannelMode.AWGN)
    delays, powers = channel_powers(cfg)
    np.testing.assert_allclose(delays, 0.0)
    np.testing.assert_allclose(powers, 1.0)
    rng = np.random.default_rng(0)
    real = realize(cfg, rng)
    h = real.frequency_response(num)
    np.testing.assert_allclose(h, 1.0)


def test_rayleigh_taps_have_expected_power(num):
    cfg = ChannelConfig(mode=ChannelMode.MULTIPATH, preset="epa")
    rng = np.random.default_rng(1)
    powers = []
    for _ in range(400):
        real = realize(cfg, rng)
        powers.append(np.abs(real.frequency_response(num)[0]) ** 2)  # DC bin
    assert np.mean(powers) == pytest.approx(1.0, rel=0.12)


def test_single_tap_deterministic_is_identity():
    rng = np.random.default_rng(2)
    x = rng.normal(size=512) + 1j * rng.normal(size=512)
    y = apply_tdl(x, np.array([0.0]), np.array([1.0 + 0j]), 20e6, 0.0, rng)
    np.testing.assert_allclose(y, x, atol=1e-10)


def test_tdl_delays_a_periodic_tone():
    fs = 20e6
    delay_samples = 3
    x = periodic_tone()
    rng = np.random.default_rng(3)
    y = apply_tdl(x, np.array([delay_samples / fs]), np.array([1.0 + 0j]), fs, 0.0, rng)
    np.testing.assert_allclose(y[delay_samples:], x[:-delay_samples], atol=1e-6)


def test_tdl_preserves_power_on_average():
    cfg = ChannelConfig(mode=ChannelMode.MULTIPATH, preset="epa")
    rng = np.random.default_rng(4)
    n = 2048
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    x /= np.sqrt(np.mean(np.abs(x) ** 2))
    powers = []
    for _ in range(120):
        real = realize(cfg, rng)
        y = apply_tdl(x, real.delays, real.gains, 20e6, 0.0, rng)
        powers.append(np.mean(np.abs(y) ** 2))
    assert np.mean(powers) == pytest.approx(1.0, rel=0.12)


def test_awgn_snr_is_accurate():
    rng = np.random.default_rng(5)
    n = 400_000
    x = np.ones(n, dtype=np.complex128)
    for snr_db in (0.0, 10.0, 20.0):
        y = add_awgn(x, snr_db, rng)
        noise = y - x
        measured = 10 * np.log10(1.0 / np.mean(np.abs(noise) ** 2))
        assert measured == pytest.approx(snr_db, abs=0.1)


def test_doppler_has_unit_power():
    rng = np.random.default_rng(6)
    g = jakes_gains(np.arange(50_000) / 20e6, 12.0, rng)
    assert np.mean(np.abs(g) ** 2) == pytest.approx(1.0, rel=1e-9)
    assert np.std(np.abs(g)) > 0.0


def test_apply_channel_contract(num):
    cfg = ChannelConfig(mode=ChannelMode.MULTIPATH, snr_db=100.0, preset="epa")
    rng = np.random.default_rng(7)
    x = np.zeros(4096, dtype=np.complex128)
    x[0] = 1.0
    y, true_h, real = apply_channel(x, cfg, num, rng)
    assert y.shape == x.shape
    assert true_h.shape == (num.n_fft,)
    np.testing.assert_allclose(true_h, real.frequency_response(num))
