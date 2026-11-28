"""Impairment models: bypass behaviour, power preservation, direction of effect."""

import numpy as np
import pytest

from ofdm.impairments import (
    apply_cfo,
    apply_iq_imbalance,
    apply_pa,
    apply_phase_noise,
    apply_sfo,
    apply_timing,
    fractional_delay,
)


def tone(n=1024, f=1e6, fs=20e6):
    return np.exp(2j * np.pi * f * np.arange(n) / fs)


def test_fractional_delay_is_identity_at_zero():
    x = tone()
    np.testing.assert_allclose(fractional_delay(x, 0.0), x)


def test_fractional_delay_is_exact_for_band_limited_signals():
    # A windowed-sinc interpolator is exact for in-band content and wrong for
    # out-of-band content; the transmit signal only occupies +/-8.125 MHz of a
    # 20 MHz grid, so the in-band property is the one that matters.
    n = 2048
    tau = 0.37
    fs = 20e6
    rng = np.random.default_rng(1)
    freqs = rng.uniform(-0.7, 0.7, 8) * fs / 2
    phases = rng.uniform(0, 2 * np.pi, 8)
    t = np.arange(n) / fs
    x = np.sum(np.exp(1j * (2 * np.pi * freqs[None, :] * t[:, None] + phases[None, :])), axis=1)
    expected = np.sum(
        np.exp(1j * (2 * np.pi * freqs[None, :] * (t[:, None] - tau / fs) + phases[None, :])),
        axis=1,
    )
    y = fractional_delay(x, tau)
    core = slice(200, n - 200)  # ignore edge transients
    err = np.abs(y[core] - expected[core]).max() / np.abs(expected).max()
    assert err < 1e-4, f"interpolator error {err:.2e}"


def test_integer_timing_shift_zero_fills():
    x = tone(n=256)
    y = apply_timing(x, 4.0)
    np.testing.assert_allclose(y[:4], 0.0)
    np.testing.assert_allclose(y[4:], x[:-4], atol=1e-9)


def test_negative_timing_is_rejected():
    with pytest.raises(ValueError):
        apply_timing(tone(), -1.0)


def test_cfo_produces_expected_phase_advance():
    fs = 20e6
    cfo = 10e3
    x = np.ones(1000, dtype=np.complex128)
    y = apply_cfo(x, cfo, fs)
    expected = np.exp(2j * np.pi * cfo * np.arange(1000) / fs)
    np.testing.assert_allclose(y, expected)


def test_cfo_zero_is_bypass():
    x = tone()
    np.testing.assert_array_equal(apply_cfo(x, 0.0, 20e6), x)


def test_sfo_is_a_true_bypass_at_zero():
    x = tone(n=4096)
    np.testing.assert_array_equal(apply_sfo(x, 0.0, 20e6), x)


def realised_ppm(ppm, f=1e6, fs=20e6, n=20_000):
    """Measure the realised clock-offset ratio back from a tone's phase ramp."""
    x = np.exp(2j * np.pi * f * np.arange(n) / fs)
    y = apply_sfo(x, ppm, fs)
    phase = np.unwrap(np.angle(y))
    slope = np.polyfit(np.arange(64, n - 64), phase[64 : n - 64], 1)[0]
    return (slope * fs / (2 * np.pi) - f) / f * 1e6


@pytest.mark.parametrize("ppm", [-200.0, -50.0, 50.0, 200.0, 1000.0])
def test_sfo_realises_the_requested_ratio(ppm):
    """Regression: the old resample-based model quantised to 1/n (~460 ppm)."""
    assert realised_ppm(ppm) == pytest.approx(ppm, rel=1e-3)


def test_sfo_preserves_record_length_and_power():
    x = tone(n=5000)
    for ppm in (50.0, 200.0):
        y = apply_sfo(x, ppm, 20e6)
        assert y.size == x.size
        assert np.mean(np.abs(y) ** 2) == pytest.approx(
            np.mean(np.abs(x) ** 2), rel=1e-2
        )


def test_sfo_rejects_a_negative_power_of_ten_ratio():
    with pytest.raises(ValueError):
        apply_sfo(tone(n=64), -1e6, 20e6)


def test_phase_noise_variance_grows_with_time():
    # A Wiener process has E[phi(n)^2] = n * sigma^2, so the ensemble variance
    # at a late index must exceed the variance at an early index.
    n = 4000
    trials = 300
    rng = np.random.default_rng(1)
    early = np.empty(trials)
    late = np.empty(trials)
    for i in range(trials):
        y = apply_phase_noise(np.ones(n, dtype=np.complex128), 100.0, 20e6, rng)
        phase = np.unwrap(np.angle(y))
        early[i] = phase[200]
        late[i] = phase[3800]
    assert np.var(early) < np.var(late)
    np.testing.assert_array_equal(
        apply_phase_noise(np.ones(10, dtype=np.complex128), 0.0, 20e6, rng),
        np.ones(10, dtype=np.complex128),
    )


def test_iq_imbalance_is_bypass_at_zero():
    x = tone()
    np.testing.assert_array_equal(apply_iq_imbalance(x, 0.0, 0.0), x)


def test_iq_imbalance_creates_an_image():
    # a positive-frequency tone must produce a negative-frequency image
    fs, f = 20e6, 1e6
    x = tone(n=4096, f=f, fs=fs)
    y = apply_iq_imbalance(x, gain_db=1.0, phase_deg=5.0)
    spec = np.abs(np.fft.fftshift(np.fft.fft(y)))
    freqs = np.fft.fftshift(np.fft.fftfreq(y.size, 1 / fs))
    image = spec[np.argmin(np.abs(freqs + f))]
    wanted = spec[np.argmin(np.abs(freqs - f))]
    assert image > 0.01 * wanted


def test_pa_preserves_average_power():
    rng = np.random.default_rng(2)
    x = (rng.normal(size=8192) + 1j * rng.normal(size=8192)) / np.sqrt(2)
    for ibo in (0.0, 10.0, 20.0):
        y = apply_pa(x, ibo)
        assert np.mean(np.abs(y) ** 2) == pytest.approx(
            np.mean(np.abs(x) ** 2), rel=1e-9
        )


def test_pa_distortion_increases_with_overdrive():
    rng = np.random.default_rng(3)
    x = (rng.normal(size=8192) + 1j * rng.normal(size=8192)) / np.sqrt(2)

    def nmse(y):
        err = y - x
        return float(np.mean(np.abs(err) ** 2) / np.mean(np.abs(x) ** 2))

    assert nmse(apply_pa(x, 20.0)) < nmse(apply_pa(x, 5.0)) < nmse(apply_pa(x, -10.0))
