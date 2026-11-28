"""Channel estimation: LS accuracy, active-bin handling, NMSE definition."""

import numpy as np
import pytest

from ofdm.channel import ChannelConfig, ChannelMode, preset_taps, realize
from ofdm.config import Numerology
from ofdm.estimator import (
    estimate_channel,
    nmse,
    nmse_db,
    nmse_raw,
    residual_delay_samples,
    smooth_channel,
)
from ofdm.preamble import ltf_grid
from ofdm.subcarrier import DATA_BINS, N_FFT, PILOT_BINS, to_bins

NUM = Numerology()


def noisy_ltf(rng, snr_db, h_grid, n_symbols=2):
    """Simulate received LTF spectra for a known channel."""
    reference = ltf_grid(NUM)
    sigma2 = 10 ** (-snr_db / 10.0) * 52 / 64  # grid-domain noise variance
    noise = np.sqrt(sigma2 / 2) * (
        rng.standard_normal((n_symbols, N_FFT)) + 1j * rng.standard_normal((n_symbols, N_FFT))
    )
    return h_grid * reference * np.ones((n_symbols, 1)) + noise


def test_perfect_ltf_gives_exact_estimate():
    h = np.ones(N_FFT, dtype=np.complex128) * (0.7 - 0.3j)
    est = estimate_channel(np.stack([h * ltf_grid(NUM)]), NUM)
    active = np.abs(ltf_grid(NUM)) > 0
    np.testing.assert_allclose(est[active], h[active], atol=1e-12)


def test_estimate_matches_a_realised_channel():
    cfg = ChannelConfig(mode=ChannelMode.MULTIPATH, preset="epa", snr_db=100.0)
    rng = np.random.default_rng(0)
    real = realize(cfg, rng)
    h = real.frequency_response(NUM)
    est = estimate_channel(np.stack([h * ltf_grid(NUM)] * 2), NUM)
    active = np.abs(ltf_grid(NUM)) > 0
    np.testing.assert_allclose(est[active], h[active], atol=1e-10)


def test_estimate_error_decreases_with_snr():
    rng = np.random.default_rng(1)
    cfg = ChannelConfig(mode=ChannelMode.MULTIPATH, preset="epa")
    real = realize(cfg, rng)
    h = real.frequency_response(NUM)
    errors = []
    for snr_db in (0.0, 10.0, 20.0, 30.0):
        acc = []
        for _ in range(60):
            est = estimate_channel(noisy_ltf(rng, snr_db, h), NUM)
            acc.append(nmse(est, h))
        errors.append(np.mean(acc))
    assert errors == sorted(errors, reverse=True)


def test_nmse_is_inverse_snr_at_high_snr():
    """LS on two averaged LTFs: NMSE = sigma2_grid / 2 / mean|H|^2."""
    rng = np.random.default_rng(2)
    cfg = ChannelConfig(mode=ChannelMode.AWGN)
    h = realize(cfg, rng).frequency_response(NUM)
    snr_db = 20.0
    values = []
    for _ in range(200):
        est = estimate_channel(noisy_ltf(rng, snr_db, h), NUM)
        values.append(nmse(est, h))
    expected = 10 ** (-snr_db / 10.0) * 52 / 64 / 2
    assert np.mean(values) == pytest.approx(expected, rel=0.15)


def test_null_bins_are_not_estimated_from_noise():
    rng = np.random.default_rng(3)
    est = estimate_channel(noisy_ltf(rng, 10.0, np.ones(N_FFT, dtype=np.complex128)), NUM)
    # guard/DC bins are set to 1 by construction, never to noise/h
    assert np.allclose(est[0], 1.0)
    assert np.all(np.isfinite(est))


def test_smoothing_preserves_a_constant_channel():
    h = np.full(52, 0.7 + 0.1j, dtype=np.complex128)
    for width in (3, 5):
        np.testing.assert_allclose(smooth_channel(h, width), h)


def test_smoothing_reduces_estimation_noise():
    rng = np.random.default_rng(4)
    cfg = ChannelConfig(mode=ChannelMode.MULTIPATH, preset="epa")
    h = realize(cfg, rng).frequency_response(NUM)
    plain, smooth = [], []
    for _ in range(80):
        spectra = noisy_ltf(rng, 10.0, h)
        plain.append(nmse(estimate_channel(spectra, NUM), h))
        smooth.append(nmse(estimate_channel(spectra, NUM, smoothing=3), h))
    assert np.mean(smooth) < np.mean(plain)


def test_nmse_ignores_pilot_bins_by_default():
    h = np.ones(N_FFT, dtype=np.complex128)
    bad = h.copy()
    bad[PILOT_BINS] = 5.0
    # the data-bin metric is blind to pilot bins; the delay-compensated
    # variant adds only floating-point residue
    assert nmse_raw(bad, h) == 0.0
    assert nmse(bad, h) < 1e-20
    assert nmse(bad, h, bins=np.arange(N_FFT)) > 0.0


def test_nmse_db_is_the_log_of_nmse():
    h = np.ones(N_FFT, dtype=np.complex128)
    est = h * 1.1
    assert nmse_db(est, h) == pytest.approx(20 * np.log10(0.1), abs=1e-9)


def test_estimator_rejects_wrong_length():
    with pytest.raises(ValueError):
        estimate_channel(np.zeros(32, dtype=np.complex128), NUM)


def test_data_bins_and_pilot_bins_partition_the_active_set():
    assert len(DATA_BINS) + len(PILOT_BINS) == 52
    assert not set(np.asarray(DATA_BINS).tolist()) & set(np.asarray(PILOT_BINS).tolist())
    assert np.all(to_bins(range(-26, 0)) < 64)


# ------------------------------------------------- residual-delay handling
def test_residual_delay_is_recovered_from_a_linear_phase_ramp():
    rng = np.random.default_rng(7)
    h = rng.standard_normal(N_FFT) + 1j * rng.standard_normal(N_FFT)
    k = np.fft.fftfreq(N_FFT, 1.0 / N_FFT)
    for delta in (0.0, 0.5, 1.0, 3.4, -2.25):
        shifted = h * np.exp(-2j * np.pi * delta * k / N_FFT)
        assert residual_delay_samples(shifted, h) == pytest.approx(delta, abs=2e-3)


def test_delay_compensation_removes_the_timing_quantisation_penalty():
    """A one-sample window offset must not be reported as estimation error."""
    rng = np.random.default_rng(8)
    h = rng.standard_normal(N_FFT) + 1j * rng.standard_normal(N_FFT)
    k = np.fft.fftfreq(N_FFT, 1.0 / N_FFT)
    shifted = h * np.exp(-2j * np.pi * 1.0 * k / N_FFT)
    assert nmse_raw(shifted, h) > 1.0  # uncompensated: worse than useless
    assert nmse(shifted, h) < 1e-20      # compensated: exact


def test_delay_compensation_does_not_hide_a_scale_error():
    h = np.ones(N_FFT, dtype=np.complex128)
    assert nmse(2.0 * h, h) == pytest.approx(1.0, abs=1e-9)


def test_delay_compensation_does_not_remove_a_constant_phase_offset():
    """Only a *linear* phase is a timing offset; a common phase is real error."""
    rng = np.random.default_rng(9)
    h = rng.standard_normal(N_FFT) + 1j * rng.standard_normal(N_FFT)
    est = h * np.exp(1j * 0.3)
    assert nmse(est, h) == pytest.approx(nmse_raw(est, h), rel=1e-3)
    assert nmse(est, h) == pytest.approx(abs(np.exp(1j * 0.3) - 1.0) ** 2, rel=0.05)
