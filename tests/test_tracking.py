"""Pilot-based phase tracking: recovery of a known common phase and slope."""

import numpy as np
import pytest

from ofdm.config import Numerology
from ofdm.subcarrier import N_FFT, PILOT_BINS, PILOT_SUBCARRIERS, pilot_polarity
from ofdm.tracking import (
    SUBCARRIER_ORDER,
    apply_phase_correction,
    phase_correction,
    pilot_phase,
)

NUM = Numerology()
SUB = np.asarray(PILOT_SUBCARRIERS, dtype=np.float64)


def make_observation(a, b, polarity=1.0, h=None, rng=None, sigma2=0.0):
    """Pilot observations of h * polarity * exp(j(a + b k)) plus optional noise."""
    if h is None:
        h = np.ones(4, dtype=np.complex128) * (0.9 - 0.4j)
    clean = h * polarity * np.exp(1j * (a + b * SUB))
    if rng is not None and sigma2 > 0:
        clean = clean + np.sqrt(sigma2 / 2) * (
            rng.standard_normal(4) + 1j * rng.standard_normal(4)
        )
    return clean, h


def test_no_phase_error_is_estimated_as_zero():
    y, h = make_observation(0.0, 0.0)
    est = pilot_phase(y, h)
    assert est.intercept == pytest.approx(0.0, abs=1e-9)
    assert est.slope == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("a", [-2.9, -1.0, -0.2, 0.0, 0.35, 1.2, 3.0])
def test_common_phase_is_recovered(a):
    y, h = make_observation(a, 0.0)
    est = pilot_phase(y, h, fit_slope=False)
    assert est.intercept == pytest.approx(a, abs=1e-9)


def test_slope_is_recovered():
    y, h = make_observation(0.2, 0.01)
    est = pilot_phase(y, h, fit_slope=True)
    assert est.intercept == pytest.approx(0.2, abs=1e-9)
    assert est.slope == pytest.approx(0.01, abs=1e-12)


def test_negative_polarity_is_honoured():
    y, h = make_observation(0.4, 0.0, polarity=-1.0)
    est = pilot_phase(y, h, reference=-1.0, fit_slope=False)
    assert est.intercept == pytest.approx(0.4, abs=1e-9)
    # ignoring the polarity flips the sign of the estimate by pi
    wrong = pilot_phase(y, h, reference=1.0, fit_slope=False)
    assert abs(abs(wrong.intercept) - np.pi) < 0.5


def test_estimation_noise_falls_with_snr():
    rng = np.random.default_rng(0)
    a = 0.3
    errors = []
    for snr_db in (0.0, 10.0, 20.0):
        sigma2 = 10 ** (-snr_db / 10.0)
        acc = []
        for _ in range(400):
            y, h = make_observation(a, 0.0, rng=rng, sigma2=sigma2)
            acc.append(abs(pilot_phase(y, h, fit_slope=False).intercept - a))
        errors.append(np.mean(acc))
    assert errors[0] > errors[1] > errors[2]


def test_fit_residual_is_small_for_a_consistent_observation():
    y, h = make_observation(0.2, 0.005)
    est = pilot_phase(y, h, fit_slope=True)
    assert est.residual < 1e-18


def test_correction_is_the_inverse_rotation():
    est = pilot_phase(*make_observation(0.6, 0.02))
    corr = phase_correction(est)
    bins = PILOT_BINS
    k = SUBCARRIER_ORDER[bins]
    np.testing.assert_allclose(
        np.angle(corr[bins]), -(est.intercept + est.slope * k), atol=1e-12
    )
    assert corr.shape == (N_FFT,)


def test_apply_correction_removes_a_known_rotation():
    rng = np.random.default_rng(1)
    grid = rng.standard_normal(N_FFT) + 1j * rng.standard_normal(N_FFT)
    polarity = float(pilot_polarity(1)[0])
    grid[PILOT_BINS] = polarity  # pilots carry a known value, not random data
    a, b = 0.45, -0.03
    rotated = grid * np.exp(1j * (a + b * SUBCARRIER_ORDER))
    est = pilot_phase(
        rotated[PILOT_BINS],
        np.ones(4, dtype=np.complex128),
        reference=polarity,
        fit_slope=True,
    )
    recovered = apply_phase_correction(rotated, est)
    np.testing.assert_allclose(recovered, grid, atol=1e-9)


def test_length_validation():
    with pytest.raises(ValueError):
        pilot_phase(np.ones(3), np.ones(3))
    with pytest.raises(ValueError):
        apply_phase_correction(np.ones(32, dtype=np.complex128), pilot_phase(np.ones(4), np.ones(4)))
