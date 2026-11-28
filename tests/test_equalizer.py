"""Equalisers: ZF exactness, MMSE bias/variance trade-off, degenerate bins."""

import numpy as np
import pytest

from ofdm.equalizer import equalize, mmse, zf


def test_zf_inverts_a_flat_channel():
    y = np.array([1 + 1j, -0.5 + 0.2j])
    np.testing.assert_allclose(zf(y, np.full(2, 2.0 + 0j)), y / 2.0)


def test_zf_removes_a_known_phase():
    h = np.exp(1j * 0.7)
    x = np.array([1.0 + 1j, 0.3 - 0.9j])
    np.testing.assert_allclose(zf(h * x, np.full(2, h)), x, atol=1e-12)


def test_zf_is_identity_for_unit_channel():
    y = np.array([0.1 + 0.4j, -1.0 + 0.25j])
    np.testing.assert_allclose(zf(y, np.ones(2)), y)


def test_zero_gain_does_not_produce_nan_or_inf():
    out = zf(np.array([1.0 + 0j]), np.array([0.0 + 0j]))
    assert np.all(np.isfinite(out))


def test_zf_amplifies_noise_in_deep_fades():
    rng = np.random.default_rng(0)
    sigma2 = 0.01
    noise = np.sqrt(sigma2 / 2) * (
        rng.standard_normal(400_000) + 1j * rng.standard_normal(400_000)
    )
    deep = np.exp(1j * 0.3) * 0.05  # 26 dB fade
    zf_out = zf(deep * 1.0 + noise, np.full(noise.size, deep))
    mmse_out = mmse(deep * 1.0 + noise, np.full(noise.size, deep), sigma2)
    def mse(v):
        return np.mean(np.abs(v - 1.0) ** 2)
    assert mse(mmse_out) < mse(zf_out)


def test_mmse_approaches_zf_at_low_noise():
    y = np.array([1.0 + 0.5j])
    h = np.array([0.8 - 0.2j])
    np.testing.assert_allclose(mmse(y, h, 1e-12), zf(y, h), atol=1e-6)


def test_mmse_shrinks_towards_zero_in_noise_only_bins():
    h = np.array([0.01 + 0j])
    y = np.array([1.0 + 0j])
    out = mmse(y, h, sigma2=1.0)
    assert abs(out[0]) < abs(zf(y, h)[0])


def test_mmse_bias_vanishes_for_a_strong_channel():
    h = np.array([10.0 + 0j])
    np.testing.assert_allclose(mmse(np.array([10.0]), h, sigma2=0.1), [1.0], atol=0.01)


def test_mmse_rejects_negative_variance():
    with pytest.raises(ValueError):
        mmse(np.ones(2), np.ones(2), sigma2=-1.0)


def test_unbiasedness_of_zf_over_a_static_channel():
    """Averaged over noise, ZF must recover the transmitted symbol exactly."""
    rng = np.random.default_rng(1)
    h = 0.6 - 0.8j
    x = (1 + 1j) / np.sqrt(2)
    sigma2 = 0.05
    n = 200_000
    noise = np.sqrt(sigma2 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    out = zf(h * x + noise, np.full(n, h))
    assert abs(np.mean(out) - x) < 0.01


def test_dispatch_and_validation():
    y = np.ones(4)
    h = np.ones(4) * (1 + 0j)
    np.testing.assert_allclose(equalize(y, h, "zf"), zf(y, h))
    np.testing.assert_allclose(equalize(y, h, "mmse", 0.1), mmse(y, h, 0.1))
    with pytest.raises(ValueError):
        equalize(y, h, "ml")
