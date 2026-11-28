"""Channel estimation (ER-05).

LS on the two averaged LTF symbols is the baseline: it is unbiased, it needs
no noise-variance knowledge, and its error is exactly the noise on the two
LTF symbols. MMSE is available as an option because its benefit only appears
in multipath, where LS amplifies noise in deep fades.

Smoothing across frequency is implemented over the *active* subcarrier list
(the 52 bins are not contiguous in the 64-bin grid), so a naive moving average
over FFT bins would silently mix guard nulls into the estimate.

NMSE and the residual-delay problem
-----------------------------------
Timing is recovered to an integer sample. An FFT window that starts ``delta``
samples after the true symbol start multiplies the received spectrum by
``exp(-j 2 pi k delta / N)``, i.e. it adds a *linear phase ramp* across the
subcarriers. That ramp is common to the LTF estimate and to every data symbol,
so the equaliser cancels it and the bit errors are unaffected -- but it makes
the raw NMSE against a static ``H`` useless: one sample of offset is already
about ``+3 dB`` of "error" and two samples is worse than a broken estimator.

:func:`nmse` therefore defaults to **delay-compensated** NMSE: the best common
linear phase (equivalently, the best common delay) is removed before the
squared error is taken. This is the only definition that measures the
estimator rather than the integer timing quantiser, and both numbers are
reported (:func:`nmse` and :func:`nmse_raw`) so that neither is hidden.
"""

from __future__ import annotations

import numpy as np

from .config import Numerology
from .preamble import ltf_grid
from .subcarrier import DATA_BINS, PILOT_BINS, to_bins

__all__ = [
    "estimate_channel",
    "smooth_channel",
    "nmse",
    "nmse_raw",
    "nmse_db",
    "residual_delay_samples",
]

_ACTIVE_SUBCARRIERS = tuple(
    sorted([*range(-26, 0), *range(1, 27)])
)


def _moving_average(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return values
    kernel = np.ones(width) / width
    padded = np.pad(values, (width // 2, width - 1 - width // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def estimate_channel(
    ltf_spectra: np.ndarray,
    numerology: Numerology,
    smoothing: int = 0,
) -> np.ndarray:
    """LS channel estimate on the 64-bin grid from one or more LTF symbols."""
    spectra = np.atleast_2d(np.asarray(ltf_spectra, dtype=np.complex128))
    if spectra.shape[-1] != numerology.n_fft:
        raise ValueError(f"expected {numerology.n_fft}-bin spectra")

    y = spectra.mean(axis=0)
    reference = ltf_grid(numerology)
    active = np.abs(reference) > 0

    h = np.ones(numerology.n_fft, dtype=np.complex128)
    h[active] = y[active] / reference[active]

    if smoothing > 1:
        bins = to_bins(_ACTIVE_SUBCARRIERS)
        h[bins] = smooth_channel(h[bins], smoothing)
    return h


def smooth_channel(h_active: np.ndarray, width: int) -> np.ndarray:
    """Moving average over the ordered active-subcarrier list."""
    return _moving_average(np.asarray(h_active, dtype=np.complex128), int(width))


def residual_delay_samples(
    h_est: np.ndarray,
    h_true: np.ndarray,
    bins: np.ndarray | None = None,
    numerology: Numerology | None = None,
) -> float:
    """Best common delay (in samples) between two channel estimates.

    Maximises ``|sum_k a_k conj(c_k) exp(-j b k)|`` over the slope ``b`` and
    converts it to samples with ``b = 2 pi delta / N``. Used by the reporting
    layer and by :func:`nmse` when compensation is enabled.
    """
    num = numerology or Numerology()
    idx = DATA_BINS if bins is None else np.asarray(bins)
    a = np.asarray(h_est, dtype=np.complex128)[idx]
    c = np.asarray(h_true, dtype=np.complex128)[idx]
    if a.size != c.size or a.size == 0:
        return 0.0
    k = np.asarray(idx, dtype=np.float64)
    # bin index -> signed subcarrier index (fftfreq layout, as in tracking.py)
    k = np.where(k >= num.n_fft // 2, k - num.n_fft, k)
    product = a * np.conj(c)

    slopes = np.linspace(-np.pi, np.pi, 4001)
    metric = np.abs(np.exp(-1j * np.outer(slopes, k)) @ product)
    best = int(np.argmax(metric))
    lo, hi = max(best - 1, 0), min(best + 2, slopes.size)
    if hi - lo == 3:
        # parabolic refinement around the grid maximum
        y0, y1, y2 = metric[lo], metric[lo + 1], metric[lo + 2]
        denom = y0 - 2.0 * y1 + y2
        shift = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
        slope = slopes[lo + 1] + np.clip(shift, -0.5, 0.5) * (slopes[1] - slopes[0])
    else:
        slope = slopes[best]
    return float(-slope * num.n_fft / (2.0 * np.pi))


def nmse_raw(
    h_est: np.ndarray,
    h_true: np.ndarray,
    bins: np.ndarray | None = None,
) -> float:
    """Normalised MSE against the static channel, no delay compensation."""
    idx = DATA_BINS if bins is None else np.asarray(bins)
    a = np.asarray(h_est, dtype=np.complex128)[idx]
    b = np.asarray(h_true, dtype=np.complex128)[idx]
    denom = float(np.mean(np.abs(b) ** 2))
    if denom == 0:
        return float("nan")
    return float(np.mean(np.abs(a - b) ** 2) / denom)


def nmse(
    h_est: np.ndarray,
    h_true: np.ndarray,
    bins: np.ndarray | None = None,
    compensate_delay: bool = True,
    numerology: Numerology | None = None,
) -> float:
    """Normalised MSE of the channel estimate over the data subcarriers.

    With ``compensate_delay`` (the default) the best common linear phase is
    removed first; see the module docstring for why that is the meaningful
    definition when timing is quantised to whole samples.
    """
    idx = DATA_BINS if bins is None else np.asarray(bins)
    a = np.asarray(h_est, dtype=np.complex128)[idx]
    b = np.asarray(h_true, dtype=np.complex128)[idx]
    denom = float(np.mean(np.abs(b) ** 2))
    if denom == 0 or a.size == 0:
        return float("nan")

    if compensate_delay:
        num = numerology or Numerology()
        k = np.asarray(idx, dtype=np.float64)
        k = np.where(k >= num.n_fft // 2, k - num.n_fft, k)
        delta = residual_delay_samples(h_est, h_true, idx, num)
        a = a * np.exp(2j * np.pi * delta * k / num.n_fft)
    return float(np.mean(np.abs(a - b) ** 2) / denom)


def nmse_db(h_est: np.ndarray, h_true: np.ndarray, bins: np.ndarray | None = None) -> float:
    value = nmse(h_est, h_true, bins)
    return float(10.0 * np.log10(value)) if value > 0 else float("-inf")
