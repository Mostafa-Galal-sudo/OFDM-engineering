"""In-packet residual phase tracking from pilot subcarriers (UR-04).

Why this exists
---------------
Packet acquisition corrects the *bulk* CFO, but three effects remain and all
of them are slow drifts rather than constants:

* residual CFO after the fine estimate (a few hundred Hz at most),
* sampling frequency offset, which rotates each symbol by a slightly
  different amount,
* phase noise, whose realisation is a random walk through the packet.

All three look like ``exp(j * (a + b * k))`` on one symbol: a common phase
``a`` plus a linear-in-subcarrier slope ``b``. Estimating ``(a, b)`` on the
four pilot subcarriers and removing it on every symbol is the classic
802.11a pilot-tracking loop, and it is *data-aided*: the pilots are known,
so no decision feedback (and therefore no error propagation) is involved.

Estimator
---------
For pilot subcarrier ``k`` with known reference ``r_k`` (polarity times unit
amplitude) and channel estimate ``h_k``::

    z_k = y_k * conj(h_k) * conj(r_k)

whose angle is ``a + b*k`` up to noise. A weighted least-squares straight
line is fitted, weighted by ``|h_k|^2`` so that faded pilots contribute less.
``np.unwrap`` is applied first because the four pilots are 14 subcarriers
apart while an uncorrected slope can easily exceed ``pi`` between them.

The fit is measured against the number of pilots: with four points and a
two-parameter model, two degrees of freedom remain, and the returned
``residual`` is reported so a caller can detect a bad fit instead of
trusting it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .subcarrier import PILOT_BINS, PILOT_SUBCARRIERS, N_FFT

__all__ = [
    "SUBCARRIER_ORDER",
    "PhaseEstimate",
    "pilot_phase",
    "phase_correction",
    "apply_phase_correction",
]

_SUB = np.asarray(PILOT_SUBCARRIERS, dtype=np.float64)
_BINS = np.asarray(PILOT_BINS, dtype=np.int64)
# Subcarrier index of every FFT bin, in *bin* order. Bin b carries
# k = b for b < N/2 and k = b - N for b >= N/2 (numpy's fftfreq layout),
# which is not the same thing as arange(-N/2, N/2) indexed by bin.
SUBCARRIER_ORDER = np.fft.fftfreq(N_FFT, 1.0 / N_FFT)


@dataclass(frozen=True)
class PhaseEstimate:
    """Common phase (rad), linear slope (rad/subcarrier) and fit residual."""

    intercept: float
    slope: float
    residual: float


def pilot_phase(
    y: np.ndarray,
    h: np.ndarray,
    reference: np.ndarray | float = 1.0,
    fit_slope: bool = True,
) -> PhaseEstimate:
    """Estimate the residual phase error of one symbol from its pilots.

    Parameters
    ----------
    y : complex array, length 4
        Received pilot values, ordered by ``PILOT_SUBCARRIERS``.
    h : complex array, length 4
        Channel estimate at those same pilot bins.
    reference : complex array or scalar
        Transmitted pilot value(s); scalar means "the same value on all four"
        (which is the case: the polarity is common to the symbol).
    fit_slope : bool
        When ``False`` only the intercept is estimated (average phase), which
        is the lower-variance choice in pure AWGN.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    h = np.asarray(h, dtype=np.complex128).ravel()
    if y.size != _SUB.size or h.size != _SUB.size:
        raise ValueError(f"expected {_SUB.size} pilots, got y={y.size}, h={h.size}")

    ref = np.asarray(reference, dtype=np.complex128).ravel()
    if ref.size == 1:
        ref = np.full(y.size, ref[0], dtype=np.complex128)
    if ref.size != y.size:
        raise ValueError(f"reference must be scalar or length {y.size}")

    z = y * np.conj(h) * np.conj(ref)
    weights = np.abs(h) ** 2

    phases = np.unwrap(np.angle(z))
    if not fit_slope or weights.sum() <= 0:
        intercept = float(np.angle(np.sum(weights * np.exp(1j * phases))))
        return PhaseEstimate(intercept=intercept, slope=0.0, residual=0.0)

    # weighted least squares for (a, b) in phi ~ a + b * k
    w = weights / weights.sum()
    k_mean = float(np.sum(w * _SUB))
    p_mean = float(np.sum(w * phases))
    dk = _SUB - k_mean
    var = float(np.sum(w * dk**2))
    if var <= 1e-12:
        return PhaseEstimate(intercept=p_mean, slope=0.0, residual=0.0)
    slope = float(np.sum(w * dk * (phases - p_mean)) / var)
    intercept = p_mean - slope * k_mean
    model = intercept + slope * _SUB
    residual = float(np.sum(w * (phases - model) ** 2))
    return PhaseEstimate(intercept=intercept, slope=slope, residual=residual)


def phase_correction(estimate: PhaseEstimate) -> np.ndarray:
    """``exp(-j(a + b k))`` over the 64 bins, ready to multiply a grid."""
    return np.exp(-1j * (estimate.intercept + estimate.slope * SUBCARRIER_ORDER))


def apply_phase_correction(
    grid: np.ndarray,
    estimate: PhaseEstimate,
) -> np.ndarray:
    """De-rotate a single 64-bin grid (or a batch) by an estimate."""
    grid = np.asarray(grid, dtype=np.complex128)
    if grid.shape[-1] != N_FFT:
        raise ValueError(f"expected {N_FFT}-bin grid, got {grid.shape[-1]}")
    return grid * phase_correction(estimate)
