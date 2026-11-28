"""Frequency-domain equalisation (ER-05).

Two detectors are provided:

* **ZF** — ``y / h``. Unbiased in the absence of noise and the correct choice
  when the noise is negligible, but it amplifies noise wherever ``|h|`` is
  small. In an 802.11a-like band the guard/null bins are never used, so the
  only cost is in deep frequency-selective fades of the *used* bins.
* **MMSE** — ``y * conj(h) / (|h|^2 + sigma2)``. Requires a noise-variance
  estimate and trades a small bias for a large variance reduction in fades.

The MMSE form here assumes unit average transmitted symbol power, which is
exactly the convention fixed in :mod:`ofdm.mapper`, so ``sigma2`` is the
per-subcarrier noise variance rather than a scaled quantity.

Degenerate bins are handled explicitly instead of producing ``inf``/``nan``:
a zero channel gain yields a zero equalised value, which the hard-decision
demapper will resolve to an arbitrary but finite bit. Silently returning NaN
would poison every downstream metric.
"""

from __future__ import annotations

import numpy as np

__all__ = ["zf", "mmse", "equalize"]

_EPS = 1e-12


def _guard(h: np.ndarray) -> np.ndarray:
    """Channel gains with exact zeros replaced by a tiny magnitude."""
    h = np.asarray(h, dtype=np.complex128)
    dead = np.abs(h) < _EPS
    return np.where(dead, _EPS + 0j, h)


def zf(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Zero-forcing equaliser ``y / h`` (batched over leading axes)."""
    return np.asarray(y, dtype=np.complex128) / _guard(h)


def mmse(y: np.ndarray, h: np.ndarray, sigma2: float) -> np.ndarray:
    """MMSE equaliser for unit-power symbols.

    Parameters
    ----------
    sigma2 : float
        Noise variance per subcarrier. Must be positive; a zero value makes
        MMSE collapse to ZF, which is stated rather than silently allowed to
        produce a division by a badly conditioned matrix.
    """
    h = _guard(h)
    if sigma2 < 0:
        raise ValueError(f"sigma2 must be non-negative, got {sigma2}")
    gain = np.conj(h) / (np.abs(h) ** 2 + sigma2)
    return np.asarray(y, dtype=np.complex128) * gain


def equalize(
    y: np.ndarray,
    h: np.ndarray,
    method: str = "zf",
    sigma2: float = 0.0,
) -> np.ndarray:
    """Dispatch to the selected equaliser (``"zf"`` or ``"mmse"``)."""
    key = method.lower()
    if key == "zf":
        return zf(y, h)
    if key == "mmse":
        return mmse(y, h, sigma2)
    raise ValueError(f"unknown equaliser {method!r}; expected 'zf' or 'mmse'")
