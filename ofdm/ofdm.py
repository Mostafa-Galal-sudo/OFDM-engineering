"""OFDM modulation core: unitary IFFT/FFT and cyclic prefix (ER-01).

Scaling convention
------------------
The transform pair is unitary:

    x = IDFT_unitary(X) * sqrt(N / N_active)
    X = DFT_unitary(x)  * sqrt(N_active / N)

so that a grid whose 52 active bins carry unit average power produces a
time-domain signal with unit average sample power. Every SNR figure in this
project is referenced to that convention. The scale factor is applied
globally to a whole frame, never per symbol, because per-symbol
normalisation would destroy the PAPR distribution (ER-06).
"""

from __future__ import annotations

import numpy as np

from .config import Numerology
from .subcarrier import N_ACTIVE

__all__ = [
    "unitary_ifft",
    "unitary_fft",
    "add_cp",
    "remove_cp",
    "modulate",
    "demodulate",
    "time_scale",
]


def time_scale(n_fft: int) -> float:
    """Global amplitude scale that yields unit average sample power."""
    return float(np.sqrt(n_fft / N_ACTIVE))


def unitary_ifft(grid: np.ndarray, numerology: Numerology) -> np.ndarray:
    """Unitary inverse DFT along the last axis (no power normalisation)."""
    grid = np.asarray(grid, dtype=np.complex128)
    if grid.shape[-1] != numerology.n_fft:
        raise ValueError(
            f"grid last axis must be {numerology.n_fft}, got {grid.shape[-1]}"
        )
    return np.fft.ifft(grid, axis=-1) * np.sqrt(numerology.n_fft)


def unitary_fft(samples: np.ndarray, numerology: Numerology) -> np.ndarray:
    """Unitary forward DFT along the last axis (inverse of :func:`unitary_ifft`)."""
    samples = np.asarray(samples, dtype=np.complex128)
    if samples.shape[-1] != numerology.n_fft:
        raise ValueError(
            f"samples last axis must be {numerology.n_fft}, got {samples.shape[-1]}"
        )
    return np.fft.fft(samples, axis=-1) / np.sqrt(numerology.n_fft)


def add_cp(samples: np.ndarray, numerology: Numerology) -> np.ndarray:
    """Prepend a copy of the last ``n_cp`` samples along the last axis."""
    samples = np.asarray(samples, dtype=np.complex128)
    if samples.shape[-1] != numerology.n_fft:
        raise ValueError(
            f"expected {numerology.n_fft} samples per symbol, got {samples.shape[-1]}"
        )
    return np.concatenate([samples[..., -numerology.n_cp :], samples], axis=-1)


def remove_cp(symbols: np.ndarray, numerology: Numerology) -> np.ndarray:
    """Strip the cyclic prefix along the last axis."""
    symbols = np.asarray(symbols, dtype=np.complex128)
    if symbols.shape[-1] != numerology.n_samples_sym:
        raise ValueError(
            f"expected {numerology.n_samples_sym} samples per symbol, "
            f"got {symbols.shape[-1]}"
        )
    return symbols[..., numerology.n_cp :]


def modulate(
    grid: np.ndarray,
    numerology: Numerology,
    normalize: bool = True,
) -> np.ndarray:
    """Frequency-domain grid(s) -> time-domain symbols with CP.

    Accepts a single grid ``(N,)`` or a batch ``(n_sym, N)``.
    """
    x = unitary_ifft(grid, numerology)
    if normalize:
        x = x * time_scale(numerology.n_fft)
    return add_cp(x, numerology)


def demodulate(
    symbols: np.ndarray,
    numerology: Numerology,
    normalize: bool = True,
) -> np.ndarray:
    """Time-domain symbols with CP -> frequency-domain grid(s)."""
    x = remove_cp(symbols, numerology)
    grid = unitary_fft(x, numerology)
    if normalize:
        grid = grid / time_scale(numerology.n_fft)
    return grid
