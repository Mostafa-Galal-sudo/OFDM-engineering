"""Subcarrier allocation map (802.11a-like, ERS ER-01).

Frequency layout for N = 64:
    DC null                  k = 0
    Guard nulls              k in [-32, -27] U [27, 31]     (11 bins)
    Pilots                   k in {-21, -7, 7, 21}          (4 bins)
    Data                     remaining 48 bins of [-26, 26]
    Total                    1 + 11 + 4 + 48 = 64

Sign convention: subcarrier index k in [-N/2, N/2-1] maps to FFT bin
``k % N``. This mapping is applied in exactly one place (:func:`to_bins`)
so that no other module re-implements it.
"""

from __future__ import annotations

import numpy as np

from .scrambler import pn_bits

__all__ = [
    "N_FFT",
    "DC_SUBCARRIER",
    "PILOT_SUBCARRIERS",
    "DATA_SUBCARRIERS",
    "NULL_SUBCARRIERS",
    "DATA_BINS",
    "PILOT_BINS",
    "NULL_BINS",
    "N_DATA",
    "N_PILOT",
    "N_ACTIVE",
    "to_bins",
    "allocate",
    "extract_data",
    "extract_pilots",
    "pilot_polarity",
]

N_FFT = 64
DC_SUBCARRIER = 0
PILOT_SUBCARRIERS: tuple[int, ...] = (-21, -7, 7, 21)

_all_subcarriers = range(-N_FFT // 2, N_FFT // 2)
DATA_SUBCARRIERS: tuple[int, ...] = tuple(
    k
    for k in _all_subcarriers
    if -26 <= k <= 26 and k != DC_SUBCARRIER and k not in PILOT_SUBCARRIERS
)
NULL_SUBCARRIERS: tuple[int, ...] = tuple(
    k
    for k in _all_subcarriers
    if k not in DATA_SUBCARRIERS and k not in PILOT_SUBCARRIERS
)

N_DATA = len(DATA_SUBCARRIERS)   # 48
N_PILOT = len(PILOT_SUBCARRIERS)  # 4
N_ACTIVE = N_DATA + N_PILOT       # 52


def to_bins(subcarriers) -> np.ndarray:
    """Map subcarrier indices (can be negative) to FFT bin indices."""
    return np.asarray([int(k) % N_FFT for k in subcarriers], dtype=np.int64)


DATA_BINS = to_bins(DATA_SUBCARRIERS)
PILOT_BINS = to_bins(PILOT_SUBCARRIERS)
NULL_BINS = to_bins(NULL_SUBCARRIERS)


def _validate_layout() -> None:
    bins = np.concatenate([DATA_BINS, PILOT_BINS, NULL_BINS])
    if bins.size != N_FFT or np.unique(bins).size != N_FFT:
        raise AssertionError("subcarrier layout does not partition the FFT grid")


_validate_layout()


def allocate(
    data_symbols: np.ndarray,
    pilot_values: np.ndarray | None = None,
) -> np.ndarray:
    """Build a frequency-domain grid from data and pilot values.

    Parameters
    ----------
    data_symbols : complex array of length 48, ordered by ``DATA_SUBCARRIERS``.
    pilot_values : complex array of length 4, ordered by ``PILOT_SUBCARRIERS``.
                   ``None`` means no pilots are inserted (used by LTF-only
                   channel estimation paths).

    Returns
    -------
    grid : complex array of length 64, nulls set to exactly zero.
    """
    data_symbols = np.asarray(data_symbols, dtype=np.complex128)
    if data_symbols.size != N_DATA:
        raise ValueError(f"expected {N_DATA} data symbols, got {data_symbols.size}")

    grid = np.zeros(N_FFT, dtype=np.complex128)
    grid[DATA_BINS] = data_symbols

    if pilot_values is not None:
        pilot_values = np.asarray(pilot_values, dtype=np.complex128)
        if pilot_values.size != N_PILOT:
            raise ValueError(f"expected {N_PILOT} pilots, got {pilot_values.size}")
        grid[PILOT_BINS] = pilot_values

    return grid


def extract_data(grid: np.ndarray) -> np.ndarray:
    """Recover the 48 data symbols from a grid (supports batched input)."""
    grid = np.asarray(grid, dtype=np.complex128)
    if grid.shape[-1] != N_FFT:
        raise ValueError(f"expected a {N_FFT}-bin grid, got {grid.shape[-1]}")
    return grid[..., DATA_BINS]


def extract_pilots(grid: np.ndarray) -> np.ndarray:
    """Recover the 4 pilot symbols from a grid (supports batched input)."""
    grid = np.asarray(grid, dtype=np.complex128)
    if grid.shape[-1] != N_FFT:
        raise ValueError(f"expected a {N_FFT}-bin grid, got {grid.shape[-1]}")
    return grid[..., PILOT_BINS]


def pilot_polarity(n_symbols: int, seed: int = 0b1111111) -> np.ndarray:
    """Per-symbol pilot polarity p_n in {+1, -1}, 802.11a convention.

    The sequence is the x^7 + x^4 + 1 LFSR initialised to all ones; the
    scrambled bit b_n maps to p_n = 1 - 2*b_n.
    """
    if n_symbols < 0:
        raise ValueError("n_symbols must be non-negative")
    return 1.0 - 2.0 * pn_bits(int(n_symbols), seed).astype(np.float64)
