"""BPSK / QPSK symbol mapping (UR-08).

Normalisation convention: every constellation has unit average symbol
power, i.e. E[|X|^2] = 1. This is the single anchor from which the
Eb/N0 <-> SNR mapping in :mod:`ofdm.link` is derived; changing it here
would silently invalidate every BER curve.
"""

from __future__ import annotations

import numpy as np

from .config import Modulation

__all__ = ["constellation", "bits_to_symbols", "symbols_to_bits"]


def constellation(modulation: Modulation) -> np.ndarray:
    """Return the ordered constellation points for a modulation order."""
    if modulation is Modulation.BPSK:
        return np.array([1.0 + 0j, -1.0 + 0j])
    if modulation is Modulation.QPSK:
        return np.array(
            [
                (1 + 1j) / np.sqrt(2),
                (-1 + 1j) / np.sqrt(2),
                (1 - 1j) / np.sqrt(2),
                (-1 - 1j) / np.sqrt(2),
            ]
        )
    raise ValueError(f"unsupported modulation: {modulation}")


def bits_to_symbols(bits: np.ndarray, modulation: Modulation) -> np.ndarray:
    """Map a bit stream to complex symbols.

    The bit stream length must be a multiple of ``bits_per_symbol``; padding
    is the caller's responsibility because padding changes the payload
    length carried in the SIGNAL field.
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    bps = modulation.bits_per_symbol
    if bits.size % bps:
        raise ValueError(
            f"bit count {bits.size} is not a multiple of {bps} for {modulation.label}"
        )

    groups = bits.reshape(-1, bps)
    # Gray mapping: independent I and Q rails, 1 - 2*b
    rails = 1.0 - 2.0 * groups.astype(np.float64)
    scale = np.sqrt(bps)  # 1 for BPSK, sqrt(2) for QPSK -> unit average power
    if bps == 1:
        return (rails[:, 0] / scale).astype(np.complex128)
    return ((rails[:, 0] + 1j * rails[:, 1]) / scale).astype(np.complex128)


def symbols_to_bits(symbols: np.ndarray, modulation: Modulation) -> np.ndarray:
    """Hard-decision demapping (ER/T-04: no soft outputs, no FEC)."""
    symbols = np.asarray(symbols, dtype=np.complex128).ravel()
    if modulation is Modulation.BPSK:
        return (symbols.real < 0).astype(np.uint8)
    if modulation is Modulation.QPSK:
        i_bits = (symbols.real < 0).astype(np.uint8)
        q_bits = (symbols.imag < 0).astype(np.uint8)
        return np.stack([i_bits, q_bits], axis=1).ravel()
    raise ValueError(f"unsupported modulation: {modulation}")
