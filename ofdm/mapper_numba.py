"""Numba-accelerated mapper (drop-in replacement for mapper.py).

Uses @njit to JIT-compile map/demap loops for 10-50x speedup.
"""

from numba import njit
import numpy as np

__all__ = ["bpsk_map", "bpsk_demap", "qpsk_map", "qpsk_demap"]

@njit(cache=True)
def bpsk_map(bits: np.ndarray) -> np.ndarray:
    """Map bits to BPSK symbols (±1)."""
    n = len(bits)
    symbols = np.empty(n, dtype=np.complex128)
    for i in range(n):
        symbols[i] = 1.0 - 2.0 * bits[i]  # 0 -> +1, 1 -> -1
    return symbols

@njit(cache=True)
def bpsk_demap(symbols: np.ndarray) -> np.ndarray:
    """Hard demap BPSK symbols to bits."""
    n = len(symbols)
    bits = np.empty(n, dtype=np.int8)
    for i in range(n):
        bits[i] = 0 if symbols[i].real >= 0 else 1
    return bits

@njit(cache=True)
def qpsk_map(bits: np.ndarray) -> np.ndarray:
    """Map bit pairs to QPSK symbols ((±1±j)/√2)."""
    n = len(bits) // 2
    symbols = np.empty(n, dtype=np.complex128)
    for i in range(n):
        b0 = bits[2*i]
        b1 = bits[2*i + 1]
        re = 1.0 - 2.0 * b0
        im = 1.0 - 2.0 * b1
        symbols[i] = (re + 1j*im) / np.sqrt(2.0)
    return symbols

@njit(cache=True)
def qpsk_demap(symbols: np.ndarray) -> np.ndarray:
    """Hard demap QPSK symbols to bits."""
    n = len(symbols)
    bits = np.empty(n * 2, dtype=np.int8)
    for i in range(n):
        bits[2*i] = 0 if symbols[i].real >= 0 else 1
        bits[2*i + 1] = 0 if symbols[i].imag >= 0 else 1
    return bits