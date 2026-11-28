"""Numba-accelerated scrambler (drop-in replacement for scrambler.py).

Uses @njit to JIT-compile the LFSR loop for 20-100x speedup.
"""

from functools import lru_cache
from numba import njit
import numpy as np

__all__ = ["DEFAULT_SEED", "POLYNOMIAL", "pn_bits", "scramble", "descramble"]

POLYNOMIAL = (7, 4, 0)
LFSR_ORDER = 7
DEFAULT_SEED = 0b1011101

@njit(cache=True)
def _pn_bits_numba(n_bits: int, seed: int) -> np.ndarray:
    """JIT-compiled LFSR for S(x) = x^7 + x^4 + 1."""
    state = np.zeros(LFSR_ORDER, dtype=np.uint8)
    # Expand seed
    for i in range(LFSR_ORDER):
        state[i] = (seed >> (LFSR_ORDER - 1 - i)) & 1
    
    out = np.empty(n_bits, dtype=np.uint8)
    for i in range(n_bits):
        new_bit = state[0] ^ state[3]
        out[i] = new_bit
        # Shift state
        for j in range(LFSR_ORDER - 1):
            state[j] = state[j + 1]
        state[LFSR_ORDER - 1] = new_bit
    
    return out

def pn_bits(n_bits: int, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Return n_bits of the LFSR sequence as uint8 (0/1)."""
    if n_bits < 0:
        raise ValueError("n_bits must be non-negative")
    return _pn_bits_numba(int(n_bits), int(seed))

def scramble(bits: np.ndarray, seed: int = DEFAULT_SEED) -> np.ndarray:
    """XOR the payload with the PN sequence."""
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.ndim != 1:
        raise ValueError("bits must be a 1-D array")
    return bits ^ pn_bits(bits.size, seed)

def descramble(bits: np.ndarray, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Inverse of scramble (identical XOR operation)."""
    return scramble(bits, seed)