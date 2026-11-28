"""Numba-accelerated rx pipeline (drop-in replacement for rx.py).

Uses @njit to JIT-compile receiver pipeline loops for 5-20x speedup.
"""

from numba import njit
import numpy as np

__all__ = ["rx_pipeline_numba", "demap_loop_numba"]

@njit(cache=True)
def rx_pipeline_numba(rx_symbols: np.ndarray, channel_est: np.ndarray,
                      n_symbols: int, n_subcarriers: int) -> np.ndarray:
    """Numba-accelerated receiver pipeline.
    
    Args:
        rx_symbols: Received symbols (n_symbols x n_subcarriers)
        channel_est: Channel estimate (n_subcarriers,)
        n_symbols: Number of symbols
        n_subcarriers: Number of subcarriers
    
    Returns:
        Equalized symbols (n_symbols x n_subcarriers)
    """
    eq_symbols = np.zeros((n_symbols, n_subcarriers), dtype=np.complex128)
    
    for sym in range(n_symbols):
        for sc in range(n_subcarriers):
            # ZF equalization
            if np.abs(channel_est[sc]) > 1e-10:
                eq_symbols[sym, sc] = rx_symbols[sym, sc] / channel_est[sc]
            else:
                eq_symbols[sym, sc] = rx_symbols[sym, sc]
    
    return eq_symbols

@njit(cache=True)
def demap_loop_numba(eq_symbols: np.ndarray, n_symbols: int, n_subcarriers: int,
                     mod_order: int) -> np.ndarray:
    """Numba-accelerated demapping loop.
    
    Args:
        eq_symbols: Equalized symbols
        n_symbols: Number of symbols
        n_subcarriers: Number of subcarriers
        mod_order: Modulation order (2=BPSK, 4=QPSK)
    
    Returns:
        Demapped bits
    """
    bits_per_symbol = 1 if mod_order == 2 else 2
    total_bits = n_symbols * n_subcarriers * bits_per_symbol
    bits = np.zeros(total_bits, dtype=np.int8)
    
    bit_idx = 0
    for sym in range(n_symbols):
        for sc in range(n_subcarriers):
            symbol = eq_symbols[sym, sc]
            if mod_order == 2:
                # BPSK
                bits[bit_idx] = 0 if symbol.real >= 0 else 1
                bit_idx += 1
            else:
                # QPSK
                bits[bit_idx] = 0 if symbol.real >= 0 else 1
                bits[bit_idx + 1] = 0 if symbol.imag >= 0 else 1
                bit_idx += 2
    
    return bits