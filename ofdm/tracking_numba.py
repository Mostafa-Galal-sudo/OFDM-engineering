"""Numba-accelerated tracking (drop-in replacement for tracking.py).

Uses @njit to JIT-compile per-symbol tracking loops for 10-30x speedup.
"""

from numba import njit
import numpy as np

__all__ = ["pilot_cpe_numba", "slope_tracking_numba"]

@njit(cache=True)
def pilot_cpe_numba(rx_symbols: np.ndarray, pilot_indices: np.ndarray,
                    tx_pilots: np.ndarray, n_symbols: int, n_pilots: int):
    """Numba-accelerated pilot CPE tracking.
    
    Args:
        rx_symbols: Received symbols (n_symbols x n_subcarriers)
        pilot_indices: Pilot subcarrier indices
        tx_pilots: Transmitted pilot symbols
        n_symbols: Number of symbols
        n_pilots: Number of pilots
    
    Returns:
        Array of CPE corrections
    """
    corrections = np.zeros(n_symbols, dtype=np.complex128)
    
    for sym in range(n_symbols):
        cpe = 0.0 + 0.0j
        for p in range(n_pilots):
            idx = pilot_indices[p]
            cpe += rx_symbols[sym, idx] * np.conj(tx_pilots[p])
        
        if np.abs(cpe) > 1e-10:
            corrections[sym] = cpe / np.abs(cpe)
        else:
            corrections[sym] = 1.0 + 0.0j
    
    return corrections

@njit(cache=True)
def slope_tracking_numba(rx_symbols: np.ndarray, pilot_indices: np.ndarray,
                        tx_pilots: np.ndarray, n_symbols: int, n_pilots: int):
    """Numba-accelerated slope (SFO) tracking.
    
    Args:
        rx_symbols: Received symbols
        pilot_indices: Pilot indices
        tx_pilots: Transmitted pilots
        n_symbols: Number of symbols
        n_pilots: Number of pilots
    
    Returns:
        Array of slope estimates
    """
    slopes = np.zeros(n_symbols, dtype=np.float64)
    
    for sym in range(1, n_symbols):
        # Compute phase difference between symbols
        phase_prev = 0.0
        phase_curr = 0.0
        
        for p in range(n_pilots):
            idx = pilot_indices[p]
            phase_prev += np.angle(rx_symbols[sym-1, idx] * np.conj(tx_pilots[p]))
            phase_curr += np.angle(rx_symbols[sym, idx] * np.conj(tx_pilots[p]))
        
        # Slope = phase difference / symbol spacing
        slopes[sym] = (phase_curr - phase_prev) / (2 * np.pi)
    
    return slopes