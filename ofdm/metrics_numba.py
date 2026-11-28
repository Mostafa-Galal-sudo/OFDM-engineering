"""Numba-accelerated metrics (drop-in replacement for metrics.py).

Uses @njit to JIT-compile BER/EVM/PAPR calculation loops for 5-20x speedup.
"""

from numba import njit
import numpy as np

__all__ = ["ber_numba", "evm_numba", "papr_numba"]

@njit(cache=True)
def ber_numba(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    """Numba-accelerated BER calculation.
    
    Args:
        tx_bits: Transmitted bits
        rx_bits: Received bits
    
    Returns:
        Bit Error Rate
    """
    n = min(len(tx_bits), len(rx_bits))
    if n == 0:
        return 0.0
    
    errors = 0
    for i in range(n):
        if tx_bits[i] != rx_bits[i]:
            errors += 1
    
    return errors / n

@njit(cache=True)
def evm_numba(tx_symbols: np.ndarray, rx_symbols: np.ndarray) -> float:
    """Numba-accelerated EVM calculation.
    
    Args:
        tx_symbols: Transmitted symbols
        rx_symbols: Received symbols
    
    Returns:
        EVM in dB
    """
    n = min(len(tx_symbols), len(rx_symbols))
    if n == 0:
        return 0.0
    
    error_power = 0.0
    signal_power = 0.0
    
    for i in range(n):
        diff = tx_symbols[i] - rx_symbols[i]
        error_power += (diff.real**2 + diff.imag**2)
        signal_power += (tx_symbols[i].real**2 + tx_symbols[i].imag**2)
    
    if signal_power == 0:
        return 0.0
    
    evm = np.sqrt(error_power / signal_power)
    evm_db = 20 * np.log10(evm + 1e-10)
    return evm_db

@njit(cache=True)
def papr_numba(signal: np.ndarray) -> float:
    """Numba-accelerated PAPR calculation.
    
    Args:
        signal: Complex signal array
    
    Returns:
        PAPR in dB
    """
    n = len(signal)
    if n == 0:
        return 0.0
    
    peak_power = 0.0
    avg_power = 0.0
    
    for i in range(n):
        power = signal[i].real**2 + signal[i].imag**2
        if power > peak_power:
            peak_power = power
        avg_power += power
    
    avg_power /= n
    
    if avg_power == 0:
        return 0.0
    
    papr = peak_power / avg_power
    papr_db = 10 * np.log10(papr + 1e-10)
    return papr_db