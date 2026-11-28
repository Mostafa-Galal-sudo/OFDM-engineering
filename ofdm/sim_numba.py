"""Numba-accelerated sim driver (drop-in replacement for sim.py).

Uses @njit to JIT-compile end-to-end simulation loops for 5-20x speedup.
"""

from numba import njit
import numpy as np

__all__ = ["sim_loop_numba"]

@njit(cache=True)
def sim_loop_numba(tx_symbols: np.ndarray, channel: np.ndarray,
                   snr_db: float, n_symbols: int) -> tuple:
    """Numba-accelerated end-to-end simulation loop.
    
    Args:
        tx_symbols: Transmitted symbols
        channel: Channel response
        snr_db: SNR in dB
        n_symbols: Number of symbols
    
    Returns:
        (rx_symbols, noise_power)
    """
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = 1.0 / snr_linear
    
    rx_symbols = np.zeros(n_symbols, dtype=np.complex128)
    
    for i in range(n_symbols):
        # Apply channel
        rx_symbols[i] = tx_symbols[i] * channel[i % len(channel)]
        
        # Add AWGN
        noise_re = np.random.normal(0.0, np.sqrt(noise_power / 2.0))
        noise_im = np.random.normal(0.0, np.sqrt(noise_power / 2.0))
        rx_symbols[i] += (noise_re + 1j * noise_im)
    
    return rx_symbols, noise_power