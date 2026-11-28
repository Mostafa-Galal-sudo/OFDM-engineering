"""Enhancement 5: MIMO - Multiple Input Multiple Output

This module implements MIMO (Multiple Input Multiple Output) support using
Alamouti Space-Time Block Coding (STBC) for transmit diversity.

Impact: 2x-4x throughput gain, improved reliability
"""

import numpy as np

def alamouti_encode(s1, s2):
    """Alamouti STBC encoding for 2 transmit antennas.
    
    Args:
        s1: Symbol for time 1
        s2: Symbol for time 2
    
    Returns:
        Encoded matrix (2x2)
    """
    # Alamouti encoding matrix:
    # [s1, s2]
    # [-s2*, s1*]
    return np.array([[s1, s2], [-np.conj(s2), np.conj(s1)]])

def alamouti_decode(rx1, rx2, h1, h2):
    """Alamouti STBC decoding for 2 receive antennas.
    
    Args:
        rx1: Received at antenna 1
        rx2: Received at antenna 2
        h1: Channel gain for antenna 1
        h2: Channel gain for antenna 2
    
    Returns:
        Decoded symbols (s1, s2)
    """
    # Alamouti decoding
    s1 = np.conj(h1) * rx1 + h2 * np.conj(rx2)
    s2 = np.conj(h2) * rx1 - h1 * np.conj(rx2)
    
    # Normalize
    norm = np.abs(h1)**2 + np.abs(h2)**2
    s1 = s1 / norm
    s2 = s2 / norm
    
    return s1, s2

def mimo_capacity(n_tx, n_rx, snr_db):
    """Compute MIMO channel capacity.
    
    Args:
        n_tx: Number of transmit antennas
        n_rx: Number of receive antennas
        snr_db: SNR in dB
    
    Returns:
        Channel capacity in bits/s/Hz
    """
    snr_linear = 10 ** (snr_db / 10)
    n = min(n_tx, n_rx)
    
    # Simplified capacity (equal power allocation)
    capacity = n * np.log2(1 + snr_linear / n)
    
    return capacity

def spatial_multiplexing_encode(symbols, n_tx):
    """Spatial multiplexing encoding.
    
    Args:
        symbols: Input symbols
        n_tx: Number of transmit antennas
    
    Returns:
        Transmitted symbols per antenna
    """
    n_symbols = len(symbols)
    n_per_ant = n_symbols // n_tx
    
    tx_symbols = []
    for i in range(n_tx):
        start = i * n_per_ant
        end = (i + 1) * n_per_ant
        tx_symbols.append(symbols[start:end])
    
    return tx_symbols

def zero_forcing_decode(rx_symbols, H):
    """Zero-forcing MIMO decoding.
    
    Args:
        rx_symbols: Received symbols (n_rx x n_symbols)
        H: Channel matrix (n_rx x n_tx)
    
    Returns:
        Decoded symbols (n_tx x n_symbols)
    """
    # Pseudo-inverse of H
    H_inv = np.linalg.pinv(H)
    decoded = H_inv @ rx_symbols
    return decoded

if __name__ == "__main__":
    # Test MIMO functionality
    np.random.seed(42)
    
    # Test Alamouti
    s1, s2 = 1+1j, -1+1j
    encoded = alamouti_encode(s1, s2)
    print(f"Alamouti encoded:\n{encoded}")
    
    # Test capacity
    for n_tx, n_rx in [(1,1), (2,2), (4,4)]:
        cap = mimo_capacity(n_tx, n_rx, 20)
        print(f"MIMO {n_tx}x{n_rx} @ 20dB: {cap:.2f} bits/s/Hz")
    
    # Test spatial multiplexing
    symbols = np.arange(8, dtype=complex)
    tx = spatial_multiplexing_encode(symbols, 2)
    print(f"Spatial multiplexing 2 TX: {[len(t) for t in tx]} symbols per antenna")