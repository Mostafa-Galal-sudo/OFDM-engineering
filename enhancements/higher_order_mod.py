"""Enhancement 4: Higher-Order Modulation - 16-QAM, 64-QAM

This module extends the mapper to support higher-order modulation schemes
(16-QAM, 64-QAM) in addition to BPSK and QPSK. This increases spectral
efficiency from 1-2 bits/symbol to 4-6 bits/symbol.

Impact: 4-6 bits/symbol (vs 1-2 for BPSK/QPSK), higher throughput
"""

import numpy as np

def qam_constellation(M):
    """Generate M-QAM constellation points.
    
    Args:
        M: Modulation order (4, 16, 64, 256)
    
    Returns:
        Array of constellation points (complex)
    """
    k = int(np.sqrt(M))
    re = np.arange(-k+1, k, 2)
    im = np.arange(-k+1, k, 2)
    constellation = []
    for r in re:
        for i in im:
            constellation.append(r + 1j*i)
    constellation = np.array(constellation)
    # Normalize to unit average power
    avg_power = np.mean(np.abs(constellation)**2)
    constellation = constellation / np.sqrt(avg_power)
    return constellation

def qam_map(bits, M):
    """Map bits to M-QAM symbols.
    
    Args:
        bits: Input bit array
        M: Modulation order
    
    Returns:
        Array of QAM symbols
    """
    k = int(np.log2(M))
    n_symbols = len(bits) // k
    constellation = qam_constellation(M)
    
    symbols = []
    for i in range(n_symbols):
        bit_chunk = bits[i*k:(i+1)*k]
        # Convert bits to index
        index = 0
        for b in bit_chunk:
            index = (index << 1) | int(b)
        symbols.append(constellation[index])
    
    return np.array(symbols)

def qam_demap(symbols, M):
    """Hard demap QAM symbols to bits.
    
    Args:
        symbols: Received QAM symbols
        M: Modulation order
    
    Returns:
        Array of demapped bits
    """
    constellation = qam_constellation(M)
    k = int(np.log2(M))
    
    bits = []
    for sym in symbols:
        # Find nearest constellation point
        distances = np.abs(constellation - sym)
        idx = np.argmin(distances)
        
        # Convert index to bits
        for j in range(k-1, -1, -1):
            bits.append((idx >> j) & 1)
    
    return np.array(bits, dtype=int)

def spectral_efficiency(M):
    """Compute spectral efficiency in bits/symbol.
    
    Args:
        M: Modulation order
    
    Returns:
        Bits per symbol
    """
    return np.log2(M)

def ber_awgn_qam(M, snr_db):
    """Theoretical BER for M-QAM in AWGN.
    
    Args:
        M: Modulation order
        snr_db: SNR in dB
    
    Returns:
        Theoretical BER
    """
    k = int(np.log2(M))
    snr_linear = 10 ** (snr_db / 10)
    
    if M == 4:
        # QPSK
        ber = 0.5 * np.erfc(np.sqrt(snr_linear))
    elif M == 16:
        ber = (3/8) * np.erfc(np.sqrt(snr_linear * 4/5))
    elif M == 64:
        ber = (7/24) * np.erfc(np.sqrt(snr_linear * 6/7))
    else:
        # Approximation for higher orders
        ber = (np.log2(M)/2) * np.erfc(np.sqrt(3*snr_linear/(M-1)))
    
    return ber

if __name__ == "__main__":
    # Test QAM functionality
    np.random.seed(42)
    
    for M in [4, 16, 64]:
        k = int(np.log2(M))
        bits = np.random.randint(0, 2, 1000)
        # Pad to multiple of k
        n = (len(bits) // k) * k
        bits = bits[:n]
        
        symbols = qam_map(bits, M)
        demapped = qam_demap(symbols, M)
        
        ber = np.mean(bits != demapped)
        se = spectral_efficiency(M)
        
        print(f"M={M:3d} ({k}-QAM): BER={ber:.4f}, SE={se:.1f} bits/symbol")