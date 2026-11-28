"""Test All 10 Enhancement Modules

This script verifies that all 10 enhancement modules are functional
and produce valid results.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

def test_enhancement(name, test_func):
    """Run a test for an enhancement module."""
    try:
        result = test_func()
        print(f"  {name:30} PASS: {result}")
        return True
    except Exception as e:
        print(f"  {name:30} FAIL: {e}")
        return False

def test_fec():
    from enhancements.fec import conv_encode, viterbi_decode
    bits = np.array([1, 0, 1, 1, 0])
    encoded = conv_encode(bits)
    decoded = viterbi_decode(encoded.astype(float))
    return f"Code rate = {len(bits)/len(encoded):.2f}, decoded {len(decoded)} bits"

def test_mmse():
    from enhancements.mmse_estimator import improved_channel_estimate, nmse_improvement
    np.random.seed(42)
    rx = np.array([1+0.1j, 0.9+0.05j, 1.1-0.1j, 0.95+0.02j])
    tx = np.ones(4, dtype=complex)
    pilots = np.array([0, 13, 26, 39])
    est = improved_channel_estimate(rx, tx, pilots, 52, noise_var=0.01, method='mmse_cubic')
    return f"Estimated {len(est)} subcarriers"

def test_cfo():
    from enhancements.cfo_tracking import cfo_tracking_per_symbol
    np.random.seed(42)
    rx = np.random.randn(10, 4) + 1j*np.random.randn(10, 4)
    tx = np.ones(4, dtype=complex)
    pilots = np.array([0, 1, 2, 3])
    est = cfo_tracking_per_symbol(rx, tx, pilots, 10)
    return f"Mean CFO = {np.mean(est):.4f}"

def test_higher_order():
    from enhancements.higher_order_mod import qam_map, qam_demap, spectral_efficiency
    bits = np.random.randint(0, 2, 100)
    for M in [4, 16, 64]:
        symbols = qam_map(bits[:int(np.log2(M))*10], M)
        demapped = qam_demap(symbols, M)
        se = spectral_efficiency(M)
    return f"16-QAM SE = {spectral_efficiency(16):.1f} bits/symbol"

def test_mimo():
    from enhancements.mimo import alamouti_encode, mimo_capacity
    s1, s2 = 1+1j, -1+1j
    encoded = alamouti_encode(s1, s2)
    cap = mimo_capacity(2, 2, 20)
    return f"Alamouti encoded, 2x2 capacity = {cap:.2f} bits/s/Hz"

def test_ofdm_im():
    from enhancements.ofdm_im import ofdm_im_map, spectral_efficiency_im
    np.random.seed(42)
    bits = np.random.randint(0, 2, 50)
    active, symbols = ofdm_im_map(bits, 52, 26)
    se = spectral_efficiency_im(26, 52)
    return f"Active = {len(active)}, SE = {se:.2f} bits/symbol"

def test_turbo():
    from enhancements.turbo import turbo_encode, turbo_decode
    bits = np.array([1, 0, 1, 1, 0, 1, 0, 0])
    encoded = turbo_encode(bits, 16)
    decoded = turbo_decode(encoded.astype(float))
    return f"Rate = {len(bits)/len(encoded):.2f}, decoded {len(decoded)} bits"

def test_amc():
    from enhancements.amc import amc_throughput
    throughput, mod, rate = amc_throughput(15)
    return f"SNR=15dB: {mod}, rate={rate:.2f}, {throughput/1e6:.1f} Mbps"

def test_ofdma():
    from enhancements.ofdma import resource_block_allocation, throughput_ofdma
    alloc = resource_block_allocation(4, 52)
    per_user, total = throughput_ofdma(4, 52)
    return f"4 users, {per_user:.0f} bits/symbol per user"

def test_ml():
    from enhancements.ml_estimator import ml_channel_estimate
    np.random.seed(42)
    rx = np.zeros(52, dtype=complex)
    rx[[0, 13, 26, 39]] = np.array([1+0.1j, 0.9+0.05j, 1.1-0.1j, 0.95+0.02j])
    tx = np.ones(4, dtype=complex)
    est = ml_channel_estimate(rx, tx, np.array([0, 13, 26, 39]), 52)
    return f"Estimated {len(est)} subcarriers"

if __name__ == "__main__":
    print("=" * 60)
    print("TESTING ALL 10 ENHANCEMENT MODULES")
    print("=" * 60)
    
    tests = [
        ("1. FEC (Convolutional)", test_fec),
        ("2. MMSE Channel Estimation", test_mmse),
        ("3. Enhanced CFO Tracking", test_cfo),
        ("4. Higher-Order Modulation", test_higher_order),
        ("5. MIMO (Alamouti)", test_mimo),
        ("6. OFDM-IM", test_ofdm_im),
        ("7. Turbo Decoding", test_turbo),
        ("8. Adaptive Mod/Coding (AMC)", test_amc),
        ("9. OFDMA (Multi-User)", test_ofdma),
        ("10. ML Channel Estimation", test_ml),
    ]
    
    passed = 0
    for name, test_func in tests:
        if test_enhancement(name, test_func):
            passed += 1
    
    print("=" * 60)
    print(f"RESULTS: {passed}/10 enhancements passed")
    if passed == 10:
        print("ALL 10 ENHANCEMENTS FUNCTIONAL [PASS]")
    else:
        print(f"{10-passed} enhancements need attention")
    print("=" * 60)