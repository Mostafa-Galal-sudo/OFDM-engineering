import json

s = json.load(open('results/summary.json'))
print('=== CURRENT PERFORMANCE ===')
print(f'BER penalty QPSK: {s["experiments"]["ber"]["penalties"]["awgn_qpsk"]["penalty_db"]} dB (target <= 2 dB)')
print(f'BER penalty BPSK: {s["experiments"]["ber"]["penalties"]["awgn_bpsk"]["penalty_db"]} dB (target <= 2 dB)')
print(f'EVM (AWGN @30dB): {s["experiments"]["evm_nmse"]["headline"]["evm_db_at_30db_awgn"]} dB (target <= -25 dB)')
print(f'NMSE EPA @20dB: {s["experiments"]["evm_nmse"]["headline"]["nmse_db_at_20db_multipath"]} dB (target <= -20 dB)')
print(f'CFO RMS norm @10dB: {s["experiments"]["sync"]["headline"]["cfo_rms_normalised_at_10db"]:.5f} (target < 0.01)')
papr = s['experiments']['papr']
print(f'PAPR mean/p99/p99.9: {papr["mean_db"]}/{papr["p99_db"]}/{papr["p99_9_db"]} dB')
print()
print('IMPROVEMENT NEEDED:')
print(f'  BER QPSK gap: {s["experiments"]["ber"]["penalties"]["awgn_qpsk"]["penalty_db"] - 2.0:.2f} dB over target')
print(f'  NMSE EPA gap: {abs(s["experiments"]["evm_nmse"]["headline"]["nmse_db_at_20db_multipath"] - (-20)):.2f} dB over target')
print(f'  Both gaps trace to: 2-symbol LS estimator in uncoded system')