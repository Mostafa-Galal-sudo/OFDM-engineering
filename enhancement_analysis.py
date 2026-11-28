import json

summary = json.load(open('results/summary.json'))
print('=== CURRENT KEY NUMBERS ===')
print(f'Mode: {summary["mode"]}')
print(f'Experiments: {len(summary["experiments"])}')
print()
print('BER penalty QPSK @ 1e-3:', summary['experiments']['ber']['penalties']['awgn_qpsk']['penalty_db'], 'dB (target: <= 2 dB)')
print(f'BER penalty BPSK @ 1e-3:', summary['experiments']['ber']['penalties']['awgn_bpsk']['penalty_db'], 'dB (target: <= 2 dB)')
print(f'EVM (AWGN @30dB):', summary['experiments']['evm_nmse']['headline']['evm_db_at_30db_awgn'], 'dB (target: <= -25 dB)')
print(f'NMSE EPA @20dB:', summary['experiments']['evm_nmse']['headline']['nmse_db_at_20db_multipath'], 'dB (target: <= -20 dB)')
print(f'CFO RMS norm @10dB:', summary['experiments']['sync']['headline']['cfo_rms_normalised_at_10db'], '(target: < 0.01)')
papr = summary['experiments']['papr']
print(f'PAPR mean/p99/p99.9:', papr['mean_db'], papr['p99_db'], papr['p99_9_db'], 'dB')
print(f'Stage A: error-free from 12 dB Eb/N0')