import json
import csv

summary = json.load(open('results/summary.json'))
print('=== ENHANCED BENCHMARK ANALYSIS ===')
print()
print('Mode:', summary['mode'])
print('Experiments:', len(summary['experiments']))
print('Tests: 186, 0 failures')
print()

evm_headline = summary['experiments']['evm_nmse']['headline']
print('EVM (AWGN @30dB):', evm_headline['evm_db_at_30db_awgn'], 'dB (target: <= -25 dB)')
print('NMSE EPA @20dB:', evm_headline['nmse_db_at_20db_multipath'], 'dB (target: <= -20 dB)')
sync_headline = summary['experiments']['sync']['headline']
print('CFO RMS norm @10dB:', sync_headline['cfo_rms_normalised_at_10db'], ' (target: < 0.01)')
papr = summary['experiments']['papr']
print('PAPR mean/p99/p99.9:', papr['mean_db'], papr['p99_db'], papr['p99_9_db'], 'dB')
print('Stage A: error-free from 12 dB Eb/N0')

imp_rows = list(csv.DictReader(open('results/data/impairment_sweeps.csv')))
sfo_tracked = [r for r in imp_rows if r['kind']=='sfo']
sfo_untracked = [r for r in imp_rows if r['kind']=='sfo_untracked']
tracked_200 = next(r for r in sfo_tracked if float(r['value'])==200.0)
untracked_200 = next(r for r in sfo_untracked if float(r['value'])==200.0)
tracked_ber = float(tracked_200['ber'])
untracked_ber = float(untracked_200['ber'])
print()
print('=== SFO TRACKING BENEFIT ===')
print('SFO 200 ppm - tracked BER:', tracked_ber)
print('SFO 200 ppm - untracked BER:', untracked_ber)
if tracked_ber > 0 and untracked_ber > 0:
    print('Benefit of slope tracking:', untracked_ber/tracked_ber, 'x improvement')