# ENGINEERING REQUIREMENTS SPECIFICATION — OFDM PHY SIMULATION

**Document ID:** ERS-OFDM-001
**Version:** 0.1 (approved 2026-11-22)
**Scope:** standalone academic OFDM physical-layer simulation

---

## 1. Project definition

| Item | Value |
|---|---|
| Objective | End-to-end OFDM PHY simulation: packet acquisition, continuous in-packet tracking, full impairment modelling |
| Context | Standalone graduation-project deliverable |
| Platform | Python (NumPy/SciPy), baseband complex simulation |
| Out of scope | FEC, MIMO, RF hardware, real-time operation, multi-user, integration with any other project |

---

## 2. User requirements (CONFIRMED)

| ID | Requirement |
|---|---|
| UR-01 | Standalone deliverable, independent of any other project |
| UR-02 | Python-based baseband simulation |
| UR-03 | Impairments: timing offset, CFO, SFO, phase noise, IQ imbalance, PA nonlinearity — staged |
| UR-04 | Packet-based acquisition **and** continuous in-packet tracking |
| UR-05 | No forward error correction anywhere |
| UR-06 | 802.11a-like numerology baseline |
| UR-07 | SISO, single user |
| UR-08 | Modulation: BPSK and QPSK |
| UR-09 | Channel: AWGN-only and multipath, selectable |
| UR-10 | Deliverables: source code, auto-generated plots, English technical report |
| UR-11 | No fixed deadline; coverage prioritised over speed |

---

## 3. Engineering recommendations (approved)

### ER-01 — Numerical baseline

| Parameter | Value | Derivation |
|---|---|---|
| `fs` | 20 MHz | bandwidth allocation |
| `N` | 64 | `fs/Δf` |
| `Δf` | 312.5 kHz | `fs/N` |
| `T_u` | 3.2 µs | `1/Δf` |
| `T_cp` | 0.8 µs (16 samples) | 25 % of `T_u` |
| `T_s` | 4.0 µs | `T_u + T_cp` |
| Used subcarriers | 52 (−26…−1, 1…26) | DC null + guards |
| Data subcarriers | 48 | 802.11a allocation |
| Pilots | 4 at ±7, ±21 | per-symbol phase tracking |

### ER-02 — Frame structure

- **STF**: 10 × 16 samples (8 µs) — detection, coarse timing, coarse CFO
- **LTF**: 1.6 µs CP + 2 × 3.2 µs (8 µs) — fine timing, fine CFO, channel estimation
- **SIGNAL**: one BPSK symbol, 24 information bits transmitted twice across
  the 48 data subcarriers (header protection without FEC)
- **Payload**: `N_sym` data symbols, 4 pilots each

Overhead per packet: 20 µs (STF 8 + LTF 8 + SIGNAL 4).

### ER-03 — Channel models

| Mode | Definition |
|---|---|
| AWGN | complex circular Gaussian, SNR per subcarrier |
| Multipath | tapped-delay-line, presets EPA-like (45 ns RMS) and EVA-like (357 ns RMS) |
| Doppler | static (0 Hz) and pedestrian (≈12 Hz @ 2.4 GHz) |
| Stress | delay spread 991 ns > CP → ISI demonstration, reported separately |

### ER-04 — Impairment staging

- **Stage A (core)**: timing offset, CFO, SFO, phase noise
- **Stage B (extension)**: IQ imbalance, PA nonlinearity

Stage A must be verified and reported before Stage B integration.

### ER-05 — Estimation and tracking

- Channel estimation from LTF: LS baseline, MMSE optional, subcarrier smoothing in multipath
- Residual phase tracking from 4 pilots per symbol (CPE + SFO-induced slope)
- Coarse CFO from STF periodicity; fine CFO from LTF phase
- SFO handled by pilot slope tracking, not resampling

### ER-06 — Performance targets

| Metric | Target | Condition |
|---|---|---|
| BER, ideal AWGN | within 0.5 dB of analytical bound | no impairments |
| BER, full sync | penalty ≤ 2 dB at BER = 10⁻³ | Stage A nominal |
| EVM (RMS) | ≤ −25 dB | SNR 30 dB, AWGN |
| PAPR | report 99.9 % CCDF percentile | 64-FFT, QPSK |
| Timing recovery | integer offset exact in ≥ 99 % of packets | SNR ≥ 10 dB |
| Residual fractional timing | < 1/8 sample | after LTF refinement |
| CFO accuracy | normalised RMS error < 0.01 | after fine estimation |
| Channel estimation NMSE | ≤ −20 dB | multipath, SNR 20 dB |
| Residual SFO | < 1 ppm | after pilot tracking |

### ER-07 — Derived link parameters (uncoded, payload only)

| Modulation | Bits/subcarrier | Raw payload rate | Spectral efficiency |
|---|---|---|---|
| BPSK | 1 | 12 Mbit/s | 0.6 bit/s/Hz |
| QPSK | 2 | 24 Mbit/s | 1.2 bit/s/Hz |

### ER-08 — Verification and reproducibility

- `pytest` unit tests for every DSP module
- Seeded RNG; identical seed ⇒ identical output
- BER points: ≥ 100 error events or ≥ 10⁶ bits, whichever is later
- Plots and CSV written automatically to `results/`

### ER-09 — Report structure (English)

1. Problem statement and scope
2. Mathematical foundations
3. System architecture
4. Transmitter design
5. Channel and impairment models
6. Receiver design
7. Verification methodology
8. Results
9. Limitations
10. Conclusion

---

## 4. Assumptions

| ID | Assumption | Consequence if wrong |
|---|---|---|
| AS-01 | Impairments are mathematical models, not measured RF data | results are analytical, not empirical |
| AS-02 | Single user, no co-channel interference | no interference-rejection requirements |
| AS-03 | Carrier frequency used only for Doppler scaling | no RF chain, mixer or ADC modelling |

---

## 5. Risks

| ID | Risk | Mitigation |
|---|---|---|
| R-01 | Fractional timing/SFO modelled without oversampling hides effects | fractional delay via FFT phase shift, validated against known reference |
| R-02 | PA model choice changes EVM conclusions | fix one model, document, report sensitivity |
| R-03 | SFO unobservable in short packets | minimum payload length constraint |
| R-04 | Uncoded BER at 10⁻⁴ needs ≥ 10⁶ bits per point | vectorised NumPy, per-point runtime reported |

---

## 6. Approved defaults

| # | Item | Default |
|---|---|---|
| O-01 | Payload length | 1000 bytes |
| O-02 | Oversampling | none (FFT phase-shift interpolation) |
| O-03 | Multipath taps | EPA/EVA presets + custom list |
| O-04 | Test suite part of deliverable | yes |
| O-05 | Report length | 25–35 pages |
