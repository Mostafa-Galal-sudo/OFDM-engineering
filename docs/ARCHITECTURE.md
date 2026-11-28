# ARCHITECTURE — OFDM PHY SIMULATION

**Document ID:** ARCH-OFDM-001 · **Baseline:** ERS-OFDM-001 v0.1
**Status:** approved; Stages 0–7 implemented

---

## 1. System context

```
┌──────────────────────────────────────────────────────┐
│              OFDM SIMULATION SYSTEM                  │
│                                                      │
│  config ─► TX ─► CHANNEL+IMPAIRMENTS ─► RX ─► METRICS│
│                                            │         │
│                                            ▼         │
│                              plots / CSV / JSON      │
└──────────────────────────────────────────────────────┘
   Python runtime: NumPy · SciPy · Matplotlib · pytest
   No RF hardware · no real-time · no network
```

Everything downstream of `tx_samples` is mathematics (AS-01). The system
produces numbers and figures, not physical signals.

---

## 2. Functional layers

| Layer | Responsibility |
|---|---|
| L6 | experiments, plotting, report tables |
| L5 | BER · EVM · PAPR · NMSE · synchronisation error |
| L4 | detection, synchronisation, estimation, equalisation, tracking |
| L3 | channel models and impairment injection |
| L2 | frame assembly, mapping, IFFT, CP, preamble |
| L1 | configuration, numerology, seeds, validation |

Cross-cutting: RNG seeding, logging, module validation, pytest.

---

## 3. Transmitter

```
payload bits → SCRAMBLE → MAP → ALLOCATE → PILOT INSERT → IFFT → CP
             → [STF | LTF | SIGNAL | DATA] → POWER NORMALISE → tx_samples
```

| Block | Parameter | Justification |
|---|---|---|
| Scrambler | x⁷+x⁴+1, seed 1011101 | avoids long runs, unbiased statistics |
| Mapper | BPSK / QPSK, Gray, unit power | UR-08; power anchor for SNR |
| Allocation | 48 data, DC null, 11 guards | ER-01 |
| Pilots | ±7, ±21 with 127-length polarity | ER-05 tracking |
| IFFT/CP | 64-point unitary, 16-sample CP | ER-01 |
| Preamble | STF 10×16, LTF 32+2×64, SIGNAL | ER-02 |

**SIGNAL field:** 24 information bits (rate index, length, reserved, parity),
BPSK, transmitted twice over the 48 data subcarriers. Without FEC the
header has no protection; repetition gives ~3 dB header gain so that BER
measures the PHY rather than header loss.

**Excluded from TX:** FEC, interleaving, PAPR reduction, windowing (Stage B
only), space-time processing.

---

## 4. Receiver

```
rx_samples → PACKET DETECT → COARSE CFO → FINE TIMING → FINE CFO
           → CP REMOVE → FFT → CHANNEL ESTIMATE → SIGNAL DECODE
           → EQUALISE → RESIDUAL TRACKING (CPE + SFO) → DEMAP
           → DESCRAMBLE → METRICS
```

| Capability | Status | Justification |
|---|---|---|
| Packet detection | mandatory | UR-04 |
| Coarse + fine timing | mandatory | UR-03 timing |
| Coarse + fine CFO | mandatory | UR-03 CFO |
| Channel estimation | mandatory | UR-09 multipath |
| Equalisation ZF/MMSE | mandatory | UR-09 |
| Pilot CPE tracking | mandatory | UR-03 phase noise |
| Pilot SFO slope tracking | mandatory | UR-03 SFO |
| Soft demapping | excluded | UR-05: no decoder consumes LLRs |
| MIMO detection | excluded | UR-07 |

---

## 5. Channel and impairment order

```
tx → PA → IQ → MULTIPATH(+Doppler) → TIMING → SFO → CFO → PHASE NOISE → AWGN → rx
     └──── Stage B ────┘   └──────────── Stage A ────────────┘
```

| Ordering rule | Consequence if reversed |
|---|---|
| PA before channel | distortion must be filtered by the channel, as in reality |
| IQ before channel | image component must experience the channel |
| SFO before CFO | both are clock-domain; SFO resamples, CFO rotates |
| PN after CFO | PN is LO phase; earlier injection would be cancelled by CFO correction |
| AWGN last | noise must not be filtered by the channel model |

---

## 6. Module interfaces

| Module | Input | Output | Contract |
|---|---|---|---|
| `config` | parameters | validated frozen dataclasses | rejects inconsistent numerology |
| `source` | seed, n | `uint8[n]` | deterministic per seed |
| `scrambler` | bits, seed | bits | involutive |
| `mapper` | bits, modulation | `complex128[n]` | unit average power |
| `subcarrier` | — | bin maps | partitions the 64-bin grid exactly |
| `tx` | bits, config | samples + metadata | metadata carries true bits and applied values |
| `channel` | samples | samples | AWGN preserves length |
| `impairments` | samples, params | samples | each block a true bypass when disabled |
| `sync` | samples | indices, CFO estimates | returns detection confidence |
| `estimator` | LTF symbols | `H[k]`, NMSE | NMSE against true `H` when known |
| `equalizer` | `Y[k]`, `H[k]` | `X̂[k]` | ZF/MMSE switchable |
| `tracking` | pilots, `H[k]` | phase correction | per-symbol CPE + slope |
| `rx` | samples, config | bits + diagnostics | sync errors, header status, per-symbol phase |
| `metrics` | truth, estimate | BER/EVM/PAPR/NMSE | definitions fixed |
| `experiments` | sweep spec | result tables | seeded, resumable |
| `plots` | results | figures | DSP modules never import Matplotlib |

---

## 7. Parameter dependency model

```
fs ─► N ─► Δf = fs/N ─► T_u = 1/Δf ─► T_s = T_u + T_cp ─► payload symbols
                                         │
                                         ├─► SFO observability (drift ∝ ppm·N_sym)
                                         ├─► pilot spacing vs Doppler coherence
                                         └─► CP length vs delay spread
```

| Change | Must change | Constraint |
|---|---|---|
| `fs` | `N` (keep Δf), CP samples | CP samples integer |
| `N` | Δf, T_u, CP samples | power of two |
| `T_cp` | tolerated delay spread | `T_cp > τ_max` except stress mode |
| Pilot spacing | maximum Doppler | `f_D·T_sym ≪ pilot interval` |
| Payload length | SFO observability | drift must exceed 1 sample |
| Modulation | Eb/N0 ↔ SNR mapping | `E_s = E_b·log2 M` |

---

## 8. Design trade-offs (decided)

| # | Decision | Alternatives | Chosen | Reason |
|---|---|---|---|---|
| T-01 | Timing metric | Schmidl-Cox / Minn / Park | Schmidl-Cox | documented, robust, plateau gives coarse window |
| T-02 | Channel estimation | LS / MMSE / DFT | LS default, MMSE optional | LS unbiased; MMSE value visible only in multipath |
| T-03 | Equalisation | ZF / MMSE | ZF default, MMSE switchable | ZF isolates sync errors |
| T-04 | Demapping | hard / soft | hard | no FEC consumer |
| T-05 | SFO handling | resampling / pilot slope | pilot slope | lower complexity, adequate for packet lengths |
| T-06 | Fractional delay | FFT phase shift / polyphase sinc | Kaiser-windowed sinc FIR (65 taps) | an FFT ramp on a finite record is a Dirichlet kernel whose truncation error decays as 1/N and floors at ≈ −35 dB; measured and rejected |
| T-07 | Header protection | FEC / repetition / none | repetition | UR-05; none would corrupt BER measurement |
| T-08 | PA model | polynomial / Rapp / Saleh | memoryless polynomial (AM/AM+AM/PM) | captures both distortions |
| T-09 | Phase noise | Wiener / PLL / mask | Wiener (Lorentzian) | one parameter, analytically tractable |
| T-10 | Granularity | packet / continuous stream | per-packet PPDU + per-symbol tracking | see AD-01 |

---

## 9. Architectural decisions

| ID | Decision |
|---|---|
| AD-01 | UR-04 "both" = packet-based PPDU with per-symbol tracking inside the packet, not a cross-packet stream |
| AD-02 | Impairments injected receiver-side (CFO, PN at RX LO); TX-side only for PA and IQ |
| AD-03 | Header protected by repetition, not FEC |
| AD-04 | Hard-decision demapping only |
| AD-05 | ZF default, MMSE as a switchable comparison |
| AD-06 | No oversampling; fractional timing and SFO via Kaiser-windowed sinc FIR interpolation |

---

## 10. Traceability

| Requirement | Architectural element | Verification hook |
|---|---|---|
| UR-02 | Python package, NumPy vectorised | import graph, no compiled deps |
| UR-03 | `impairments`, 6 blocks, staged | per-block tests + staging gate |
| UR-04 | `sync` + `tracking` | detection rate, timing/CFO error |
| UR-05 | no FEC blocks | static check: no encoder modules |
| UR-06 | `config` numerology | parameter assertions |
| UR-07 | single antenna path | no matrix dimensions > 1 |
| UR-08 | `mapper` BPSK/QPSK | constellation + BER vs theory |
| UR-09 | `channel` mode switch | two BER curve families |
| UR-10 | `plots` + report | artifact generation test |
| ER-01 | `config`, `subcarrier` | numerology + layout tests |
| ER-02 | `tx` preamble assembly | STF/LTF length assertions |
| ER-04 | staging gate in `experiments` | Stage B blocked before Stage A report |
| ER-06 | `metrics` targets | automated pass/fail table |
| ER-08 | seeded RNG + pytest | reproducibility test |

---

## 11. Stage plan and status

| Stage | Content | Status |
|---|---|---|
| 0 | config, subcarrier map, scrambler, mapper, IFFT/CP, link budget | **complete** |
| 1 | preamble, frame assembly, SIGNAL field, packet TX | **complete** |
| 2 | AWGN + multipath channel, ideal receiver (no impairments) | **complete** |
| 3 | packet detection + coarse/fine timing + coarse/fine CFO | **complete** |
| 4 | channel estimation, equalisation, pilot tracking | **complete** |
| 5 | Stage A impairments end to end, BER penalty analysis | **complete** |
| 6 | Stage B: IQ imbalance, PA nonlinearity, PAPR/spectral study | **complete** |
| 7 | experiments, plots, report tables | **complete** |

All stages are gated by the same rule: tests pass **and** the measured numbers
are recorded. Current state: 186 tests across 15 files; one full run of
`scripts/run_experiments.py` regenerates every figure and table in
`docs/REPORT.md`.

Measured highlights (full budget): ideal path within 0.1 dB of the analytical
bound; QPSK receiver penalty 2.14 dB at BER 1e-3 (target 2 dB) and BPSK 0.67 dB;
EVM −28.6 dB at 30 dB SNR; EPA NMSE −19.6 dB at 20 dB (−22.2 dB with 3-bin
smoothing, which fails in EVA); exact integer timing 100 % at ≥ 5 dB and
normalised CFO RMS 0.0047 at 10 dB; nominal Stage A bundle error-free from
12 dB Eb/N0; PAPR 99.9 % at 10.14 dB.
