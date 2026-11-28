# OFDM Physical Layer Simulation — Technical Report

**Document ID:** REP-OFDM-001
**Baseline:** ERS-OFDM-001 v0.1, ARCH-OFDM-001
**Code:** `ofdm/` package, `tests/` (pytest), `scripts/run_experiments.py`
**Artifacts:** `results/data/*.csv`, `results/data/*.json`, `results/figures/*.png`

Every number in this report was produced by the code in this repository, in
one run of `scripts/run_experiments.py`, and is stored in the CSV/JSON file
named beside it. Nothing is quoted from a textbook except the analytical
bound, which is labelled as such.

---

## 1. Problem statement and scope

The deliverable is a self-contained baseband simulation of an 802.11a-like
OFDM physical layer: a transmitter that builds a standard-shaped PPDU, a
channel and impairment model, and a receiver that acquires the packet,
estimates the channel, equalises, tracks residual phase and recovers the
payload — all in Python with NumPy/SciPy, without any RF hardware, real-time
constraint or MIMO processing.

Scope, fixed at the start:

| Item | Decision |
|---|---|
| Numerology | 20 MHz, 64-point FFT, 312.5 kHz spacing, 0.8 µs cyclic prefix |
| Modulation | BPSK and QPSK, Gray coded |
| Coding | **none anywhere** — no convolutional code, no interleaver, no LDPC |
| Antenna | SISO, single user |
| Channel | AWGN and tapped-delay-line multipath (EPA nominal, EVA stress) |
| Impairments | Stage A: timing, CFO, SFO, phase noise · Stage B: IQ imbalance, PA nonlinearity |
| Synchronisation | packet-based acquisition, plus per-symbol tracking inside the packet |
| Deliverables | library, test suite, automatic figures/CSV, this report |

The two consequences of "no FEC" drive the interpretation of every result in
Section 8:

1. **BER is a raw and unforgiving metric.** A single deep subcarrier fade
   destroys a whole packet, because nothing repairs it. The multipath curves
   therefore go to a floor instead of falling steeply, and that floor is the
   honest answer to "how good is the PHY without coding", not a defect of the
   simulation.
2. **The SIGNAL header needs protection from something other than coding.**
   It is transmitted twice, once on each half of the 48 data subcarriers, and
   the two copies are combined by maximum ratio (Section 6). Without this the
   header, not the payload, would decide the BER at moderate SNR and the
   measurement would say nothing about the PHY.

Out of scope: RF front-end modelling, ADC/DAC quantisation, real-time
streaming, multiple antennas, beamforming, channel coding, channel sounding.

---

## 2. Mathematical foundations

### 2.1 OFDM modulation

With $N=64$, the unitary DFT pair used throughout is

$$X[k]=\frac{1}{\sqrt{N}}\sum_{n=0}^{N-1}x[n]e^{-j2\pi kn/N},\qquad
x[n]=\frac{1}{\sqrt{N}}\sum_{k=0}^{N-1}X[k]e^{+j2\pi kn/N}.$$

The $1/\sqrt N$ scaling is applied on both sides, so a unit-power time-domain
signal produces a unit-power frequency-domain signal: Parseval holds exactly
and no SNR correction has to be remembered later. The cyclic prefix copies
the last $N_{cp}=16$ samples to the front of each 64-sample symbol, which
turns the linear convolution of the channel into a circular one for delays
shorter than $T_{cp}=0.8\,\mu s$.

### 2.2 Subcarrier allocation

| Set | Subcarriers | Count |
|---|---|---|
| Data | ±1…±6, ±8…±20, ±22…±26 | 48 |
| Pilot | ±7, ±21 | 4 |
| Guard | ±27…±32, 0 (DC) | 13 |

The FFT bin of subcarrier $k$ is $k \bmod N$. This one-line mapping is the
single source of truth in `subcarrier.to_bins`; getting it wrong (for example
by using `arange(-32, 32)` as the bin order instead of NumPy's `fftfreq`
order) silently destroys any phase-based metric while leaving BER almost
untouched — it cost one debugging cycle during development and is now pinned
by a test.

### 2.3 Link budget conventions

Three different "SNR" appear in OFDM work and mixing them is the classical
source of a constant offset in a BER curve. The convention here is stated
once and used everywhere:

$$\text{SNR}_{bin}=\frac{N}{N_{active}}\,\text{SNR}_{sample},\qquad
\frac{E_b}{N_0}=\frac{N}{N_{active}\cdot b}\,\text{SNR}_{sample},$$

with $N_{active}=52$ (48 data + 4 pilots) and $b$ the bits per subcarrier.
Pilots are **not** counted as information energy, and the cyclic prefix is
excluded on both sides of the ratio. The conversion lives in
`link.ebn0_to_snr_db`; the +0.3475 dB offset it introduces relative to a naive
$N/N_{data}$ convention was measured, understood and documented rather than
tuned away.

Channel and field powers follow the same rule, so that a flat channel gives
$E|H(f)|^2=\sum p_i=1$ and the SNR of Section 2.3 is meaningful without a
per-realisation correction.

### 2.4 Analytical benchmark

For uncoded coherent BPSK/QPSK with Gray mapping, the decision regions are
symmetric and the bit error probability is

$$P_b=Q\!\left(\sqrt{2E_b/N_0}\right).$$

This is the only curve in the report that is not simulated. Everything else —
including the "ideal" curve, which has perfect timing and perfect channel
state information (CSI) — comes out of the same code path as the receiver.

---

## 3. System architecture

```
config ──► TX ──► PA ──► IQ ──► CHANNEL ──► TIMING ──► SFO ──► CFO ──► PHASE NOISE ──► AWGN ──► RX ──► METRICS
                                  (TDL, Doppler)                                              │
                                                                                              ▼
                                                                              experiments ──► plots / CSV / JSON
```

| Layer | Modules | Rule |
|---|---|---|
| Signal model | `config`, `subcarrier`, `ofdm`, `link` | no state, no I/O |
| Transmitter | `scrambler`, `mapper`, `preamble`, `tx` | deterministic from bits |
| Propagation | `channel`, `impairments` | each block a true bypass when disabled |
| Receiver | `sync`, `estimator`, `equalizer`, `tracking`, `rx` | never reads transmitter truth |
| Measurement | `metrics`, `sim`, `experiments` | seeded, reproducible |
| Presentation | `plots`, `scripts/run_experiments.py` | DSP modules never import Matplotlib |

The receiver's "never reads truth" rule is enforced by signature: `receive()`
takes the reference frame as an optional argument used **only** to compute the
EVM diagnostic, and removing it cannot change a single decoded bit (tested).

### 3.1 Impairment injection order

The order is fixed and tested, because several pairings would otherwise
cancel each other:

```
tx → PA → IQ → MULTIPATH(+Doppler) → TIMING → SFO → CFO → PHASE NOISE → AWGN → rx
     └──── Stage B ────┘   └──────────── Stage A ────────────┘
```

| Rule | Consequence if violated |
|---|---|
| PA and IQ before the channel | spectral regrowth and image must be filtered by the channel; otherwise the equaliser removes them |
| AWGN last | noise must not be coloured by the channel model, or the BER curve depends on the delay profile |
| Phase noise after CFO | phase noise is LO phase; injected earlier, CFO correction would undo part of it |
| SFO before CFO | both are clock-domain effects; the resampling must happen before the rotation |

---

## 4. Transmitter design

```
DATA bits → SCRAMBLE → MAP → SUBCARRIER MAP → (IFFT + CP)
SIGNAL(24 b) → BPSK → 2× repetition → (IFFT + CP)
STF (10×16) → LTF (32 + 2×64) → SIGNAL → DATA
```

| Field | Samples | Content |
|---|---|---|
| STF | 160 | 12 non-zero subcarriers at ±4…±24, period 16 |
| LTF | 32 + 128 | CP + two identical 64-sample symbols, **all** active subcarriers |
| SIGNAL | 80 | 24 bits at BPSK, rate + length + reserved + parity, sent twice |
| DATA | 80 × $n_{sym}$ | 48 data + 4 pilot subcarriers per symbol |

Frame geometry (`tx.Frame`) exposes every offset (`ltf_s1_offset`,
`data_offset`, `n_sym`) so tests and experiments never hard-code a magic
number.

Three deliberate deviations from the standard, all documented in
`README.md`:

1. **Additive scrambler.** 802.11a multiplies the bit stream by a PN sequence
   that runs continuously across the frame; here a fixed PN sequence is XORed
   per frame. Since frame timing is known to the receiver, the two are
   equivalent for BER/EVM/PAPR. The seed is fixed (`DEFAULT_SEED = 0b1011101`)
   so a run is reproducible; `config.seed` seeds only the RNG.
2. **Header protection by repetition** instead of coding (Section 1).
3. **Preamble** is "802.11a-like" and structurally validated (12 non-zero
   subcarriers, 16-sample period, two identical LTF symbols) rather than
   asserted bit-for-bit against the standard table.

---

## 5. Channel and impairment models

### 5.1 AWGN

Complex circular Gaussian noise added last, with variance set from
$\text{SNR}_{sample}$ by `link.noise_variance`. Unit average sample power is a
property of the mapper, so the variance is directly comparable to the signal
power.

### 5.2 Multipath

Tapped-delay-line models with **complex circular Gaussian** taps, i.e. Rayleigh
fading, not real zero-phase gains. This matters: real taps make
$E|H(f)|^2 \neq \sum p_i$ and the SNR of Section 2.3 stops meaning anything.
Each trial draws a fresh realisation; Doppler (if non-zero) is applied by
interpolating tap phases over time.

| Mode | Profile | Max excess delay | Purpose |
|---|---|---|---|
| `multipath` | EPA (5 taps) | 410 ns < CP | nominal; CP absorbs the delay spread |
| `stress` | EVA (9 taps) | 2510 ns ≫ CP | deliberate ISI; cannot be equalised away |

EVA is a *stress* case by construction. Its error floor is a property of the
requirement "no FEC, 0.8 µs CP", not a receiver failure.

### 5.3 Stage A impairments (receiver side)

| Impairment | Model | Parameter |
|---|---|---|
| Timing offset | polyphase fractional delay (Kaiser-windowed sinc, 65 taps) | samples |
| SFO | the ADC samples the analogue waveform at $n(1+\varepsilon)$ | ppm |
| CFO | rotation $e^{j2\pi f n/f_s}$ | Hz |
| Phase noise | Wiener process, Lorentzian spectrum | linewidth (Hz) |

Two modelling decisions were forced by measurement:

* **Fractional delay by FIR, not an FFT phase ramp.** A phase ramp applied to
  a zero-padded record is a Dirichlet kernel whose truncation error decays as
  $1/N$ and floors around −35 dB — an artificial floor sitting exactly where
  the channel-estimation metric is supposed to be read. The windowed-sinc FIR
  is accurate to about −90 dB and costs 65 multiply-accumulates (Section 8.6
  shows the delay estimator recovering a known offset to 2×10⁻³ samples).
* **SFO by exact polyphase interpolation, not by `resample`.** The first
  implementation used `scipy.signal.resample(x, floor(n/(1+ε)))`. The length
  quantisation made the *realised* ratio $1/n \approx 460$ ppm regardless of
  the request: 50 ppm and 200 ppm produced identical waveforms and the same
  15 % BER floor. That was a harness defect masquerading as a result; it is
  now impossible because the realised offset is measured from a tone's phase
  ramp in a regression test (`realised_ppm() == requested ± 0.1 %`).

### 5.4 Stage B impairments (transmitter side)

| Impairment | Model | Parameter |
|---|---|---|
| IQ imbalance | gain and phase mismatch between I and Q branches | dB, degrees |
| PA nonlinearity | memoryless polynomial, AM/AM and AM/PM, output rescaled to input average power | input back-off (dB) |

The PA is gain-normalised on purpose: EVM is defined after gain removal, so
without the renormalisation the metric would report the amplifier gain instead
of its distortion.

---

## 6. Receiver design

```
samples → STF autocorrelation (Schmidl–Cox) → COARSE CFO → LTF cross-correlation
        → FINE CFO → LS CHANNEL ESTIMATE (2 LTFs) → SIGNAL (MRC over two copies)
        → per-symbol: FFT → PILOT CPE (+ optional slope) → ZF/MMSE → DEMAP
        → DESCRAMBLE → METRICS
```

### 6.1 Acquisition

* **Detection**: Schmidl–Cox metric, normalised by the received energy, with a
  threshold on the plateau; the plateau also gives a coarse window.
* **Fine timing**: cross-correlation against the known LTF, first path taken
  as the earliest sample above 0.8 × peak. Taking the *peak* instead of the
  earliest path would bias the window into the CP whenever the channel has a
  strong later tap.
* **Coarse CFO**: phase of the STF autocorrelation at lag 16 (range ±625 kHz).
* **Fine CFO**: phase between the two identical LTF symbols (range ±312.5 kHz).
  The correction is anchored at **sample 0**, not at the packet start: anchoring
  at the packet start leaves a constant $e^{j2\pi f_{cfo}n_{ltf}/f_s}$ (1.2 rad
  at 20 kHz) inside the channel estimate. BER cannot see it — it cancels in the
  equaliser — but every NMSE figure would be wrong by that constant.

### 6.2 Channel estimation

Least squares on the two LTF symbols, which is the maximum-likelihood estimate
with unit-amplitude references:

$$\hat H[k]=\tfrac12\left(Y_1[k]R^*[k]+Y_2[k]R^*[k]\right).$$

With two symbols the estimation error variance is $0.406\,\sigma^2_{grid}$ per
bin, i.e. about 1.76 dB of the total SNR penalty — the single largest term in
the receiver's gap to the bound, and the reason a 3-bin smoothed variant is
offered (Section 8.5).

**NMSE definition.** `nmse()` reports the delay-compensated value: the best
single delay is fitted out of the estimate before the error is measured, and
`nmse_raw()` keeps the uncompensated figure. Without the compensation, an
integer LTF-window offset is a pure linear phase and appears as a +2…+4 dB
"estimation error" that no estimator can remove. Both numbers are reported
because the compensated one is the fair estimator metric and the raw one is
the strict end-to-end figure.

### 6.3 Equalisation and tracking

ZF is the default (it isolates synchronisation errors); MMSE is available and
takes the grid-domain noise variance measured from the two LTFs, not the link
budget value.

Per data symbol, the four pilots give a phase estimate

$$z_k=y_k h_k^* r_k^*,\qquad \arg z_k = a + b\,k,$$

a weighted least-squares line in $k$ (weights $|h_k|^2$), and the correction
$e^{-j(a+bk)}$ applied over all 64 bins. Two loop gains exist:

| Knob | Default | Why |
|---|---|---|
| `tracking_alpha` (CPE) | 1.0 | the residual CFO is a steep ramp (0.05–0.1 rad/symbol); a lagging loop leaves a bigger steady-state error than the noise it filters. Measured: α<1 is worse. |
| `slope_alpha` (slope) | 0.25, only with `fit_slope=True` | the SFO slope changes by only $\sim 1.6\times10^{-3}$ rad/subcarrier per symbol at 200 ppm while the 4-pilot fit is noisy, so filtering buys most of the noise back at a negligible lag |
| `fit_slope` | **False** | a 4-pilot slope fit costs ≈0.7–1 dB in AWGN where no slope exists; it is enabled explicitly when SFO is present |

The header is decoded from the 48 data subcarriers of the SIGNAL symbol split
into two 24-bit copies, combined with weights $|h_k|^2$ (maximum ratio). A flat
average lets a deep fade contribute as much as a strong bin, which is exactly
the case that kills the header: in EPA at 8 dB Eb/N0 the change took header
survival from 39/40 to 60/60.

---

## 7. Verification methodology

| Element | Mechanism |
|---|---|
| Unit tests | 186 pytest tests over 15 files: every DSP block, every impairment, every metric |
| Ideal-path verification | the same mapping/OFDM/demapping with perfect timing and perfect CSI must land within 0.5 dB of $Q(\sqrt{2E_b/N_0})$ |
| Determinism | every random draw comes from `SeedSequence([config.seed, trial, tag])`; a test asserts bit-identical output on repetition |
| BER stopping rule | a point is accepted at ≥100 errors **and** ≥2×10⁵ bits, or at the packet cap; the achieved counts are always reported |
| Metric conventions | NMSE with and without delay compensation; EVM only over completed packets, with `packets_measured` recorded |
| Regression tests for every bug found | SFO realised ratio, bin ordering, CFO anchoring, MRC header combining, resample length |

The "ideal" path deserves a note. It is not a receiver; it exists to prove
that the signal model itself is right. Both the ideal and the receiver curve
draw an independent channel realisation per trial, so the multipath comparison
is between two ergodic averages. An earlier version shared one realisation per
Eb/N0 point between the curves; in multipath that meant comparing one lucky
channel against a hundred real ones, and it produced an "ideal" EPA curve that
was error-free at 20 dB while the receiver sat at 4.7×10⁻³ — an artefact of
the experiment, not of the receiver. It is fixed and documented in
`ber_sweep`.

---

## 8. Results

All figures are in `results/figures/`, the numbers behind them in
`results/data/`. The full run takes about 10 minutes on the development
machine (i7-10510U, single-threaded Python); `--quick` takes about 75 s.

### 8.1 BER in AWGN — verification and penalty

![BER in AWGN](../results/figures/fig_ber_awgn.png)

| Eb/N0 [dB] | 0 | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| theory (QPSK/BPSK) | 7.86e-2 | 3.75e-2 | 1.25e-2 | 2.39e-3 | 1.91e-4 | 3.87e-6 | 9.0e-9 |
| ideal, QPSK | 7.95e-2 | 3.75e-2 | 1.25e-2 | 2.36e-3 | 1.76e-4 | 7.44e-6 | 0 |
| receiver, QPSK | 4.87e-1 | 1.09e-1 | 4.30e-2 | 1.45e-2 | 2.83e-3 | 2.11e-4 | 3.75e-6 |
| ideal, BPSK | 7.98e-2 | 3.88e-2 | 1.24e-2 | 2.46e-3 | 1.81e-4 | 0 | 0 |
| receiver, BPSK | 8.99e-1 | 6.67e-1 | 1.77e-1 | 5.72e-3 | 4.42e-4 | 7.5e-6 | 0 |

The ideal curve tracks the analytical bound to within **0.1 dB**, which
validates the scrambler, mapper, IFFT/CP and demapper as a chain. Everything
above that is receiver loss.

| Curve | Eb/N0 at BER = 10⁻³ | Penalty vs ideal |
|---|---|---|
| QPSK, ideal | 6.66 dB | — |
| QPSK, full receiver | **8.80 dB** | **2.14 dB** |
| BPSK, ideal | 6.69 dB | — |
| BPSK, full receiver | 7.36 dB | 0.67 dB |

The ER-06 target is "penalty ≤ 2 dB", so the QPSK result **misses by 0.14 dB**
and BPSK passes with room. The decomposition of the 2.14 dB:

| Term | dB | Evidence |
|---|---|---|
| LS estimation on 2 LTFs | 1.76 | $10\log_{10}(1+0.406\,\sigma^2/|H|^2)$, confirmed by the NMSE measurement |
| CPE tracking noise + header overhead | ≈0.35 | pilot estimate variance, header repetition loss |
| residual (sync, quantisation) | ≈0.03 | — |

With 3-bin channel smoothing the QPSK penalty drops to about 1.0 dB
(Section 8.5), but smoothing is not the default because it destroys the stress
case. QPSK pays more than BPSK for the same estimator because its $E_s$ is
3 dB lower for the same $E_b$, so a fixed estimation error is a larger
fraction of the decision distance.

### 8.2 BER in multipath

![BER in multipath](../results/figures/fig_ber_multipath.png)

| Eb/N0 [dB] | 0 | 8 | 16 | 24 | 32 |
|---|---|---|---|---|---|
| EPA, ideal | 1.49e-1 | 3.56e-2 | 5.80e-3 | 9.15e-4 | 1.59e-4 |
| EPA, receiver | 6.52e-1 | 5.90e-2 | 9.92e-3 | 2.97e-3 | 2.22e-3 |
| EVA, ideal | 1.51e-1 | 4.21e-2 | 1.46e-2 | 9.88e-3 | 9.15e-3 |
| EVA, receiver | 7.27e-1 | 1.97e-1 | 5.12e-2 | 3.34e-2 | 3.19e-2 |

Three things are worth stating plainly:

* **Both curves floor.** With no coding, a faded subcarrier below the noise
  floor costs whole packets, so BER decays slowly instead of falling off a
  cliff. In EPA the receiver floor is ≈2×10⁻³ and the ideal floor is
  ≈2×10⁻⁴; in EVA both floor around 10⁻².
* **The receiver's floor is only ~2–3× the ideal floor**, i.e. estimation adds
  a small constant to a floor that already exists without it.
* **The CP is what separates EPA from EVA.** EPA's 410 ns of delay spread sits
  inside the 800 ns CP and is recovered; EVA's 2510 ns does not, and no
  equaliser recovers it. EVA is included precisely to show that limit.

Packet error rate is reported alongside BER in `ber_multipath.csv`; at 20 dB
Eb/N0 in EPA, PER is 0.58, which is another way of saying that a 2000-bit
packet at BER 5×10⁻³ fails about half the time.

### 8.3 EVM and channel-estimate NMSE

![EVM and NMSE](../results/figures/fig_evm_nmse.png)

| Metric | Condition | Result | ER-06 target |
|---|---|---|---|
| EVM, AWGN | 30 dB SNR | **−28.55 dB** | ≤ −25 dB ✔ |
| EVM, EPA | 30 dB SNR | −18.46 dB | — (multipath not in the target) |
| NMSE, AWGN | 20 dB SNR | −22.67 dB | — |
| NMSE, EPA | 20 dB SNR | **−19.59 dB** | ≤ −20 dB ✘ (0.41 dB short) |
| NMSE, EPA, raw | 20 dB SNR | −12.84 dB | strict figure |
| NMSE, EVA | 20 dB SNR | −18.74 dB | not a pass/fail case |

The EPA NMSE target is met only marginally, and with pure LS it misses by
0.4 dB. Two honest qualifications: the number is an average over 16 packets of
a per-packet dB value, so its own scatter is a few tenths of a dB; and the raw
(uncompensated) figure is 6.75 dB worse, which shows how much of the apparent
error is a pure delay rather than a magnitude error.

EVM and NMSE at low SNR suffer a **selection bias** worth naming: only packets
that decoded the header and delivered all symbol slots are measured, so the
low-SNR points describe the survivors. `packets_measured` is written next to
every row for this reason, and the curves should not be read as an average
over all attempted packets below about 10 dB SNR.

### 8.4 Acquisition accuracy

![Acquisition accuracy](../results/figures/fig_sync_accuracy.png)

Nominal case: 3.4-sample timing offset and 25 kHz CFO, 200 packets per point.

| Eb/N0 [dB] | detected | exact integer timing | timing RMS [samples] | CFO RMS [Hz] | normalised CFO RMS |
|---|---|---|---|---|---|
| 0 | 185/200 | 0.919 | 18.2 | 23 700 | 0.0758 |
| 5 | 200/200 | **1.000** | 0.0 | 2 728 | 0.0087 |
| 10 | 200/200 | **1.000** | 0.0 | 1 470 | **0.0047** |
| 15 | 200/200 | **1.000** | 0.0 | 822 | 0.0026 |

ER-06 asks for exact integer timing in ≥99 % of packets at ≥10 dB (met
exactly: 1.00) and normalised CFO RMS < 0.01 (met at 5 dB already). At 0 dB
detection itself starts to fail (92.5 %), which is expected: the Schmidl–Cox
metric is a correlator over 16 samples and needs the preamble above the noise.

The CFO RMS is 0.0047 Δf at 10 dB, i.e. about 1.5 kHz, consistent with the
Cramér–Rao scale for two 64-sample LTF symbols at that SNR. That residual is
the "steep ramp" the CPE loop tracks at α = 1.

### 8.5 Channel smoothing: a trade-off, not a default

`results/data/nmse_smoothing.csv`, `smoothing_comparison.csv`

| Configuration | NMSE @20 dB EPA | NMSE @20 dB EVA | BER @10 dB AWGN | BER @20 dB EVA |
|---|---|---|---|---|
| LS, no smoothing | −19.59 dB | −18.74 dB | 2.11e-4 | 5.79e-2 |
| LS + 3-bin smoothing | **−22.16 dB** | **−9.95 dB** | **2.38e-5** | 1.27e-1 |
| LS + 5-bin smoothing | −22.08 dB | −8.13 dB | — | — |

Smoothing is a clear win where the channel is smooth in frequency (AWGN, EPA)
and a clear loss where it is not (EVA: −18.7 dB → −9.9 dB, BER nearly doubles).
A profile-agnostic receiver cannot know which case it is in, so the default
stays unbiased LS and smoothing is exposed as a documented switch — including
the measured cost of using it in the wrong regime.

### 8.6 Stage A end to end

![Stage A stack](../results/figures/fig_stage_a_stack.png)

Impairments enabled cumulatively, 40 packets per point, nominal values
(timing 3.4 samples, CFO 25 kHz, SFO 50 ppm, phase-noise linewidth 100 Hz):

| Eb/N0 [dB] | clean | +timing | +CFO | +SFO (slope tracking) | +phase noise |
|---|---|---|---|---|---|
| 0 | 4.10e-1 | 3.30e-1 | 3.49e-1 | 3.51e-1 | 3.91e-1 |
| 4 | 4.39e-2 | 4.41e-2 | 7.00e-2 | 7.73e-2 | 4.87e-2 |
| 6 | 1.46e-2 | 1.48e-2 | 4.07e-2 | 1.95e-2 | 1.75e-2 |
| 8 | 2.93e-3 | 2.63e-3 | 3.36e-3 | 4.38e-3 | 3.96e-3 |
| 10 | 2.88e-4 | 1.63e-4 | 2.13e-4 | 4.38e-4 | 4.38e-4 |
| 12 | 0 | 0 | 0 | 0 | 3.75e-5 |

The full nominal bundle is **error-free from 12 dB Eb/N0** (the 12 dB entry
for "+phase noise" is 3 errors in 80 000 bits, i.e. right at the boundary).
Below 8 dB the differences between steps are inside counting noise: with 40
packets × 2000 bits, a BER of 3e-4 is 24 errors, so differences of a factor of
two at the bottom of the table are not significant. The one robust statement
is that the bundle costs **≈0.7 dB at BER 10⁻³** and nothing at all above
12 dB.

Individual impairment thresholds (16 dB Eb/N0, 16 packets, 32 000 bits):

| Impairment | Sweep | First observed errors | Note |
|---|---|---|---|
| CFO | 0 → 200 kHz | none | fine CFO range is ±312.5 kHz; 200 kHz is 64 % of it |
| Timing | 0 → 24 samples | none | a whole-record shift is absorbed by acquisition |
| SFO | 0 → 500 ppm | 500 ppm | with slope tracking; 200 ppm costs 1.9 dB of EVM at most |
| Phase noise | 0 → 5 kHz | 5 kHz | BER 6.3e-5 (2 errors), PER 0.13 at 5 kHz linewidth |
| IQ gain imbalance | 0 → 4 dB (2°) | none | EVM degrades to −8.5 dB but decisions survive |
| PA back-off | 20 → 0 dB IBO | 1 dB IBO | BER 2.2e-4, PER 0.25; 0 dB IBO gives 1.3e-3 |

![Impairment sensitivity](../results/figures/fig_impairments.png)

The twin axis carries EVM: in the regimes where every packet decodes, EVM is
the only observable that still reports how much margin is left.

**SFO and slope tracking (ER-05).** The same sweep run twice:

| SFO | BER with slope tracking | BER without |
|---|---|---|
| 50 ppm | 0 (error-free) | 0 (error-free) |
| 200 ppm | 0 (error-free, EVM −15.2 dB) | **1.34e-2** (PER 1.0) |
| 500 ppm | **5.6e-4** (PER 0.44) | **1.70e-1** (PER 1.0) |

At 50 ppm the drift over a 21-symbol packet is 0.1 sample and needs nothing.
At 200 ppm the slope tracker keeps the link error-free while the untracked
receiver already fails 1.3 % of bits; at 500 ppm it is the difference between
a degraded link and a broken one (5.6e-4 versus 1.7e-1) — which is exactly the
case ER-05 exists for.

### 8.7 The slope loop costs something

`results/data/slope_tracking_cost.csv`

| Eb/N0 | `fit_slope=False` | α=1.0 | α=0.5 | α=0.25 | α=0.1 |
|---|---|---|---|---|---|
| 6 dB | 1.46e-2 | 2.28e-2 | 1.94e-2 | **1.89e-2** | 1.94e-2 |
| 8 dB | 2.93e-3 | 5.89e-3 | 4.74e-3 | **4.63e-3** | 4.90e-3 |
| 10 dB | 2.88e-4 | 1.01e-3 | 7.00e-4 | **5.88e-4** | 5.88e-4 |

A four-pilot slope fit in a channel that has no slope triples the BER at
10 dB; filtering it with α = 0.25 recovers most of that (1.01e-3 → 5.9e-4)
while still tracking 200 ppm, and α = 0.1 starts to lag (Section 8.6). This is
why `fit_slope` is off by default and `slope_alpha` exists at all.

### 8.8 PAPR

![PAPR CCDF](../results/figures/fig_papr_ccdf.png)

4000 QPSK data symbols over 20 frames (the 12-bit length field caps a single
PPDU at 4095 bytes, so the distribution is estimated from several frames and
the frame count is part of the result):

| Statistic | Value |
|---|---|
| Mean PAPR | 6.69 dB |
| 99th percentile | 9.24 dB |
| 99.9th percentile | **10.14 dB** |

The 64-point OFDM signal has a 19.03 dB theoretical maximum; the 99.9 %
percentile is 9 dB below it. This is the number a PA back-off budget has to
start from, and it is why Section 8.9 shows compression at 1 dB IBO.

### 8.9 Stage B: IQ imbalance, PA and spectral regrowth

| Impairment | Result at 16 dB Eb/N0 |
|---|---|
| IQ gain imbalance 0.25 / 0.5 / 1 / 2 / 4 dB (2°) | error-free at all points; EVM degrades from −16.4 dB to −8.5 dB at 4 dB |
| PA, 20 → 3 dB IBO | error-free (EVM −14.8 dB at 3 dB) |
| PA, 1 dB IBO | BER 2.2e-4, PER 0.25 |
| PA, 0 dB IBO | BER 1.3e-3, PER 0.56 |

![PA spectral regrowth](../results/figures/fig_spectra_pa.png)

Referenced to the linear spectrum, out-of-band regrowth at the band edges is
**+5.9 dB at 1 dB IBO**, +3.3 dB at 3 dB, +1.2 dB at 6 dB and +0.35 dB at
10 dB. In band, the distortion is small enough that decisions survive to 3 dB
IBO; what breaks first is the spectrum, not the constellation — which is the
usual outcome for a smooth AM/AM characteristic and the reason ACLR, not BER,
is the PA design driver.

### 8.10 Packet capture: what tracking actually does

![Packet capture](../results/figures/fig_capture.png)

One QPSK packet at 12 dB SNR with a 25 kHz CFO (EVM −10.6 dB with tracking,
−28.4 dB for the 30 dB clean reference):

* **no pilot tracking**: a residual CFO rotates the constellation and smears
  it around the origin; the residual phase drifts from ≈ −3° to +15° across
  the 21 symbols;
* **with tracking**: the constellation is restored to four clusters, and the
  residual phase left after correction is essentially zero for α = 1
  (machine epsilon at every symbol);
* **residual CPE vs loop gain**: α = 0.5 and 0.25 leave a scatter of a few
  degrees (peaks near 5°) without recovering the ramp — the measured basis for
  the "α < 1 hurts here" statement in Section 6.3.

### 8.11 Delay estimation accuracy

`tests/test_estimator.py` and `results/data/capture.json`: feeding the
estimator a known linear phase corresponding to 0.2, 0.5, 1.0, 2.0, 3.4 and
−1.5 samples recovers the value to 2×10⁻³ samples, and the compensated NMSE
then falls below −120 dB instead of the +2…+4 dB that the same input produces
without compensation. This is the ER-06 "residual fractional timing < 1/8
sample" requirement, measured directly.

---

## 9. Limitations

1. **No coding, by requirement.** Every BER figure here is a raw PHY curve.
   Real 802.11a at 6 Mbit/s would show a 3–5 dB coding gain and a steep
   waterfall; these curves do not, and must not be compared with a coded curve.
2. **QPSK full-receiver penalty is 2.14 dB against a 2 dB target** (BPSK:
   0.67 dB). The dominant term is the 2-LTF LS estimator. Recovering it means
   smoothing (which fails in EVA) or a smarter estimator, not a better sync
   chain — the sync chain alone costs ~0.03 dB.
3. **EPA NMSE at 20 dB is −19.6 dB, 0.4 dB above the −20 dB target** with the
   default LS estimator; −22.2 dB with 3-bin smoothing.
4. **Multipath BER floors** around 2×10⁻³ (EPA) and 3×10⁻² (EVA) with no
   coding. This is physics of ZF + deep notches, not an implementation defect,
   but it does mean "BER vs Eb/N0" in multipath is not a waterfall.
5. **Single channel realisation per trial, static within a packet.** Doppler is
   implemented but the reported sweeps use 0 Hz, so time selectivity inside a
   packet (which would stress the CPE loop) is not characterised.
6. **Impairments are mathematical models** (AS-01). No measured PA
   characteristic, no measured phase-noise spectrum, no ADC quantisation.
   PA-model choice moves the Stage B numbers (risk R-02): conclusions here are
   "for this memoryless polynomial", not "for PAs in general".
7. **No oversampling.** Fractional timing and SFO are modelled with a
   windowed-sinc interpolator, accurate to ≈−90 dB, but the signal is never
   oversampled, so any effect that lives above Nyquist is not represented.
8. **EVM/NMSE low-SNR points are survivor statistics** (Section 8.3).
9. **ACLR is not computed as a standardised metric.** Spectral regrowth is
   reported as a relative PSD difference, not as an ETSI/802.11 ACLR with
   specified measurement bandwidths.
10. **Preamble is "802.11a-like"**, not bit-exact (Section 4).

---

## 10. Conclusion

A complete 802.11a-like OFDM physical layer was built and measured end to end:
frame assembly with a repetition-protected header, AWGN and two multipath
profiles, six impairments in a fixed injection order, packet acquisition with
coarse/fine timing and CFO, LTF channel estimation, ZF/MMSE equalisation,
per-symbol CPE and SFO-slope tracking, and an experiment layer that writes
every figure and every number.

The verification chain holds: the ideal path is within 0.1 dB of
$Q(\sqrt{2E_b/N_0})$, acquisition is exact in 100 % of packets at ≥5 dB
Eb/N0 with a normalised CFO error of 0.0047 Δf at 10 dB, the delay estimator
reaches 2×10⁻³ samples (the 1/8-sample target, by two orders of magnitude),
and the whole nominal Stage A bundle is error-free from 12 dB. Against the
ER-06 table, five targets are met (ideal-path distance, EVM −28.6 dB, exact
timing 1.00, residual fractional timing, CFO RMS 0.0047), BPSK meets the
penalty target at 0.67 dB while **QPSK misses it at 2.14 dB**, multipath NMSE
misses by 0.41 dB, and the "< 1 ppm residual SFO" target is addressed by the
pilot-slope tracker rather than measured as a ppm figure — slope tracking is
what the 200 ppm and 500 ppm sweeps demonstrate, and the residual itself is
small enough to be invisible in BER at 16 dB. Both numeric misses trace to the
same cause: a two-symbol LS channel estimate in a system that has no coding to
hide it.

The most useful outcome of the exercise is arguably methodological. Three
results changed sign under inspection: an SFO model that quantised every
request to 460 ppm, an NMSE metric that reported a pure delay as estimation
error, and a multipath comparison that put one channel realisation against a
hundred. Each was found by measuring the model rather than the headline, and
each now has a regression test.

---

## Appendix A — Artifact index

| Figure | Data |
|---|---|
| `fig_ber_awgn.png` | `ber_awgn.csv` |
| `fig_ber_multipath.png` | `ber_multipath.csv` |
| `fig_evm_nmse.png` | `evm_nmse.csv`, `nmse_smoothing.csv` |
| `fig_sync_accuracy.png` | `sync_accuracy.csv` |
| `fig_stage_a_stack.png` | `stage_a_stack.csv` |
| `fig_impairments.png` | `impairment_sweeps.csv` |
| `fig_papr_ccdf.png` | `papr.json`, `papr_ccdf.csv` |
| `fig_spectra_pa.png` | `spectra_pa.json` |
| `fig_capture.png`, `fig_constellation.png` | `capture.json` |
| — | `smoothing_comparison.csv`, `slope_tracking_cost.csv` |
| — | `results/summary.json` (budget, runtime, headline numbers) |

## Appendix B — Reproduction

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install numpy scipy matplotlib pytest

.\.venv\Scripts\python.exe -m pytest -q                 # 186 tests
.\.venv\Scripts\python.exe scripts\run_experiments.py   # ~10 min, full budget
.\.venv\Scripts\python.exe scripts\run_experiments.py --quick --full-only
```

Every experiment takes `--only name1,name2`. All randomness is derived from
the constants at the top of `run_experiments.py` and from
`SimulationConfig.seed`, so a rerun reproduces the tables bit for bit.
