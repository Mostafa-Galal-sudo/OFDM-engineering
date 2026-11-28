"""Receiver: acquisition, channel estimation, equalisation, tracking, demapping.

The receiver is a linear pipeline that mirrors the transmitter stage by stage.
It never inspects the transmitter's ground truth: every decision is taken from
the received samples alone. The reference frame is accepted only to compute
*reporting* metrics (EVM), and those metrics are marked as diagnostic.

Signal-level bookkeeping worth stating explicitly, because getting it wrong is
invisible until the BER curve is mysteriously 0.9 dB off:

    per-sample noise variance        sigma2
    noise variance in the 64-bin grid   sigma2 * N_active / N
    information SNR in the grid      (N / N_active) / sigma2

The ``N_active/N`` factor is the unitary-FFT scaling from :mod:`ofdm.ofdm`
used backwards, and it is why MMSE receives a grid-domain ``sigma2`` measured
from the two LTF symbols rather than the link-budget value.

Timing model
------------
``synchronize`` returns the sample index of the first LTF *symbol* (the
64-sample part after the 32-sample CP), so:

    LTF S1        [ltf_start,      ltf_start + 64)
    LTF S2        [ltf_start + 64, ltf_start + 128)
    SIGNAL        [payload_start + 16, payload_start + 80)
    data symbol i [payload_start + 80 + 80i + 16, ... + 64)

i.e. every extracted symbol is a full 64-sample FFT window with its CP
dropped, and the window is guaranteed to sit inside the CP as long as the
timing estimate is accurate to fewer than 16 samples -- which is a property
the timing tests assert rather than assume.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Modulation, Numerology, SimulationConfig
from .equalizer import equalize
from .estimator import estimate_channel
from .mapper import symbols_to_bits
from .ofdm import time_scale, unitary_fft
from .preamble import decode_signal_bits
from .scrambler import descramble
from .subcarrier import (
    DATA_BINS,
    N_DATA,
    N_FFT,
    PILOT_BINS,
    extract_data,
    pilot_polarity,
)
from .sync import SyncResult, synchronize
from .tracking import SUBCARRIER_ORDER, PhaseEstimate, pilot_phase

__all__ = ["RxResult", "receive", "grid_of", "estimate_sigma2"]

_EPS = 1e-12
SIGNAL_SAMPLES = 80
DATA_SAMPLES = 80


@dataclass(frozen=True)
class RxResult:
    """Receiver output plus the diagnostics needed by the experiment layer."""

    detected: bool
    header_ok: bool
    bits: np.ndarray
    modulation: Modulation | None
    payload_bytes: int
    n_sym: int
    sync: SyncResult | None
    h_est: np.ndarray
    sigma2: float
    equalized: np.ndarray            # (n_sym, 48) after tracking
    grids: np.ndarray                # (n_sym, 64) raw FFT grids
    phases: np.ndarray               # (n_sym,) common phase removed [rad]
    slopes: np.ndarray               # (n_sym,) slope removed [rad/subcarrier]
    evm: float = float("nan")
    data_snr_db: float = float("nan")

    @property
    def evm_db(self) -> float:
        return float(20.0 * np.log10(self.evm)) if self.evm > 0 else float("-inf")

    @property
    def complete(self) -> bool:
        """True when every symbol named by the header was received."""
        return self.n_sym > 0 and self.equalized.shape[0] == self.n_sym


def grid_of(segment: np.ndarray, numerology: Numerology) -> np.ndarray:
    """64-sample time window -> frequency grid on the transmitter's amplitude scale."""
    segment = np.asarray(segment, dtype=np.complex128)
    if segment.size != numerology.n_fft:
        raise ValueError(f"expected {numerology.n_fft} samples, got {segment.size}")
    return unitary_fft(segment, numerology) / time_scale(numerology.n_fft)


def estimate_sigma2(s1: np.ndarray, s2: np.ndarray) -> float:
    """Noise variance in the grid domain from two LTF symbols.

    ``s1 - s2 = n1 - n2`` has variance ``2 * sigma2`` because the two symbols
    carry the same data and the same (static) channel. This is the only
    noise estimate available before the payload is decoded, and it needs no
    knowledge of the channel.
    """
    active = np.abs(s1) > 0
    diff = s1[active] - s2[active]
    if diff.size == 0:
        return 0.0
    return float(np.mean(np.abs(diff) ** 2) / 2.0)


def _blank(reason: str) -> RxResult:
    return RxResult(
        detected=False,
        header_ok=False,
        bits=np.zeros(0, dtype=np.uint8),
        modulation=None,
        payload_bytes=0,
        n_sym=0,
        sync=None,
        h_est=np.zeros(N_FFT, dtype=np.complex128),
        sigma2=0.0,
        equalized=np.zeros((0, N_DATA), dtype=np.complex128),
        grids=np.zeros((0, N_FFT), dtype=np.complex128),
        phases=np.zeros(0),
        slopes=np.zeros(0),
    )


def receive(
    samples: np.ndarray,
    config: SimulationConfig,
    reference: object | None = None,
    equalizer: str = "zf",
    smoothing: int = 0,
    fit_slope: bool = False,
    cfo_compensation: bool = True,
    tracking: bool = True,
    tracking_alpha: float = 1.0,
    slope_alpha: float = 0.25,
) -> RxResult:
    """Demodulate a packet.

    Parameters
    ----------
    samples : complex array
        Received baseband samples. Leading noise before the packet is fine.
    config : SimulationConfig
        Modulation and numerology; the payload length comes from the header,
        not from this object.
    reference : Frame, optional
        Transmitted frame. Used **only** for the EVM diagnostic; removing it
        cannot change a single decoded bit.
    equalizer : {"zf", "mmse"}
    smoothing : int
        Channel-estimate smoothing width over the active subcarriers.
    fit_slope : bool
        Track the linear phase slope across pilots as well as the common
        phase. Off by default: with four pilots the slope estimate is noisy
        and only pays off when a genuine timing drift is present.
    cfo_compensation : bool
        Disable to measure how much of the link survives without CFO
        correction (a diagnostic, not a supported mode).
    tracking : bool
        Enable pilot-based residual phase tracking.
    tracking_alpha : float
        Gain of the first-order tracking loop, in (0, 1]. ``1.0`` (the
        default) applies the instantaneous per-symbol estimate, which is what
        an 802.11a receiver does. Smaller values average across symbols and
        were measured to *hurt* here: the fine CFO estimate from two 64-sample
        LTF symbols has a standard deviation of about 2 kHz at 10 dB Eb/N0, so
        the residual is a steep phase ramp (0.05-0.1 rad/symbol) and a lagging
        loop leaves a steady-state error an order of magnitude larger than the
        measurement noise it removes. The knob is kept because it becomes the
        right choice once the CFO estimate is accurate, e.g. when a real
        oscillator's offset is tracked by a second-order loop.
    slope_alpha : float
        Gain of the loop that filters the *slope* across symbols, used only
        when ``fit_slope`` is enabled. It is a separate, much smaller gain on
        purpose: a sampling-frequency offset changes the slope by only
        ``2 pi eps N_cp_equiv / N`` per symbol (1.6e-3 rad/subcarrier per
        symbol at 200 ppm), while a four-pilot slope fit has a standard
        deviation of several 1e-3 rad/subcarrier. The slope is therefore a
        very slow ramp buried in noise, so filtering it costs a small lag and
        removes most of the measurement noise. Measured: unconditional
        ``slope_alpha = 1`` loses ~2 dB at 6 dB Eb/N0 in AWGN, ``0.25``
        recovers most of it while still tracking 200 ppm.
    """
    samples = np.asarray(samples, dtype=np.complex128).ravel()
    num = config.numerology
    n_fft = num.n_fft

    sync = synchronize(samples, num)
    if not sync.detected or sync.ltf_start < 0:
        return _blank("no packet detected")

    if cfo_compensation:
        n = np.arange(samples.size, dtype=np.float64)
        # The origin is sample 0, not the packet start. A carrier offset is a
        # physical rotation of the received signal, so correcting it with
        # ``exp(-j2 pi f n / fs)`` leaves only the residual ``2 pi df n / fs``.
        # Anchoring the correction at ``ltf_start`` instead would leave an
        # extra constant ``exp(j 2 pi f_cfo ltf_start / fs)`` (1.2 rad at
        # 20 kHz) which is invisible in BER -- it cancels in the equaliser --
        # but would make the channel estimate, and therefore every NMSE
        # figure, off by that constant.
        phase = np.exp(-2j * np.pi * sync.cfo_hz * n / num.fs)
        corrected = samples * phase
    else:
        corrected = samples

    ltf1 = corrected[sync.ltf_start : sync.ltf_start + n_fft]
    ltf2 = corrected[sync.ltf_start + n_fft : sync.ltf_start + 2 * n_fft]
    if ltf1.size != n_fft or ltf2.size != n_fft:
        return _blank("truncated LTF")

    s1 = grid_of(ltf1, num)
    s2 = grid_of(ltf2, num)
    h_est = estimate_channel(np.stack([s1, s2]), num, smoothing=smoothing)
    sigma2 = estimate_sigma2(s1, s2)

    def equalized_grid(segment: np.ndarray) -> np.ndarray:
        return equalize(grid_of(segment, num), h_est, method=equalizer, sigma2=sigma2)

    # ---------------------------------------------------------- SIGNAL field
    sig_start = sync.payload_start + num.n_cp
    sig_segment = corrected[sig_start : sig_start + n_fft]
    if sig_segment.size != n_fft:
        return _blank("truncated SIGNAL")

    sig_grid = equalized_grid(sig_segment)
    sig_symbols = extract_data(sig_grid)
    if sig_symbols.size != 48:
        return _blank("SIGNAL layout mismatch")
    # Repetition protection (AD-03): the 24 SIGNAL bits are carried twice, once
    # on each half of the 48 data subcarriers. Combining them is maximum-ratio:
    # after ZF the residual noise on bin i has variance sigma^2/|h_i|^2, so the
    # ML weight is |h_i|^2. A flat average would let a deep fade contribute as
    # much as a strong bin, which is precisely the case that kills the header.
    weights = np.abs(h_est[DATA_BINS]) ** 2
    w1, w2 = weights[:24], weights[24:]
    total = np.where(w1 + w2 > _EPS, w1 + w2, _EPS)
    combined = (sig_symbols[:24] * w1 + sig_symbols[24:] * w2) / total
    header_bits = symbols_to_bits(combined, Modulation.BPSK)
    header = decode_signal_bits(header_bits)

    base = RxResult(
        detected=True,
        header_ok=header is not None,
        bits=np.zeros(0, dtype=np.uint8),
        modulation=None,
        payload_bytes=0,
        n_sym=0,
        sync=sync,
        h_est=h_est,
        sigma2=sigma2,
        equalized=np.zeros((0, N_DATA), dtype=np.complex128),
        grids=np.zeros((0, N_FFT), dtype=np.complex128),
        phases=np.zeros(0),
        slopes=np.zeros(0),
    )
    if header is None:
        return base

    modulation, payload_bytes = header
    bits_per_symbol = N_DATA * modulation.bits_per_symbol
    n_sym = -(-payload_bytes * 8 // bits_per_symbol)

    # ----------------------------------------------------------- data symbols
    grids = np.empty((n_sym, n_fft), dtype=np.complex128)
    equalized = np.empty((n_sym, N_DATA), dtype=np.complex128)
    phases = np.empty(n_sym)
    slopes = np.empty(n_sym)

    h_pilots = h_est[PILOT_BINS]
    h_pilots = np.where(np.abs(h_pilots) < _EPS, _EPS + 0j, h_pilots)
    polarity = pilot_polarity(n_sym)
    received = 0
    phase_state = 0.0
    slope_state = 0.0
    if not 0.0 < tracking_alpha <= 1.0:
        raise ValueError(f"tracking_alpha must be in (0, 1], got {tracking_alpha}")
    if not 0.0 < slope_alpha <= 1.0:
        raise ValueError(f"slope_alpha must be in (0, 1], got {slope_alpha}")

    for i in range(n_sym):
        start = sync.payload_start + DATA_SAMPLES + i * DATA_SAMPLES + num.n_cp
        segment = corrected[start : start + n_fft]
        if segment.size != n_fft:
            break
        grid = grid_of(segment, num)
        grids[i] = grid

        # The pilot polarity sequence p_n = +/-1 is defined by the standard and
        # is therefore known to the receiver; it is not payload information.
        estimate: PhaseEstimate = pilot_phase(
            grid[PILOT_BINS],
            h_pilots,
            reference=float(polarity[i]),
            fit_slope=fit_slope,
        )
        if not tracking:
            phase_state = 0.0
            slope_state = 0.0
        elif i == 0:
            phase_state = estimate.intercept
            slope_state = estimate.slope
        else:
            phase_state += tracking_alpha * (estimate.intercept - phase_state)
            slope_state += slope_alpha * (estimate.slope - slope_state)
        phases[i] = phase_state
        slopes[i] = slope_state

        corrected_grid = grid * np.exp(-1j * (phase_state + slope_state * SUBCARRIER_ORDER))
        equalized[i] = extract_data(
            equalize(corrected_grid, h_est, method=equalizer, sigma2=sigma2)
        )
        received += 1

    if received == 0:
        return base

    grids = grids[:received]
    equalized = equalized[:received]
    phases = phases[:received]
    slopes = slopes[:received]

    raw_bits = symbols_to_bits(equalized.ravel(), modulation)
    bits = descramble(raw_bits)[: payload_bytes * 8]

    evm = float("nan")
    if reference is not None:
        truth = np.asarray(getattr(reference, "data_symbols"), dtype=np.complex128)[:received]
        if truth.shape == equalized.shape and truth.size:
            err = equalized - truth
            evm = float(np.sqrt(np.mean(np.abs(err) ** 2) / np.mean(np.abs(truth) ** 2)))

    decided = bits_to_decisions(equalized, modulation)
    err = equalized - decided
    power = float(np.mean(np.abs(decided) ** 2))
    mse = float(np.mean(np.abs(err) ** 2))
    data_snr_db = float(10.0 * np.log10(power / mse)) if mse > 0 else float("inf")

    return RxResult(
        detected=True,
        header_ok=True,
        bits=bits,
        modulation=modulation,
        payload_bytes=payload_bytes,
        n_sym=n_sym,
        sync=sync,
        h_est=h_est,
        sigma2=sigma2,
        equalized=equalized,
        grids=grids,
        phases=phases,
        slopes=slopes,
        evm=evm,
        data_snr_db=data_snr_db,
    )


def bits_to_decisions(symbols: np.ndarray, modulation: Modulation) -> np.ndarray:
    """Re-map hard decisions back to constellation points (decision-directed error)."""
    from .mapper import bits_to_symbols

    symbols = np.asarray(symbols, dtype=np.complex128)
    flat = symbols.ravel()
    decisions = bits_to_symbols(symbols_to_bits(flat, modulation), modulation)
    return decisions.reshape(symbols.shape)
