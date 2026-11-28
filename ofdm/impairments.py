"""RF impairments (UR-03).

Stage A (synchronisation): timing offset, CFO, SFO, phase noise.
Stage B (front-end):      IQ imbalance, PA nonlinearity.

Every function is a pure transformation: disabling a block must be a true
bypass, never a zero-valued no-op. Injection points follow AD-02:
PA and IQ are transmitter-side, the rest are receiver-side.

Normalisation rule for the PA: the output is rescaled to the input average
power. EVM is defined after gain removal, so without this the metric would
report the amplifier gain instead of its distortion.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "fractional_delay",
    "apply_timing",
    "apply_cfo",
    "apply_sfo",
    "apply_phase_noise",
    "apply_iq_imbalance",
    "apply_pa",
]


_FRAC_HALF_TAPS = 32


def fractional_delay(x: np.ndarray, delay_samples: float) -> np.ndarray:
    """Band-limited fractional delay by a Kaiser-windowed sinc interpolator.

    An FFT phase-ramp over a zero-padded record was tried first and rejected:
    it approximates the ideal interpolator by a Dirichlet kernel whose
    truncation error decays only as 1/N, leaving a ~-35 dB floor. A
    windowed-sinc FIR (65 taps, DC-normalised) is both accurate and cheap.

    Error budget: sidelobes below -90 dB for content up to 0.9 of Nyquist,
    which covers the 20 MHz OFDM band with margin.
    """
    x = np.asarray(x, dtype=np.complex128)
    if delay_samples == 0:
        return x.copy()
    k = _FRAC_HALF_TAPS
    j = np.arange(-k, k + 1)
    h = np.sinc(j - delay_samples) * np.kaiser(2 * k + 1, 8.6)
    h /= h.sum()
    return np.convolve(x, h)[k : k + x.size]


def _interpolator_bank(n_phases: int = 1024, half_taps: int = _FRAC_HALF_TAPS):
    """Windowed-sinc polyphase bank: one 64-tap filter per fractional phase.

    Returns the integer tap offsets (``arange(-k+1, k+1)``) and a
    ``(n_phases, taps)`` matrix of weights.
    """
    j = np.arange(-half_taps + 1, half_taps + 1, dtype=np.int64)
    phases = np.arange(n_phases, dtype=np.float64) / n_phases
    bank = np.sinc(j[None, :] - phases[:, None]) * np.kaiser(j.size, 8.6)[None, :]
    bank /= bank.sum(axis=1, keepdims=True)
    return j, bank


def apply_timing(x: np.ndarray, offset_samples: float) -> np.ndarray:
    """Integer + fractional sample delay (positive delays only)."""
    x = np.asarray(x, dtype=np.complex128)
    if offset_samples == 0:
        return x.copy()
    if offset_samples < 0:
        raise ValueError("timing offset must be non-negative")
    whole = int(np.floor(offset_samples))
    frac = offset_samples - whole
    y = fractional_delay(x, frac) if frac > 0 else x.copy()
    if whole:
        y = np.concatenate([np.zeros(whole, dtype=np.complex128), y])[: x.size]
    return y


def apply_cfo(x: np.ndarray, cfo_hz: float, fs: float) -> np.ndarray:
    """Carrier frequency offset: a constant rotation rate."""
    x = np.asarray(x, dtype=np.complex128)
    if cfo_hz == 0:
        return x.copy()
    t = np.arange(x.size) / fs
    return x * np.exp(2j * np.pi * cfo_hz * t)


def apply_sfo(x: np.ndarray, sfo_ppm: float, fs: float) -> np.ndarray:
    """Sampling-frequency offset: sample the waveform at ``n (1 + eps)``.

    Physical model: the receiver's ADC runs ``eps`` fast relative to the
    transmitter, so sample ``n`` is taken at analogue time ``n (1 + eps) / fs``.
    The record keeps its length and the packet therefore *drifts* inside the
    capture window -- that drift, plus the growing linear phase across
    subcarriers it produces, is the whole point of the impairment.

    Implementation note (a defect that was measured, then fixed): modelling
    SFO with ``scipy.signal.resample(x, floor(n / (1 + eps)))`` quantises the
    realised ratio to ``1/n``. For a 2176-sample record that is 460 ppm, so a
    requested 50 ppm and a requested 200 ppm produced *identical* waveforms
    and the same 15 % BER floor -- an artefact of the harness that would have
    been reported as an impairment result. The polyphase bank below applies
    the exact requested ratio with 1/1024-sample phase resolution.
    """
    x = np.asarray(x, dtype=np.complex128)
    if sfo_ppm == 0:
        return x.copy()
    eps = sfo_ppm * 1e-6
    if eps <= -1.0:
        raise ValueError("sfo_ppm must be greater than -1e6")
    k = _FRAC_HALF_TAPS
    n = x.size
    j, bank = _interpolator_bank()
    n_phases = bank.shape[0]

    # Zero-padded by k taps on each side so that every interpolation footprint
    # is inside the array; the record itself is the packet plus its zero tail.
    pad_right = k + int(np.ceil(max(0.0, (n - 1) * eps))) + k + 4
    padded = np.concatenate(
        [np.zeros(k, dtype=np.complex128), x, np.zeros(pad_right, dtype=np.complex128)]
    )

    pos = k + np.arange(n, dtype=np.float64) * (1.0 + eps)  # padded coordinates
    base = np.floor(pos).astype(np.int64)
    frac = pos - base
    phase = np.minimum((frac * n_phases).astype(np.int64), n_phases - 1)

    taps = base[:, None] + j[None, :]
    return np.sum(padded[taps] * bank[phase], axis=1)


def apply_phase_noise(
    x: np.ndarray,
    linewidth_hz: float,
    fs: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Wiener phase noise with 3-dB linewidth ``linewidth_hz``."""
    x = np.asarray(x, dtype=np.complex128)
    if linewidth_hz <= 0:
        return x.copy()
    sigma = np.sqrt(2.0 * np.pi * linewidth_hz / fs)
    phi = np.cumsum(rng.standard_normal(x.size) * sigma)
    return x * np.exp(1j * phi)


def apply_iq_imbalance(x: np.ndarray, gain_db: float, phase_deg: float) -> np.ndarray:
    """Frequency-independent IQ imbalance: y = alpha x + beta conj(x)."""
    x = np.asarray(x, dtype=np.complex128)
    if gain_db == 0 and phase_deg == 0:
        return x.copy()
    g = 10.0 ** (gain_db / 20.0)
    phi = np.deg2rad(phase_deg)
    alpha = 0.5 * (1.0 + g * np.exp(-1j * phi))
    beta = 0.5 * (1.0 - g * np.exp(1j * phi))
    return alpha * x + beta * np.conj(x)


def apply_pa(
    x: np.ndarray,
    ibo_db: float,
    a3: complex = -0.12 - 0.06j,
) -> np.ndarray:
    """Memoryless polynomial PA (AM/AM + AM/PM), output power renormalised.

    ``y = u + a3 |u|^2 u`` with ``u`` scaled so that the average input power
    sits ``ibo_db`` below the 1-dB compression region (|u| = 1).
    """
    x = np.asarray(x, dtype=np.complex128)
    if x.size == 0:
        return x.copy()
    p_in = float(np.mean(np.abs(x) ** 2))
    if p_in == 0:
        return x.copy()
    u = x / np.sqrt(p_in) * 10.0 ** (-ibo_db / 20.0)
    y = u + a3 * np.abs(u) ** 2 * u
    p_out = float(np.mean(np.abs(y) ** 2))
    return y * np.sqrt(p_in / p_out)
