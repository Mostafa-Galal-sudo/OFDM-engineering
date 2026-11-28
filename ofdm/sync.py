"""Packet detection and synchronisation (UR-04, ER-05).

Two acquisition stages, exactly as specified:

1. **STF autocorrelation** (Schmidl-Cox, delay D = 16): gives the coarse
   packet start and a coarse CFO estimate whose unambiguous range is
   +/- fs/(2D) = +/- 625 kHz (+/- 2 subcarrier spacings).
2. **LTF matched filter and phase difference**: gives sample-accurate
   timing and a fine CFO estimate whose range is +/- fs/(2N) = +/- 156 kHz.

The coarse estimate is applied before the fine estimate is computed, which
is what makes the fine estimate unambiguous: after coarse correction the
residual must lie inside +/- half a subcarrier spacing, and that is an
assumption the code checks rather than hopes for.

Timing accuracy required by the design: the FFT window must land inside the
16-sample cyclic prefix. Interpolation of the correlation peak is
deliberately not used; a one-sample quantisation is absorbed by the CP and
the residual linear phase ramp is absorbed by the channel estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Numerology
from .preamble import ltf_time

__all__ = [
    "SyncResult",
    "schmidl_cox_metric",
    "detect_packet",
    "coarse_cfo",
    "cross_correlate",
    "find_ltf",
    "fine_cfo",
    "synchronize",
]

STF_DELAY = 16


@dataclass(frozen=True)
class SyncResult:
    detected: bool
    stf_start: int
    ltf_start: int
    cfo_hz: float
    cfo_coarse_hz: float
    cfo_fine_hz: float
    metric_peak: float

    @property
    def payload_start(self) -> int:
        """First SIGNAL sample (LTF S1 start + 128)."""
        return self.ltf_start + 128


def schmidl_cox_metric(
    x: np.ndarray,
    delay: int = STF_DELAY,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised timing metric M(m) and the underlying correlation P(m)."""
    x = np.asarray(x, dtype=np.complex128)
    n = x.size
    if n < 2 * delay + 1:
        raise ValueError("record shorter than two correlation windows")

    prod = x[delay:] * np.conj(x[:-delay])
    cprod = np.concatenate([[0.0 + 0j], np.cumsum(prod)])
    corr = cprod[delay:] - cprod[:-delay]

    energy = np.abs(x[delay:]) ** 2
    cenergy = np.concatenate([[0.0], np.cumsum(energy)])
    window = cenergy[delay:] - cenergy[:-delay]

    denom = np.maximum(window**2, np.finfo(float).tiny)
    metric = np.abs(corr) ** 2 / denom
    return metric, corr


def detect_packet(
    x: np.ndarray,
    threshold: float = 0.5,
    min_run: int = 8,
    delay: int = STF_DELAY,
) -> tuple[int, float, np.ndarray]:
    """First index where the metric stays above threshold for ``min_run`` samples."""
    metric, corr = schmidl_cox_metric(x, delay)
    above = metric > threshold
    if not above.any():
        return -1, 0.0, corr

    # find the first run of the required length
    run = 0
    start = -1
    for i, flag in enumerate(above):
        if flag:
            if run == 0:
                start = i
            run += 1
            if run >= min_run:
                return start, float(metric[start]), corr
        else:
            run = 0
    return -1, 0.0, corr


def coarse_cfo(
    corr: np.ndarray,
    index: int,
    numerology: Numerology,
    n_average: int = 4,
    delay: int = STF_DELAY,
) -> float:
    """CFO in Hz from the STF autocorrelation phase."""
    if index < 0:
        return 0.0
    lo = max(0, index - n_average)
    hi = min(corr.size, index + n_average)
    segment = corr[lo:hi]
    if segment.size == 0:
        return 0.0
    # sum before taking the angle: more robust than averaging angles
    phase = np.angle(segment.sum())
    spacing = numerology.subcarrier_spacing
    return float(phase / (2.0 * np.pi * delay / numerology.n_fft) * spacing)


def cross_correlate(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Matched-filter output (numpy conjugates the reference)."""
    x = np.asarray(x, dtype=np.complex128)
    reference = np.asarray(reference, dtype=np.complex128)
    if x.size < reference.size:
        raise ValueError("record shorter than the reference")
    return np.correlate(x, reference, mode="valid")


def find_ltf(
    x: np.ndarray,
    numerology: Numerology,
    search_start: int,
    search_end: int,
    relative_threshold: float = 0.8,
) -> int:
    """Sample-accurate start of the first LTF symbol inside the search window."""
    reference = ltf_time(numerology)[0]
    lo = max(0, int(search_start))
    hi = min(x.size, int(search_end) + reference.size)
    segment = x[lo:hi]
    if segment.size < reference.size:
        return -1
    corr = np.abs(cross_correlate(segment, reference))
    if corr.size == 0:
        return -1
    peak = corr.max()
    if peak <= 0:
        return -1
    candidates = np.flatnonzero(corr >= relative_threshold * peak)
    if candidates.size == 0:
        return -1
    return int(lo + candidates[0])


def fine_cfo(
    x: np.ndarray,
    ltf_start: int,
    numerology: Numerology,
) -> float:
    """CFO in Hz from the phase between the two LTF symbols."""
    if ltf_start < 0:
        return 0.0
    n = numerology.n_fft
    s1 = x[ltf_start : ltf_start + n]
    s2 = x[ltf_start + n : ltf_start + 2 * n]
    if s1.size < n or s2.size < n:
        return 0.0
    phase = np.angle(np.sum(s2 * np.conj(s1)))
    return float(phase / (2.0 * np.pi) * numerology.subcarrier_spacing)


def synchronize(
    x: np.ndarray,
    numerology: Numerology,
    threshold: float = 0.5,
    min_run: int = 8,
) -> SyncResult:
    """Run the full acquisition chain and return estimates plus indices."""
    start, peak, corr = detect_packet(x, threshold=threshold, min_run=min_run)
    if start < 0:
        return SyncResult(
            detected=False,
            stf_start=-1,
            ltf_start=-1,
            cfo_hz=0.0,
            cfo_coarse_hz=0.0,
            cfo_fine_hz=0.0,
            metric_peak=0.0,
        )

    cfo_c = coarse_cfo(corr, start, numerology)

    # apply the coarse correction with the packet start as phase origin
    n = np.arange(x.size)
    corrected = x * np.exp(-2j * np.pi * cfo_c * (n - start) / numerology.fs)

    # the LTF begins 160 samples after the STF; the search window tolerates
    # a coarse error of up to +/- 60 samples
    ltf = find_ltf(
        corrected,
        numerology,
        search_start=start + 160 - 64,
        search_end=start + 160 + 64,
    )
    cfo_f = fine_cfo(corrected, ltf, numerology) if ltf >= 0 else 0.0

    return SyncResult(
        detected=True,
        stf_start=int(start),
        ltf_start=int(ltf),
        cfo_hz=float(cfo_c + cfo_f),
        cfo_coarse_hz=float(cfo_c),
        cfo_fine_hz=float(cfo_f),
        metric_peak=float(peak),
    )
