"""Metrics: bit errors, EVM, PAPR (ER-06).

Every metric is defined once, here, with its convention stated, because
BER and EVM numbers that "look right" but use different references are the
easiest way to publish a wrong result.

Bit-error accounting
--------------------
:func:`count_bit_errors` uses the *end-to-end* definition: a bit that was
transmitted but never delivered (because the header failed or the record was
truncated) counts as an error. This is stricter than "errors among correctly
decoded bits" and it is the honest choice for a packet-oriented link: a
receiver that delivers nothing has not delivered the bits correctly.

EVM
---
RMS EVM as defined by IEEE 802.11::

    EVM = sqrt( sum|S_rx - S_ref|^2 / sum|S_ref|^2 )

computed on equalised symbols against the transmitted constellation points.
It is a *composite* metric: it contains thermal noise, channel-estimation
error and residual phase error, which is exactly why it is useful as a
single-number health indicator.

PAPR
----
``PAPR = max|x|^2 / mean|x|^2`` per OFDM symbol (useful part only, CP
excluded), reported as a dB value. The CCDF is empirical over symbols, which
is the only definition that makes sense for a finite realisation; the
number of symbols used must be reported alongside it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "BitErrors",
    "count_bit_errors",
    "evm",
    "evm_db",
    "papr_db",
    "papr_ccdf",
    "snr_from_evm_db",
]


@dataclass(frozen=True)
class BitErrors:
    """Bit-error tally that can be summed across Monte-Carlo trials."""

    errors: int = 0
    bits: int = 0
    packets: int = 0
    packets_failed: int = 0

    @property
    def rate(self) -> float:
        return self.errors / self.bits if self.bits else float("nan")

    @property
    def packet_error_rate(self) -> float:
        return self.packets_failed / self.packets if self.packets else float("nan")

    def __add__(self, other: "BitErrors") -> "BitErrors":
        if not isinstance(other, BitErrors):
            return NotImplemented
        return BitErrors(
            errors=self.errors + other.errors,
            bits=self.bits + other.bits,
            packets=self.packets + other.packets,
            packets_failed=self.packets_failed + other.packets_failed,
        )

    def as_dict(self) -> dict:
        return {
            "errors": self.errors,
            "bits": self.bits,
            "ber": self.rate,
            "packets": self.packets,
            "packets_failed": self.packets_failed,
            "per": self.packet_error_rate,
        }


def count_bit_errors(transmitted: np.ndarray, received: np.ndarray) -> BitErrors:
    """End-to-end bit errors: undelivered bits count as errors."""
    tx = np.asarray(transmitted, dtype=np.uint8).ravel()
    rx = np.asarray(received, dtype=np.uint8).ravel()
    common = min(tx.size, rx.size)
    mismatches = int(np.sum(tx[:common] != rx[:common]))
    missing = abs(tx.size - rx.size)
    errors = mismatches + missing
    return BitErrors(errors=errors, bits=tx.size, packets=1, packets_failed=int(errors > 0))


def evm(equalized: np.ndarray, reference: np.ndarray) -> float:
    """RMS EVM (linear) of equalised symbols against ideal constellation points."""
    a = np.asarray(equalized, dtype=np.complex128).ravel()
    b = np.asarray(reference, dtype=np.complex128).ravel()
    n = min(a.size, b.size)
    if n == 0:
        return float("nan")
    a, b = a[:n], b[:n]
    denom = float(np.sum(np.abs(b) ** 2))
    if denom == 0:
        return float("nan")
    return float(np.sqrt(np.sum(np.abs(a - b) ** 2) / denom))


def evm_db(equalized: np.ndarray, reference: np.ndarray) -> float:
    value = evm(equalized, reference)
    return float(20.0 * np.log10(value)) if value > 0 else float("-inf")


def snr_from_evm_db(value_db: float) -> float:
    """SNR implied by an EVM value (single-carrier, unit-peak reference)."""
    return float(-value_db)


def papr_db(symbols: np.ndarray, numerology_cp: int = 0) -> np.ndarray:
    """Per-symbol PAPR in dB, CP excluded.

    Parameters
    ----------
    symbols : complex array, shape (n_sym, n_samples) or (n_samples,)
    numerology_cp : int
        If non-zero, that many leading samples of each row are dropped as a
        cyclic prefix before computing the ratio.
    """
    x = np.asarray(symbols, dtype=np.complex128)
    if x.ndim == 1:
        x = x[None, :]
    if numerology_cp:
        x = x[:, numerology_cp:]
    peak = np.max(np.abs(x) ** 2, axis=1)
    mean = np.mean(np.abs(x) ** 2, axis=1)
    return 10.0 * np.log10(peak / mean)


def papr_ccdf(papr_values_db: np.ndarray, thresholds_db: np.ndarray) -> np.ndarray:
    """Empirical P(PAPR > threshold) for each threshold."""
    values = np.asarray(papr_values_db, dtype=np.float64).ravel()
    thresholds = np.asarray(thresholds_db, dtype=np.float64).ravel()
    if values.size == 0:
        return np.full(thresholds.shape, np.nan)
    return np.array([np.mean(values > t) for t in thresholds])
