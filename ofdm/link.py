"""Link-budget conventions: Eb/N0 <-> SNR, data rate, analytical BER.

The mapping is derived once here and used everywhere else. Mixing
conventions between modules is the most common source of silently wrong
BER curves, so no other module is allowed to convert between Eb/N0 and
SNR.

Derivation (unit average sample power, P_x = 1):

    energy per OFDM symbol       E_sym = N * P_x
    active subcarriers           N_active = 52  (48 data + 4 pilots)
    information bits per symbol  K     = N_data * log2(M) = 96 (QPSK)
    per-sample SNR               SNR   = P_x / sigma^2 = 1 / sigma^2

The per-subcarrier detection SNR is *not* SNR. The transmitted energy is
spread over N_active bins while the noise is spread over N bins, so

    SNR_bin = (N / N_active) * SNR

and that is the quantity the coherent detector sees. Consequently

    E_s/N0 = SNR_bin,        Eb/N0 = SNR_bin / log2(M)
    Eb/N0  = (N / (N_active * log2(M))) * SNR

An earlier version of this module used K/N = N_data*log2(M)/N, i.e. it
counted the 4 pilot subcarriers as if they carried information energy. That
is off by 96/104 = 0.35 dB, and it showed up as a constant 0.35 dB offset
between the simulated BER curve and ``theoretical_ber`` -- a *convention*
error, not a receiver defect. Caught by
``test_theoretical_bound_is_met_by_an_ideal_receiver``.

The cyclic prefix is excluded on both sides: it is pure overhead at the
transmitter, and the receiver discards both the CP samples and the noise on
them, so it does not enter the detection SNR.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erfc

from .config import Modulation, Numerology
from .subcarrier import N_ACTIVE, N_DATA

__all__ = [
    "ebn0_to_snr_db",
    "snr_to_ebn0_db",
    "noise_variance",
    "data_rate_bps",
    "throughput_bps",
    "qfunc",
    "theoretical_ber",
]


def _bits_per_symbol(modulation: Modulation, n_data: int) -> int:
    return n_data * modulation.bits_per_symbol


def ebn0_to_snr_db(
    ebn0_db: float,
    modulation: Modulation,
    numerology: Numerology,
    n_data: int = N_DATA,
    n_active: int = N_ACTIVE,
) -> float:
    """Convert Eb/N0 [dB] to per-sample SNR [dB] under the unit-power convention."""
    offset = 10.0 * np.log10(n_active * modulation.bits_per_symbol / numerology.n_fft)
    return float(ebn0_db + offset)


def snr_to_ebn0_db(
    snr_db: float,
    modulation: Modulation,
    numerology: Numerology,
    n_data: int = N_DATA,
    n_active: int = N_ACTIVE,
) -> float:
    """Inverse of :func:`ebn0_to_snr_db`."""
    return float(snr_db - (ebn0_to_snr_db(0.0, modulation, numerology, n_data, n_active)))


def noise_variance(snr_db: float) -> float:
    """Complex noise variance for unit average signal power."""
    return float(10.0 ** (-snr_db / 10.0))


def data_rate_bps(
    modulation: Modulation,
    numerology: Numerology,
    n_data: int = N_DATA,
) -> float:
    """Raw payload bit rate, excluding preamble and CP overhead [bit/s]."""
    return _bits_per_symbol(modulation, n_data) / numerology.t_sym


def throughput_bps(
    modulation: Modulation,
    numerology: Numerology,
    n_data: int = N_DATA,
    preamble_samples: int = 0,
    payload_symbols: int = 1,
) -> float:
    """End-to-end payload throughput including CP and preamble overhead."""
    payload_bits = _bits_per_symbol(modulation, n_data) * payload_symbols
    total_samples = (
        payload_symbols * numerology.n_samples_sym + preamble_samples
    )
    return payload_bits * numerology.fs / total_samples


def qfunc(x: np.ndarray | float) -> np.ndarray | float:
    """Gaussian Q-function."""
    return 0.5 * erfc(np.asarray(x, dtype=np.float64) / np.sqrt(2.0))


def theoretical_ber(ebn0_db: np.ndarray | float) -> np.ndarray | float:
    """Uncoded AWGN BER for BPSK and Gray-coded QPSK.

    Both orders share BER = Q(sqrt(2 Eb/N0)); QPSK differs only in that it
    carries two bits per symbol. This is the reference curve for ER-06.
    """
    ebn0_lin = 10.0 ** (np.asarray(ebn0_db, dtype=np.float64) / 10.0)
    return qfunc(np.sqrt(2.0 * ebn0_lin))
