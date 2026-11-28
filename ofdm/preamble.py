"""Preamble and header construction (ER-02).

Frame layout (samples at 20 MSps):

    [0, 160)     STF   10 x 16 samples, 16-sample period
    [160, 192)   LTF CP
    [192, 256)   LTF S1
    [256, 320)   LTF S2
    [320, 400)   SIGNAL
    [400, ...)   DATA symbols

Provenance of the frequency-domain sequences: the 802.11a tables as
reproduced in the literature. They are validated *structurally* here
(12 non-zero bins at +/-4..+/-24 and a 16-sample period for the STF; 52
non-zero +/-1 bins for the LTF) rather than bit-for-bit against the
standard document, and this limitation is recorded in the README.

Power convention: every preamble section is normalised to unit average
sample power, identical to the data symbols. The LTF therefore yields a
channel estimate on exactly the same amplitude scale as the payload, which
is a correctness requirement for equalisation, not a cosmetic choice.
"""

from __future__ import annotations

import numpy as np

from .config import Modulation, Numerology
from .ofdm import time_scale, unitary_ifft
from .subcarrier import N_FFT, to_bins

__all__ = [
    "STF_SUBCARRIERS",
    "LTF_SUBCARRIERS",
    "STF_VALUES",
    "LTF_VALUES",
    "STF_SAMPLES",
    "LTF_SAMPLES",
    "LTF_CP_SAMPLES",
    "SIGNAL_SAMPLES",
    "PREAMBLE_SAMPLES",
    "LTF_S1_OFFSET",
    "SIGNAL_OFFSET",
    "DATA_OFFSET",
    "stf_grid",
    "ltf_grid",
    "stf_time",
    "ltf_time",
    "ltf_section",
    "build_preamble",
    "signal_bits",
    "decode_signal_bits",
    "signal_symbol",
]

STF_SAMPLES = 160
LTF_CP_SAMPLES = 32
LTF_SYMBOL_SAMPLES = 64
LTF_SECTION_SAMPLES = LTF_CP_SAMPLES + 2 * LTF_SYMBOL_SAMPLES  # 160
SIGNAL_SAMPLES = 80
PREAMBLE_SAMPLES = STF_SAMPLES + LTF_SECTION_SAMPLES  # 320

LTF_S1_OFFSET = STF_SAMPLES + LTF_CP_SAMPLES          # 192
SIGNAL_OFFSET = STF_SAMPLES + LTF_SECTION_SAMPLES     # 320
DATA_OFFSET = SIGNAL_OFFSET + SIGNAL_SAMPLES          # 400

_SUB = np.arange(-26, 27)

# ---------------------------------------------------------------- sequences
_STF = np.zeros(53, dtype=np.complex128)
_STF[2] = 1 + 1j      # k = -24
_STF[6] = -1 + 1j     # k = -20
_STF[10] = 1 + 1j     # k = -16
_STF[14] = -1 - 1j    # k = -12
_STF[18] = -1 - 1j    # k = -8
_STF[22] = 1 + 1j     # k = -4
_STF[30] = -1 - 1j    # k = +4
_STF[34] = -1 - 1j    # k = +8
_STF[38] = 1 + 1j     # k = +12
_STF[42] = 1 + 1j     # k = +16
_STF[46] = 1 + 1j     # k = +20
_STF[50] = 1 + 1j     # k = +24
_STF *= np.sqrt(13.0 / 6.0)

_LTF = np.array(
    [
        1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1,
        1, -1, 1, 1, 1, 1, 0, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1,
        -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1,
    ],
    dtype=np.complex128,
)

STF_SUBCARRIERS = tuple(int(k) for k in _SUB[np.abs(_STF) > 0])
LTF_SUBCARRIERS = tuple(int(k) for k in _SUB[np.abs(_LTF) > 0])
STF_VALUES = tuple(complex(v) for v in _STF[np.abs(_STF) > 0])
LTF_VALUES = tuple(complex(v) for v in _LTF[np.abs(_LTF) > 0])


def _grid_from(subcarrier_values: np.ndarray, numerology: Numerology) -> np.ndarray:
    grid = np.zeros(numerology.n_fft, dtype=np.complex128)
    grid[to_bins(_SUB)] = subcarrier_values
    return grid


def stf_grid(numerology: Numerology | None = None) -> np.ndarray:
    """Frequency-domain STF, length ``n_fft``."""
    num = numerology or Numerology()
    return _grid_from(_STF, num)


def ltf_grid(numerology: Numerology | None = None) -> np.ndarray:
    """Frequency-domain LTF, length ``n_fft`` (reference for channel estimation)."""
    num = numerology or Numerology()
    return _grid_from(_LTF, num)


def _unit_rms(x: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(np.abs(x) ** 2))
    if rms == 0:
        raise ValueError("cannot normalise a zero signal")
    return x / rms


def stf_time(numerology: Numerology) -> np.ndarray:
    """Time-domain STF: 10 repetitions of the 16-sample pattern."""
    grid = stf_grid(numerology)
    x = unitary_ifft(grid, numerology) * time_scale(numerology.n_fft)
    x = _unit_rms(x)
    period = numerology.n_fft // 4  # 16 for the 802.11a baseline
    if not np.allclose(x, np.roll(x, period), atol=1e-9):
        raise AssertionError("STF is not periodic with n_fft/4 samples")
    return np.tile(x[:period], STF_SAMPLES // period)


def ltf_time(numerology: Numerology) -> tuple[np.ndarray, np.ndarray]:
    """The two 64-sample LTF symbols (identical)."""
    grid = ltf_grid(numerology)
    s = _unit_rms(unitary_ifft(grid, numerology) * time_scale(numerology.n_fft))
    return s.copy(), s.copy()


def ltf_section(numerology: Numerology) -> np.ndarray:
    """CP + two LTF symbols = 160 samples."""
    s1, s2 = ltf_time(numerology)
    cp = s1[-LTF_CP_SAMPLES:]
    return np.concatenate([cp, s1, s2])


def build_preamble(numerology: Numerology) -> np.ndarray:
    """STF + LTF section = 320 samples."""
    return np.concatenate([stf_time(numerology), ltf_section(numerology)])


# ------------------------------------------------------------ SIGNAL field
def signal_bits(modulation: Modulation, payload_bytes: int) -> np.ndarray:
    """24 information bits: rate(2) + length(12) + reserved(9) + parity(1)."""
    if not 0 <= payload_bytes < (1 << 12):
        raise ValueError(f"payload_bytes must fit in 12 bits, got {payload_bytes}")
    rate = 0 if modulation is Modulation.BPSK else 1
    body = np.zeros(23, dtype=np.uint8)
    body[0] = (rate >> 1) & 1
    body[1] = rate & 1
    for i in range(12):
        body[2 + i] = (payload_bytes >> (11 - i)) & 1
    parity = int(body.sum() % 2)
    return np.concatenate([body, np.array([parity], dtype=np.uint8)])


def decode_signal_bits(bits: np.ndarray) -> tuple[Modulation, int] | None:
    """Decode 24 SIGNAL bits; ``None`` if the parity check fails."""
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.size != 24:
        raise ValueError(f"expected 24 SIGNAL bits, got {bits.size}")
    if int(bits[:23].sum() % 2) != int(bits[23]):
        return None
    rate = (int(bits[0]) << 1) | int(bits[1])
    if rate not in (0, 1):
        return None
    length = 0
    for i in range(12):
        length = (length << 1) | int(bits[2 + i])
    modulation = Modulation.BPSK if rate == 0 else Modulation.QPSK
    return modulation, length


def signal_symbol(
    modulation: Modulation,
    payload_bytes: int,
    numerology: Numerology,
) -> np.ndarray:
    """The 80-sample SIGNAL symbol: 24 bits repeated twice over 48 subcarriers."""
    bits = signal_bits(modulation, payload_bytes)
    doubled = np.concatenate([bits, bits])          # 48 BPSK symbols
    symbols = 1.0 - 2.0 * doubled.astype(np.float64)
    from .subcarrier import allocate  # local import avoids a cycle at module load

    grid = allocate(symbols.astype(np.complex128), np.ones(4, dtype=np.complex128))
    from .ofdm import modulate

    return modulate(grid, numerology).ravel()
