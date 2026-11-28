"""Transmitter: frame assembly (UR-04, ER-02).

The transmitter is deliberately pure: it takes bits and a configuration and
returns samples plus the ground truth needed for verification. Front-end
distortion (PA, IQ imbalance) is *not* applied here; it belongs to the
impairment layer so that a clean reference waveform always exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Modulation, Numerology, SimulationConfig
from .mapper import bits_to_symbols
from .ofdm import modulate
from .preamble import (
    DATA_OFFSET,
    LTF_S1_OFFSET,
    PREAMBLE_SAMPLES,
    SIGNAL_OFFSET,
    build_preamble,
    signal_bits,
    signal_symbol,
)
from .scrambler import scramble
from .subcarrier import N_DATA, allocate, pilot_polarity

__all__ = ["Frame", "bits_per_ofdm_symbol", "symbols_for_bytes", "build_frame"]


@dataclass(frozen=True)
class Frame:
    """Transmitted packet plus the ground truth required for verification."""

    samples: np.ndarray
    bits: np.ndarray            # padded payload bits, pre-scrambling
    modulation: Modulation
    n_sym: int
    payload_bytes: int
    signal_bits: np.ndarray
    pilots: np.ndarray          # per-symbol pilot polarity (n_sym,)
    data_symbols: np.ndarray    # (n_sym, 48) transmitted constellation points
    scrambled_bits: np.ndarray  # padded bits after scrambling
    preamble_samples: int = PREAMBLE_SAMPLES
    signal_offset: int = SIGNAL_OFFSET
    data_offset: int = DATA_OFFSET
    ltf_s1_offset: int = LTF_S1_OFFSET
    meta: dict = field(default_factory=dict)

    @property
    def useful_bits(self) -> int:
        return self.payload_bytes * 8


def bits_per_ofdm_symbol(modulation: Modulation) -> int:
    return N_DATA * modulation.bits_per_symbol


def symbols_for_bytes(payload_bytes: int, modulation: Modulation) -> int:
    """Number of OFDM data symbols needed for a payload, padding included."""
    n_bits = payload_bytes * 8
    per_symbol = bits_per_ofdm_symbol(modulation)
    return -(-n_bits // per_symbol)


def _pad_to_symbol(bits: np.ndarray, per_symbol: int) -> np.ndarray:
    remainder = bits.size % per_symbol
    if remainder == 0:
        return bits
    return np.concatenate(
        [bits, np.zeros(per_symbol - remainder, dtype=np.uint8)]
    )


def build_frame(bits: np.ndarray, config: SimulationConfig) -> Frame:
    """Assemble a complete PPDU from payload bits."""
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    num = config.numerology
    mod = config.modulation

    # The SIGNAL field carries the true payload length, so derive it from the
    # bits actually supplied rather than from the configuration default.
    payload_bytes = int(np.ceil(bits.size / 8))
    if not 0 < payload_bytes < (1 << 12):
        raise ValueError(
            f"payload of {payload_bytes} bytes does not fit the 12-bit length field"
        )

    per_symbol = bits_per_ofdm_symbol(mod)
    padded = _pad_to_symbol(bits, per_symbol)
    n_sym = padded.size // per_symbol

    # The scrambler state is fixed by the standard, not by the simulation
    # seed: it is a whitening sequence, not a security parameter.
    scrambled = scramble(padded)
    symbols = bits_to_symbols(scrambled, mod).reshape(n_sym, N_DATA)

    pilots = pilot_polarity(n_sym)
    pilot_grid = np.outer(pilots, np.ones(4, dtype=np.complex128))

    data_grids = np.stack(
        [allocate(symbols[i], pilot_grid[i]) for i in range(n_sym)]
    )
    data_samples = modulate(data_grids, num).ravel()

    sig = signal_symbol(mod, payload_bytes, num)
    preamble = build_preamble(num)

    samples = np.concatenate([preamble, sig, data_samples])

    return Frame(
        samples=samples,
        bits=padded,
        modulation=mod,
        n_sym=n_sym,
        payload_bytes=payload_bytes,
        signal_bits=signal_bits(mod, payload_bytes),
        pilots=pilots,
        data_symbols=symbols,
        scrambled_bits=scrambled,
        meta={
            "seed": config.seed,
            "bits_per_symbol": mod.bits_per_symbol,
            "total_samples": int(samples.size),
        },
    )
