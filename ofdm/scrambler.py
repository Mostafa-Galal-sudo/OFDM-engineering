"""Data scrambler (802.11a generator polynomial x^7 + x^4 + 1).

Design note (documented deviation)
----------------------------------
The 802.11a scrambler is multiplicative: the LFSR is clocked by the data
stream, so the scrambling sequence depends on the payload. This simulation
uses the *additive* form (fixed PN sequence XOR payload), which is
statistically equivalent for BER purposes and becomes exactly equivalent
once the receiver knows the frame start -- which it does, by construction,
after packet acquisition (UR-04).

Consequence: scrambled output is bit-identical to the multiplicative form
only for the first 7 bits. This must be stated in the report's limitations
section; it does not affect BER, EVM or PAPR statistics.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

__all__ = ["DEFAULT_SEED", "POLYNOMIAL", "pn_bits", "scramble", "descramble"]

# S(x) = x^7 + x^4 + 1  ->  feedback taps at stages 7 and 4
POLYNOMIAL = (7, 4, 0)
LFSR_ORDER = 7

# 802.11a initial state 1011101 (stage 1 .. stage 7)
DEFAULT_SEED = 0b1011101


def _seed_to_state(seed: int) -> list[int]:
    """Expand an integer seed into stage values, stage 1 first."""
    if not 0 <= seed < (1 << LFSR_ORDER):
        raise ValueError(f"seed must fit in {LFSR_ORDER} bits, got {seed}")
    bits = [(seed >> (LFSR_ORDER - 1 - i)) & 1 for i in range(LFSR_ORDER)]
    if not any(bits):
        raise ValueError("all-zero seed locks the LFSR at zero")
    return bits


@lru_cache(maxsize=16)
def _pn_bits_cached(n_bits: int, seed: int) -> tuple[int, ...]:
    """Fibonacci LFSR for S(x) = x^7 + x^4 + 1.

    With the register holding the seven most recent outputs
    ``[o(n-7), ..., o(n-1)]``, the characteristic polynomial
    ``x^7 + x^4 + 1`` implies the recurrence::

        o(n) = o(n-7) XOR o(n-4)

    i.e. taps at register positions 0 and 3. (An earlier version tapped
    positions 6 and 3, which yields the degree-4 recurrence
    ``o(n) = o(n-1) XOR o(n-4)`` and a degenerate period of 15 -- caught by
    ``test_pn_sequence_is_maximal_length``.)
    """
    state = _seed_to_state(seed)
    out: list[int] = []
    for _ in range(n_bits):
        new_bit = state[0] ^ state[3]
        out.append(new_bit)
        state = state[1:] + [new_bit]
    return tuple(out)


def pn_bits(n_bits: int, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Return ``n_bits`` of the LFSR sequence as uint8 (0/1).

    The result is cached per (length, seed) because the same sequence is
    reused across every Monte-Carlo trial in an experiment.
    """
    if n_bits < 0:
        raise ValueError("n_bits must be non-negative")
    return np.asarray(_pn_bits_cached(int(n_bits), int(seed)), dtype=np.uint8)


def scramble(bits: np.ndarray, seed: int = DEFAULT_SEED) -> np.ndarray:
    """XOR the payload with the PN sequence."""
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.ndim != 1:
        raise ValueError("bits must be a 1-D array")
    return bits ^ pn_bits(bits.size, seed)


def descramble(bits: np.ndarray, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Inverse of :func:`scramble` (identical XOR operation)."""
    return scramble(bits, seed)
