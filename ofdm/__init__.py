"""OFDM PHY simulation package.

Stage 0 (deterministic core): configuration, subcarrier map, scrambler,
mapper, IFFT/CP core, link-budget conventions.
"""

__version__ = "0.1.0"

from .config import (  # noqa: F401
    ChannelConfig,
    ChannelMode,
    ImpairmentConfig,
    Modulation,
    Numerology,
    SimulationConfig,
)
from .link import (  # noqa: F401
    data_rate_bps,
    ebn0_to_snr_db,
    noise_variance,
    snr_to_ebn0_db,
    theoretical_ber,
    throughput_bps,
)
from .mapper import bits_to_symbols, constellation, symbols_to_bits  # noqa: F401
from .ofdm import add_cp, demodulate, modulate, remove_cp  # noqa: F401
from .scrambler import descramble, scramble  # noqa: F401
from .subcarrier import (  # noqa: F401
    DATA_BINS,
    DATA_SUBCARRIERS,
    N_ACTIVE,
    N_DATA,
    N_PILOT,
    PILOT_BINS,
    PILOT_SUBCARRIERS,
    allocate,
    extract_data,
    extract_pilots,
    pilot_polarity,
)

__all__ = [
    "ChannelConfig",
    "ChannelMode",
    "ImpairmentConfig",
    "Modulation",
    "Numerology",
    "SimulationConfig",
    "data_rate_bps",
    "ebn0_to_snr_db",
    "noise_variance",
    "snr_to_ebn0_db",
    "theoretical_ber",
    "throughput_bps",
    "bits_to_symbols",
    "constellation",
    "symbols_to_bits",
    "add_cp",
    "demodulate",
    "modulate",
    "remove_cp",
    "descramble",
    "scramble",
    "DATA_BINS",
    "DATA_SUBCARRIERS",
    "N_ACTIVE",
    "N_DATA",
    "N_PILOT",
    "PILOT_BINS",
    "PILOT_SUBCARRIERS",
    "allocate",
    "extract_data",
    "extract_pilots",
    "pilot_polarity",
]
