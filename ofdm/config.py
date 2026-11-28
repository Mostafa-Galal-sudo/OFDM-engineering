"""System configuration and numerical baseline.

Implements:
    ERS-OFDM-001  ER-01  (fixed 802.11a-like numerical baseline)
                  UR-06  (802.11a-like numerology)
                  UR-08  (BPSK / QPSK only)

All numerical conventions are defined here and nowhere else. Every other
module must derive its constants from a ``Numerology`` instance rather than
hard-coding numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

__all__ = [
    "Modulation",
    "ChannelMode",
    "Numerology",
    "ImpairmentConfig",
    "ChannelConfig",
    "SimulationConfig",
]


class Modulation(str, Enum):
    """Supported modulation orders (UR-08)."""

    BPSK = "bpsk"
    QPSK = "qpsk"

    @property
    def bits_per_symbol(self) -> int:
        return 1 if self is Modulation.BPSK else 2

    @property
    def order(self) -> int:
        """Constellation size M."""
        return 1 << self.bits_per_symbol

    @property
    def label(self) -> str:
        return self.value.upper()


class ChannelMode(str, Enum):
    """Channel modes (UR-09, ER-03)."""

    AWGN = "awgn"
    MULTIPATH = "multipath"
    STRESS = "stress"


@dataclass(frozen=True)
class Numerology:
    """OFDM numerical baseline.

    Defaults reproduce the 802.11a air interface:
        20 MHz sampling, 64-point FFT, 312.5 kHz spacing, 0.8 us CP.

    The class is frozen: any parameter change must create a new instance, so
    that a configuration cannot drift underneath a running experiment.
    """

    fs: float = 20e6
    n_fft: int = 64
    n_cp: int = 16

    def __post_init__(self) -> None:
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs}")
        if self.n_fft <= 0 or (self.n_fft & (self.n_fft - 1)) != 0:
            raise ValueError(f"n_fft must be a power of two, got {self.n_fft}")
        if not 0 < self.n_cp < self.n_fft:
            raise ValueError(
                f"n_cp must satisfy 0 < n_cp < n_fft, got {self.n_cp} "
                f"with n_fft={self.n_fft}"
            )

    # ---- derived quantities (single source of truth) -------------------
    @property
    def subcarrier_spacing(self) -> float:
        """Delta f = fs / N [Hz]."""
        return self.fs / self.n_fft

    @property
    def t_u(self) -> float:
        """Useful symbol duration 1/delta_f [s]."""
        return self.n_fft / self.fs

    @property
    def t_cp(self) -> float:
        """Cyclic prefix duration [s]."""
        return self.n_cp / self.fs

    @property
    def t_sym(self) -> float:
        """Total OFDM symbol duration including CP [s]."""
        return (self.n_fft + self.n_cp) / self.fs

    @property
    def n_samples_sym(self) -> int:
        """Samples per OFDM symbol including CP."""
        return self.n_fft + self.n_cp

    @property
    def symbol_rate(self) -> float:
        """OFDM symbols per second [sym/s]."""
        return self.fs / self.n_samples_sym

    @property
    def cp_overhead(self) -> float:
        """Fraction of airtime spent in the cyclic prefix."""
        return self.n_cp / self.n_samples_sym


@dataclass(frozen=True)
class ImpairmentConfig:
    """Impairment set (UR-03).

    Stage A: timing, CFO, SFO, phase noise.
    Stage B: IQ imbalance, PA nonlinearity.

    Every block is disabled by default: a disabled block must be a true
    bypass, never a zero-valued no-op that still costs a code path.
    """

    # Stage A --------------------------------------------------------
    enable_timing: bool = False
    timing_offset_samples: float = 0.0

    enable_cfo: bool = False
    cfo_hz: float = 0.0

    enable_sfo: bool = False
    sfo_ppm: float = 0.0

    enable_phase_noise: bool = False
    phase_noise_linewidth_hz: float = 0.0

    # Stage B --------------------------------------------------------
    enable_iq: bool = False
    iq_gain_db: float = 0.0
    iq_phase_deg: float = 0.0

    enable_pa: bool = False
    pa_ibo_db: float = 10.0

    def stage_a_active(self) -> bool:
        return any(
            (
                self.enable_timing,
                self.enable_cfo,
                self.enable_sfo,
                self.enable_phase_noise,
            )
        )

    def stage_b_active(self) -> bool:
        return any((self.enable_iq, self.enable_pa))


@dataclass(frozen=True)
class ChannelConfig:
    """Channel description (UR-09, ER-03)."""

    mode: ChannelMode = ChannelMode.AWGN
    snr_db: float = 20.0
    doppler_hz: float = 0.0
    preset: str = "epa"
    # explicit tapped-delay-line override: (delays_s, powers_db)
    taps: tuple[tuple[float, ...], tuple[float, ...]] | None = None

    def __post_init__(self) -> None:
        if self.mode is ChannelMode.AWGN:
            if self.doppler_hz != 0.0:
                raise ValueError("doppler is only meaningful in multipath modes")
        if self.taps is not None:
            delays, powers = self.taps
            if len(delays) != len(powers):
                raise ValueError("taps: delays and powers must have equal length")
            if len(delays) == 0:
                raise ValueError("taps: at least one tap is required")
            if any(d < 0 for d in delays):
                raise ValueError("taps: delays must be non-negative")


@dataclass(frozen=True)
class SimulationConfig:
    """Complete configuration for one experiment run."""

    numerology: Numerology = Numerology()
    modulation: Modulation = Modulation.QPSK
    channel: ChannelConfig = ChannelConfig()
    impairments: ImpairmentConfig = ImpairmentConfig()
    payload_bytes: int = 1000
    seed: int = 0
