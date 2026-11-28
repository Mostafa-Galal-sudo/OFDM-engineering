"""Channel models: AWGN and tapped-delay-line multipath (UR-09, ER-03).

Presets are 3GPP-style power-delay profiles, chosen because their numbers
are published and therefore reviewable:

    EPA  7 taps, max delay 410 ns,  RMS ~45 ns  -> inside the 800 ns CP
    EVA  9 taps, max delay 2510 ns, RMS ~357 ns -> beyond the CP (ISI)

EPA is the nominal multipath case for an 802.11a-like air interface; EVA
deliberately violates the CP and is reported as a stress case, never as a
pass/fail criterion.

Tap coefficients are complex circular Gaussian with variance equal to the
normalised tap power (Rayleigh). This is not cosmetic: with real, zero-phase
taps the frequency response sums coherently and the received power depends
on the profile, which would silently corrupt every SNR figure. With
Rayleigh taps, E[|H(f)|^2] = sum(p_i) = 1 at every frequency.

The realisation is drawn once per packet (block fading) and is returned so
that NMSE is measured against the channel the receiver actually saw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ChannelConfig, ChannelMode, Numerology
from .link import noise_variance

__all__ = [
    "PRESETS",
    "ChannelRealization",
    "preset_taps",
    "channel_powers",
    "realize",
    "frequency_response",
    "jakes_gains",
    "apply_tdl",
    "add_awgn",
    "apply_channel",
]

# (delays_ns, powers_db)
PRESETS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "epa": (
        (0.0, 30.0, 70.0, 90.0, 110.0, 190.0, 410.0),
        (0.0, -1.0, -2.0, -3.0, -8.0, -17.2, -20.8),
    ),
    "eva": (
        (0.0, 30.0, 150.0, 310.0, 370.0, 710.0, 1090.0, 1730.0, 2510.0),
        (0.0, -1.5, -1.4, -3.6, -0.6, -9.1, -7.0, -12.0, -16.9),
    ),
    "flat": ((0.0,), (0.0,)),
}


@dataclass(frozen=True)
class ChannelRealization:
    """One draw of a static (or Doppler-smoothed) channel."""

    delays: np.ndarray
    powers: np.ndarray
    gains: np.ndarray

    def frequency_response(self, numerology: Numerology) -> np.ndarray:
        k = np.arange(-numerology.n_fft // 2, numerology.n_fft // 2)
        f = k * numerology.subcarrier_spacing
        h = np.sum(
            self.gains[:, None]
            * np.exp(-2j * np.pi * f[None, :] * self.delays[:, None]),
            axis=0,
        )
        grid = np.zeros(numerology.n_fft, dtype=np.complex128)
        grid[k % numerology.n_fft] = h
        return grid


def preset_taps(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (delays_s, linear_powers) for a named preset, unit total power."""
    key = name.lower()
    if key not in PRESETS:
        raise ValueError(f"unknown channel preset {name!r}; known: {sorted(PRESETS)}")
    delays_ns, powers_db = PRESETS[key]
    delays = np.asarray(delays_ns, dtype=np.float64) * 1e-9
    powers = 10.0 ** (np.asarray(powers_db, dtype=np.float64) / 10.0)
    return delays, powers / powers.sum()


def channel_powers(cfg: ChannelConfig) -> tuple[np.ndarray, np.ndarray]:
    """Resolve the configuration into (delays_s, normalised linear powers)."""
    if cfg.taps is not None:
        delays = np.asarray(cfg.taps[0], dtype=np.float64)
        powers = 10.0 ** (np.asarray(cfg.taps[1], dtype=np.float64) / 10.0)
        return delays, powers / powers.sum()
    if cfg.mode is ChannelMode.AWGN:
        return np.array([0.0]), np.array([1.0])
    preset = "eva" if cfg.mode is ChannelMode.STRESS else cfg.preset
    return preset_taps(preset)


def realize(
    cfg: ChannelConfig,
    rng: np.random.Generator,
    deterministic: bool = False,
) -> ChannelRealization:
    """Draw tap coefficients (Rayleigh, or unit real gains when deterministic)."""
    delays, powers = channel_powers(cfg)
    if deterministic or cfg.mode is ChannelMode.AWGN:
        gains = np.sqrt(powers).astype(np.complex128)
    else:
        gains = np.sqrt(powers / 2.0) * (
            rng.standard_normal(powers.size) + 1j * rng.standard_normal(powers.size)
        )
    return ChannelRealization(delays=delays, powers=powers, gains=gains)


def frequency_response(
    realization: ChannelRealization,
    numerology: Numerology,
) -> np.ndarray:
    """Static channel frequency response on the 64-bin FFT grid (NMSE reference)."""
    return realization.frequency_response(numerology)


def jakes_gains(
    t: np.ndarray,
    doppler_hz: float,
    rng: np.random.Generator,
    n_paths: int = 16,
) -> np.ndarray:
    """Sum-of-sinusoids Doppler process, normalised to unit average power."""
    if doppler_hz <= 0:
        return np.ones_like(t, dtype=np.complex128)
    angles = rng.uniform(0.0, np.pi, n_paths)
    phases = rng.uniform(0.0, 2.0 * np.pi, n_paths)
    components = np.exp(
        1j * (2.0 * np.pi * doppler_hz * np.cos(angles)[None, :] * t[:, None]
              + phases[None, :])
    )
    g = components.sum(axis=1) / np.sqrt(n_paths)
    # Over a short packet the sinusoids do not decorrelate, so the realised
    # power drifts from unity; rescale so that the intended average is exact.
    return g / np.sqrt(np.mean(np.abs(g) ** 2))


def apply_tdl(
    x: np.ndarray,
    delays: np.ndarray,
    gains: np.ndarray,
    fs: float,
    doppler_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Linear time-varying tapped-delay-line filter (zero-padded, no wrap)."""
    x = np.asarray(x, dtype=np.complex128)
    n = x.size
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    X = np.fft.fft(x, nfft)
    freqs = np.fft.fftfreq(nfft, d=1.0 / fs)

    gains_t = jakes_gains(np.arange(nfft) / fs, doppler_hz, rng) if doppler_hz > 0 else None

    y = np.zeros(nfft, dtype=np.complex128)
    for tau, g in zip(delays, gains):
        if g == 0:
            continue
        tap = np.fft.ifft(X * np.exp(-2j * np.pi * freqs * tau))
        if gains_t is not None:
            tap = tap * gains_t
        y += g * tap
    return y[:n]


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Complex circular AWGN referenced to unit average signal power."""
    sigma2 = noise_variance(snr_db)
    noise = np.sqrt(sigma2 / 2.0) * (
        rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size)
    )
    return x + noise


def apply_channel(
    x: np.ndarray,
    cfg: ChannelConfig,
    numerology: Numerology,
    rng: np.random.Generator,
    realization: ChannelRealization | None = None,
) -> tuple[np.ndarray, np.ndarray, ChannelRealization]:
    """Apply the configured channel; return (rx, true_H, realisation)."""
    real = realization if realization is not None else realize(cfg, rng)
    true_h = real.frequency_response(numerology)

    if cfg.mode is ChannelMode.AWGN:
        return add_awgn(x, cfg.snr_db, rng), true_h, real

    y = apply_tdl(x, real.delays, real.gains, numerology.fs, cfg.doppler_hz, rng)
    return add_awgn(y, cfg.snr_db, rng), true_h, real
