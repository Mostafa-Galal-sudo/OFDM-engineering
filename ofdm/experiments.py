"""Experiment definitions: Monte-Carlo sweeps with reproducible stopping rules.

Everything here is a pure function of its arguments plus a seed: no global
state, no implicit RNG, no plotting. The plotting layer consumes the returned
row dictionaries, and the runner writes them to CSV/JSON, so every figure in
the report can be regenerated from the numbers stored beside it.

Stopping rule (ER-08): a BER point is accepted when it has accumulated at
least ``min_errors`` errors *and* ``min_bits`` bits, or when the packet cap is
reached. The achieved counts are always returned, never assumed, because a BER
point built from three errors is not a measurement of 1e-5.

Two reference curves appear throughout:

``theory``
    ``Q(sqrt(2 Eb/N0))`` -- the uncoded coherent bound for BPSK/QPSK.

``ideal``
    The same simulation with perfect synchronisation and perfect channel
    knowledge. This is a *verification* path, not a receiver: it exists to
    prove that mapping, OFDM core and demapping match the bound, so that any
    remaining gap can be attributed to the receiver rather than to the signal
    model. Both curves draw an independent channel realisation per trial, so
    the comparison is between two ergodic averages and not between one luck of
    the draw and a hundred.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .channel import ChannelMode, apply_tdl, realize
from .config import (
    ChannelConfig,
    ChannelMode as Mode,
    ImpairmentConfig,
    Modulation,
    Numerology,
    SimulationConfig,
)
from .equalizer import zf
from .estimator import nmse_db
from .link import ebn0_to_snr_db, theoretical_ber
from .mapper import symbols_to_bits
from .metrics import BitErrors, count_bit_errors, papr_ccdf, papr_db
from .rx import grid_of, receive
from .scrambler import descramble
from .subcarrier import PILOT_BINS, extract_data, pilot_polarity
from .tracking import pilot_phase
from .tx import build_frame

__all__ = [
    "NUM",
    "ber_sweep",
    "impairment_sweep",
    "impairment_stack",
    "sync_accuracy",
    "papr_statistics",
    "evm_nmse_sweep",
    "trial_capture",
    "spectral_comparison",
]

NUM = Numerology()
RECORD_TAIL = 96


def _seed_sequence(*parts: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([int(p) for p in parts])


def _channel_label(channel: ChannelConfig) -> tuple[str, str]:
    if channel.mode is Mode.AWGN:
        return "awgn", "-"
    if channel.mode is Mode.STRESS:
        return "stress", "eva"
    return "multipath", channel.preset


def _ideal_receive_bits(
    config: SimulationConfig,
    seed: int,
    rng: np.random.Generator,
    realization=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Verification path: exact timing, exact channel, AWGN only.

    The signal is still pushed through the same tapped-delay line as the
    receiver path when a realisation is supplied, so the two curves differ
    only in *knowledge*, not in the channel itself.
    """
    bits = rng.integers(0, 2, size=config.payload_bytes * 8, dtype=np.uint8)
    frame = build_frame(bits, config)
    num = config.numerology

    x = np.concatenate([frame.samples, np.zeros(RECORD_TAIL, dtype=np.complex128)])
    true_h = np.ones(num.n_fft, dtype=np.complex128)
    if realization is not None and config.channel.mode is not Mode.AWGN:
        x = apply_tdl(
            x,
            realization.delays,
            realization.gains,
            num.fs,
            config.channel.doppler_hz,
            rng,
        )
        true_h = realization.frequency_response(num)

    sigma2 = 10.0 ** (-config.channel.snr_db / 10.0)
    x = x + np.sqrt(sigma2 / 2.0) * (
        rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size)
    )

    start = frame.data_offset
    grids = np.array(
        [
            grid_of(x[start + num.n_samples_sym * i + num.n_cp : start + num.n_samples_sym * i + num.n_samples_sym], num)
            for i in range(frame.n_sym)
        ]
    )
    eq = np.array([extract_data(zf(g, true_h)) for g in grids])
    decoded = descramble(symbols_to_bits(eq.ravel(), config.modulation))
    return frame.bits, decoded[: frame.bits.size]


def ber_sweep(
    modulation: Modulation = Modulation.QPSK,
    ebn0_db=(0.0, 2.0, 4.0, 6.0, 8.0, 10.0),
    channel: ChannelConfig | None = None,
    curves=("theory", "ideal", "receiver"),
    payload_bytes: int = 250,
    max_packets: int = 600,
    min_errors: int = 100,
    min_bits: int = 1_000_000,
    seed: int = 0,
    **receiver_kwargs,
) -> list[dict]:
    """BER vs Eb/N0 for the requested curves."""
    from .sim import simulate

    channel = channel or ChannelConfig(mode=Mode.AWGN)
    mode_label, preset_label = _channel_label(channel)
    rows: list[dict] = []

    for ebn0 in ebn0_db:
        snr_db = ebn0_to_snr_db(float(ebn0), modulation, NUM)
        config = SimulationConfig(
            numerology=NUM,
            modulation=modulation,
            channel=replace(channel, snr_db=snr_db),
            payload_bytes=payload_bytes,
            seed=seed,
        )
        base = {
            "modulation": modulation.label,
            "mode": mode_label,
            "preset": preset_label,
            "ebn0_db": float(ebn0),
            "snr_db": float(snr_db),
        }
        if "theory" in curves:
            rows.append(
                {
                    **base,
                    "curve": "theory",
                    **BitErrors().as_dict(),
                    "ber": float(theoretical_ber(float(ebn0))),
                }
            )

        # Each trial gets its own channel realisation, for *both* curves. An
        # earlier version drew a single realisation per Eb/N0 point and shared
        # it between the ideal and the receiver curve; that made the ideal curve
        # a quasi-static result on one channel while the receiver averaged over
        # hundreds, and in multipath the two were then measuring different
        # channels (one lucky realisation can have no deep notch at all).
        if "ideal" in curves:
            totals = BitErrors()
            for s in range(min(max_packets, 200)):
                rng = np.random.default_rng(_seed_sequence(seed, s, 0x1DEA))
                realization = None
                if channel.mode is not Mode.AWGN:
                    realization = realize(
                        channel, np.random.default_rng(_seed_sequence(seed, s, 0x51D))
                    )
                bits, decoded = _ideal_receive_bits(config, s, rng, realization)
                totals = totals + count_bit_errors(bits, decoded)
                if totals.errors >= min_errors and totals.bits >= min_bits // 2:
                    break
            rows.append({**base, "curve": "ideal", **totals.as_dict()})

        if "receiver" in curves:
            totals = BitErrors()
            conditional = BitErrors()
            for s in range(max_packets):
                trial = simulate(config, seed=s, **receiver_kwargs)
                totals = totals + trial.bit_errors
                if trial.header_ok:
                    conditional = conditional + trial.bit_errors
                if totals.errors >= min_errors and totals.bits >= min_bits:
                    break
            rows.append(
                {
                    **base,
                    "curve": "receiver",
                    **totals.as_dict(),
                    "conditional_bit_errors": conditional.errors,
                    "conditional_bits": conditional.bits,
                    "conditional_ber": conditional.rate,
                }
            )
    return rows


def impairment_sweep(
    kind: str,
    values,
    modulation: Modulation = Modulation.QPSK,
    ebn0_db: float = 20.0,
    channel: ChannelConfig | None = None,
    packets: int = 40,
    payload_bytes: int = 250,
    seed: int = 0,
    **receiver_kwargs,
) -> list[dict]:
    """Sweep one Stage A/B impairment parameter and record the damage.

    ``kind`` is one of ``cfo``, ``timing``, ``sfo``, ``phase_noise``,
    ``iq`` (value = gain imbalance in dB, 2 deg phase kept fixed) or
    ``pa`` (value = input back-off in dB). A zero value is a true bypass, so
    the first point of every sweep is a reference measurement.
    """
    from .sim import simulate

    channel = channel or ChannelConfig(mode=Mode.AWGN)
    snr_db = ebn0_to_snr_db(ebn0_db, modulation, NUM)
    rows: list[dict] = []

    for value in values:
        value = float(value)
        if kind == "cfo":
            impairment = ImpairmentConfig(enable_cfo=bool(value), cfo_hz=value)
        elif kind == "timing":
            impairment = ImpairmentConfig(
                enable_timing=bool(value), timing_offset_samples=value
            )
        elif kind == "sfo":
            impairment = ImpairmentConfig(enable_sfo=bool(value), sfo_ppm=value)
        elif kind == "phase_noise":
            impairment = ImpairmentConfig(
                enable_phase_noise=bool(value), phase_noise_linewidth_hz=value
            )
        elif kind == "iq":
            impairment = ImpairmentConfig(
                enable_iq=bool(value), iq_gain_db=value, iq_phase_deg=2.0
            )
        elif kind == "pa":
            impairment = ImpairmentConfig(enable_pa=True, pa_ibo_db=value)
        else:
            raise ValueError(f"unknown sweep kind {kind!r}")

        config = SimulationConfig(
            numerology=NUM,
            modulation=modulation,
            channel=replace(channel, snr_db=snr_db),
            impairments=impairment,
            payload_bytes=payload_bytes,
            seed=seed,
        )

        totals = BitErrors()
        evm_values: list[float] = []
        nmse_values: list[float] = []
        header_failures = 0
        for s in range(packets):
            trial = simulate(config, seed=s, **receiver_kwargs)
            totals = totals + trial.bit_errors
            header_failures += 0 if trial.header_ok else 1
            if np.isfinite(trial.evm_db):
                evm_values.append(trial.evm_db)
            if np.isfinite(trial.nmse_db):
                nmse_values.append(trial.nmse_db)

        rows.append(
            {
                "kind": kind,
                "value": value,
                "modulation": modulation.label,
                "ebn0_db": float(ebn0_db),
                "snr_db": float(snr_db),
                "header_failures": header_failures,
                "evm_db": float(np.mean(evm_values)) if evm_values else float("nan"),
                "nmse_db": float(np.mean(nmse_values)) if nmse_values else float("nan"),
                "packets_measured": len(evm_values),
                **totals.as_dict(),
            }
        )
    return rows


def impairment_stack(
    modulation: Modulation = Modulation.QPSK,
    ebn0_db=(4.0, 8.0, 12.0, 16.0),
    channel: ChannelConfig | None = None,
    packets: int = 40,
    payload_bytes: int = 250,
    seed: int = 0,
    steps=None,
) -> list[dict]:
    """Stage A impairments added one at a time, then all together (UR-03).

    Each step carries its own receiver options, because the correct receiver is
    part of the experiment: once a sampling-frequency offset is present the
    pilot *slope* must be tracked, and comparing an SFO-enabled run against a
    receiver that cannot track it would measure the receiver's configuration
    rather than the impairment.
    """
    from .sim import simulate

    channel = channel or ChannelConfig(mode=Mode.AWGN)
    if steps is None:
        steps = STAGE_A_STEPS

    rows: list[dict] = []
    for ebn0 in ebn0_db:
        snr_db = ebn0_to_snr_db(float(ebn0), modulation, NUM)
        for step in steps:
            config = SimulationConfig(
                numerology=NUM,
                modulation=modulation,
                channel=replace(channel, snr_db=snr_db),
                impairments=step["impairment"],
                payload_bytes=payload_bytes,
                seed=seed,
            )
            totals = BitErrors()
            for s in range(packets):
                totals = totals + simulate(
                    config, seed=s, **step.get("receiver", {})
                ).bit_errors
            rows.append(
                {
                    "step": step["label"],
                    "modulation": modulation.label,
                    "ebn0_db": float(ebn0),
                    "snr_db": float(snr_db),
                    **totals.as_dict(),
                }
            )
    return rows


STAGE_A_STEPS = [
    {
        "label": "clean",
        "impairment": ImpairmentConfig(),
        "receiver": {},
    },
    {
        "label": "+timing 3.4",
        "impairment": ImpairmentConfig(enable_timing=True, timing_offset_samples=3.4),
        "receiver": {},
    },
    {
        "label": "+CFO 25 kHz",
        "impairment": ImpairmentConfig(
            enable_timing=True, timing_offset_samples=3.4, enable_cfo=True, cfo_hz=25e3
        ),
        "receiver": {},
    },
    {
        "label": "+SFO 50 ppm",
        "impairment": ImpairmentConfig(
            enable_timing=True,
            timing_offset_samples=3.4,
            enable_cfo=True,
            cfo_hz=25e3,
            enable_sfo=True,
            sfo_ppm=50.0,
        ),
        "receiver": {"fit_slope": True},
    },
    {
        "label": "+phase noise 100 Hz",
        "impairment": ImpairmentConfig(
            enable_timing=True,
            timing_offset_samples=3.4,
            enable_cfo=True,
            cfo_hz=25e3,
            enable_sfo=True,
            sfo_ppm=50.0,
            enable_phase_noise=True,
            phase_noise_linewidth_hz=100.0,
        ),
        "receiver": {"fit_slope": True},
    },
]


def sync_accuracy(
    modulation: Modulation = Modulation.QPSK,
    ebn0_db=(0.0, 5.0, 10.0, 15.0),
    packets: int = 200,
    payload_bytes: int = 250,
    seed: int = 0,
    timing_offset: float = 3.4,
    cfo_hz: float = 25_000.0,
) -> list[dict]:
    """Timing and CFO estimation error statistics (ER-06 targets)."""
    from .sim import simulate

    rows: list[dict] = []
    for ebn0 in ebn0_db:
        snr_db = ebn0_to_snr_db(float(ebn0), modulation, NUM)
        config = SimulationConfig(
            numerology=NUM,
            modulation=modulation,
            channel=ChannelConfig(mode=Mode.AWGN, snr_db=snr_db),
            impairments=ImpairmentConfig(
                enable_timing=True,
                timing_offset_samples=timing_offset,
                enable_cfo=True,
                cfo_hz=cfo_hz,
            ),
            payload_bytes=payload_bytes,
            seed=seed,
        )
        timing_errors, cfo_errors = [], []
        detected = 0
        for s in range(packets):
            trial = simulate(config, seed=s)
            if not trial.detected:
                continue
            detected += 1
            timing_errors.append(trial.timing_err_samples)
            cfo_errors.append(trial.cfo_err_hz)

        t = np.asarray(timing_errors, dtype=float)
        c = np.asarray(cfo_errors, dtype=float)
        rms_cfo = float(np.sqrt(np.mean(c**2))) if c.size else float("nan")
        rows.append(
            {
                "modulation": modulation.label,
                "ebn0_db": float(ebn0),
                "snr_db": float(snr_db),
                "packets": packets,
                "detected": detected,
                "exact_timing_fraction": float(np.mean(t == 0.0)) if t.size else 0.0,
                "timing_rms_samples": float(np.sqrt(np.mean(t**2))) if t.size else float("nan"),
                "cfo_rms_hz": rms_cfo,
                "cfo_rms_normalised": rms_cfo / NUM.subcarrier_spacing,
            }
        )
    return rows


def papr_statistics(
    modulation: Modulation = Modulation.QPSK,
    n_symbols: int = 4000,
    seed: int = 0,
    symbols_per_frame: int = 200,
) -> dict:
    """PAPR distribution of the transmitted data symbols (ER-06).

    The SIGNAL field has a 12-bit length, so a single PPDU cannot carry more
    than 4095 bytes; the distribution is therefore estimated from a sequence
    of independent frames and the number of frames is reported with it.
    """
    rng = np.random.default_rng(_seed_sequence(seed, 0x9A9))
    per_symbol = 48 * modulation.bits_per_symbol
    symbols_per_frame = max(1, min(symbols_per_frame, 4000 * 8 // per_symbol))

    collected = []
    remaining = int(n_symbols)
    frames = 0
    while remaining > 0:
        n = min(symbols_per_frame, remaining)
        payload_bytes = n * per_symbol // 8
        bits = rng.integers(0, 2, size=payload_bytes * 8, dtype=np.uint8)
        config = SimulationConfig(
            numerology=NUM,
            modulation=modulation,
            payload_bytes=payload_bytes,
        )
        frame = build_frame(bits, config)
        data = frame.samples[frame.data_offset :]
        values = papr_db(data.reshape(-1, NUM.n_samples_sym), NUM.n_cp)
        collected.append(values[:n])
        frames += 1
        remaining -= n

    values = np.concatenate(collected)
    thresholds = np.arange(4.0, 13.01, 0.25)
    return {
        "modulation": modulation.label,
        "symbols": int(values.size),
        "frames": frames,
        "mean_db": float(np.mean(values)),
        "p99_db": float(np.percentile(values, 99)),
        "p999_db": float(np.percentile(values, 99.9)),
        "thresholds_db": thresholds.tolist(),
        "ccdf": papr_ccdf(values, thresholds).tolist(),
        "values_db": values.tolist(),
    }


def evm_nmse_sweep(
    modulation: Modulation = Modulation.QPSK,
    snr_db=(0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0),
    channel: ChannelConfig | None = None,
    packets: int = 20,
    payload_bytes: int = 250,
    seed: int = 0,
    **receiver_kwargs,
) -> list[dict]:
    """EVM and channel-estimate NMSE vs SNR."""
    from .sim import simulate

    channel = channel or ChannelConfig(mode=Mode.AWGN)
    rows: list[dict] = []
    for snr in snr_db:
        config = SimulationConfig(
            numerology=NUM,
            modulation=modulation,
            channel=replace(channel, snr_db=float(snr)),
            payload_bytes=payload_bytes,
            seed=seed,
        )
        evm_values, nmse_values, nmse_raw_values = [], [], []
        measured = 0
        for s in range(packets):
            trial = simulate(config, seed=s, **receiver_kwargs)
            if np.isfinite(trial.evm_db):
                evm_values.append(trial.evm_db)
                measured += 1
            if np.isfinite(trial.nmse_db):
                nmse_values.append(trial.nmse_db)
                nmse_raw_values.append(trial.nmse_raw_db)
        rows.append(
            {
                "modulation": modulation.label,
                "mode": channel.mode.value,
                "snr_db": float(snr),
                "packets": packets,
                "packets_measured": measured,
                "evm_db": float(np.mean(evm_values)) if evm_values else float("nan"),
                "nmse_db": float(np.mean(nmse_values)) if nmse_values else float("nan"),
                "nmse_raw_db": float(np.mean(nmse_raw_values))
                if nmse_raw_values
                else float("nan"),
            }
        )
    return rows


def trial_capture(
    modulation: Modulation = Modulation.QPSK,
    snr_db: float = 12.0,
    comparison_snr_db: float = 30.0,
    channel: ChannelConfig | None = None,
    cfo_hz: float = 0.0,
    sfo_ppm: float = 0.0,
    payload_bytes: int = 250,
    seed: int = 0,
) -> dict:
    """Capture one packet's constellations, spectra and tracking trace."""
    from .sim import channel_and_impairments, transmit

    channel = channel or ChannelConfig(mode=Mode.AWGN)
    config = SimulationConfig(
        numerology=NUM,
        modulation=modulation,
        channel=replace(channel, snr_db=float(snr_db)),
        impairments=ImpairmentConfig(
            enable_cfo=bool(cfo_hz),
            cfo_hz=float(cfo_hz),
            enable_sfo=bool(sfo_ppm),
            sfo_ppm=float(sfo_ppm),
        ),
        payload_bytes=payload_bytes,
        seed=seed,
    )
    rng = np.random.default_rng(_seed_sequence(seed, 0xC0DE))
    bits = rng.integers(0, 2, size=payload_bytes * 8, dtype=np.uint8)
    frame = build_frame(bits, config)

    rx, true_h = channel_and_impairments(frame, config, rng)
    result = receive(rx, config, reference=frame)
    untracked = receive(rx, config, tracking=False, reference=frame)

    # Instantaneous CPE estimate per symbol taken from the *raw* grids, so the
    # figure can show what the loop had to remove rather than a constant-zero
    # trace (an untracked receiver applies no correction, so its phases are 0).
    h_pilots = result.h_est[PILOT_BINS]
    polarity = pilot_polarity(result.grids.shape[0])
    estimated_cpe_deg = np.array(
        [
            np.rad2deg(
                pilot_phase(
                    grid[PILOT_BINS],
                    h_pilots,
                    reference=float(polarity[i]),
                    fit_slope=False,
                ).intercept
            )
            for i, grid in enumerate(result.grids)
        ]
    )

    clean_config = replace(
        config,
        channel=replace(channel, snr_db=float(comparison_snr_db)),
        impairments=ImpairmentConfig(),
    )
    clean_frame = build_frame(bits, clean_config)
    clean_rng = np.random.default_rng(_seed_sequence(seed, 0xBEEF))
    clean_rx, _ = channel_and_impairments(clean_frame, clean_config, clean_rng)
    clean = receive(clean_rx, clean_config, reference=clean_frame)

    # Loop-gain study: the phase that survives after the correction along the
    # same symbols, for a few first-order gains. ``alpha = 1`` is the default
    # and leaves no lag by construction; smaller gains trade noise for a
    # steady-state lag behind a residual CFO ramp, which is the effect the
    # docstring of ``receive`` claims and this trace makes visible.
    lag: dict[str, list[float]] = {"untracked": estimated_cpe_deg.tolist()}
    for alpha in (1.0, 0.5, 0.25):
        variant = receive(rx, config, tracking_alpha=alpha)
        applied = np.rad2deg(variant.phases)
        lag[f"alpha={alpha:g}"] = (estimated_cpe_deg - applied).tolist()

    spectrum = np.abs(np.fft.fftshift(np.fft.fft(frame.samples, 4096))) ** 2
    spectrum = spectrum / spectrum.max()
    freqs = np.fft.fftshift(np.fft.fftfreq(4096, 1.0 / NUM.fs))

    return {
        "modulation": modulation.label,
        "snr_db": float(snr_db),
        "equalized_impaired": result.equalized.copy(),
        "equalized_untracked": untracked.equalized.copy(),
        "equalized_clean": clean.equalized.copy(),
        "reference_symbols": frame.data_symbols.copy(),
        "phases_deg": np.rad2deg(result.phases),
        "phases_untracked_deg": np.rad2deg(untracked.phases),
        "cpe_estimate_deg": estimated_cpe_deg,
        "cpe_lag_deg": lag,
        "freqs_mhz": freqs / 1e6,
        "psd_db": 10.0 * np.log10(spectrum + 1e-16),
        "evm_db": result.evm_db,
        "evm_clean_db": clean.evm_db,
        "nmse_db": nmse_db(result.h_est, true_h),
        "h_est": result.h_est.copy(),
        "h_true": true_h.copy(),
    }


def spectral_comparison(
    ibo_db=(None, 10.0, 6.0, 3.0, 1.0),
    modulation: Modulation = Modulation.QPSK,
    payload_bytes: int = 1000,
    nperseg: int = 256,
    seed: int = 0,
) -> dict:
    """Welch PSD of the transmitted packet with and without PA compression.

    The first entry (``ibo_db=None``) is the linear reference. Averaging is
    Welch with a Hann window, so the reported floor is a spectral estimate and
    not one periodogram realisation.
    """
    from scipy.signal import welch

    from .impairments import apply_pa

    rng = np.random.default_rng(_seed_sequence(seed, 0x5EC7))
    bits = rng.integers(0, 2, size=payload_bytes * 8, dtype=np.uint8)
    config = SimulationConfig(
        numerology=NUM, modulation=modulation, payload_bytes=payload_bytes
    )
    frame = build_frame(bits, config)

    curves: dict[str, list[float]] = {}
    freqs_mhz = None
    reference_peak = None
    for ibo in ibo_db:
        label = "linear (no PA)" if ibo is None else f"PA, {ibo:.0f} dB IBO"
        x = frame.samples if ibo is None else apply_pa(frame.samples, float(ibo))
        f, psd = welch(
            x, fs=NUM.fs, window="hann", nperseg=nperseg,
            noverlap=nperseg // 2, detrend=False, return_onesided=False,
        )
        order = np.argsort(f)
        f = f[order]
        psd = psd[order]
        if freqs_mhz is None:
            freqs_mhz = f / 1e6
            reference_peak = psd.max()
        # Every curve is referenced to the *linear* peak. Normalising each curve
        # to its own maximum would hide the whole effect being measured: the PA
        # is gain-normalised, so only the shape may change, and a per-curve
        # normalisation would move the in-band plateau of every curve to 0 dB.
        curves[label] = (10.0 * np.log10(psd / reference_peak + 1e-18)).tolist()
    return {
        "modulation": modulation.label,
        "freqs_mhz": freqs_mhz.tolist(),
        "curves": curves,
    }
