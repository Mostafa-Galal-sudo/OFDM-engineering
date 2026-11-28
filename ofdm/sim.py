"""One-shot simulation: bits -> transmitter -> channel -> receiver -> metrics.

Injection order is fixed by AD-02 and reproduced here exactly as documented in
``docs/ARCHITECTURE.md``::

    tx -> PA -> IQ -> MULTIPATH(+Doppler) -> TIMING -> SFO -> CFO
       -> PHASE NOISE -> AWGN -> rx

Consequences that the order is there to protect:

* PA and IQ distortion must pass through the channel, otherwise the image and
  the spectral regrowth would be removed by the receiver's own equaliser.
* AWGN comes last so that the noise is *not* filtered by the channel model;
  adding noise before the TDL would give a coloured noise floor and a BER curve
  that quietly depends on the power-delay profile.
* Phase noise is added after CFO so that CFO correction cannot undo it.

Record padding: the transmitted frame is zero-extended before the channel so a
positive timing offset moves samples into the tail instead of truncating the
last symbol. A receiver records a window longer than the packet; feeding
exactly the packet length would make "one sample late" look like a lost symbol,
which is a harness artefact rather than a link property.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import ChannelMode, apply_tdl, add_awgn, realize
from .config import Modulation, SimulationConfig
from .impairments import (
    apply_cfo,
    apply_iq_imbalance,
    apply_pa,
    apply_phase_noise,
    apply_sfo,
    apply_timing,
)
from .metrics import BitErrors, count_bit_errors
from .rx import RxResult, receive
from .tx import Frame, build_frame

__all__ = ["Trial", "make_bits", "transmit", "channel_and_impairments", "simulate"]

RECORD_TAIL = 96  # samples captured after the end of the packet


@dataclass(frozen=True)
class Trial:
    """Everything one Monte-Carlo trial produces."""

    bit_errors: BitErrors
    detected: bool
    header_ok: bool
    complete: bool
    evm_db: float
    nmse_db: float
    data_snr_db: float
    cfo_est_hz: float
    cfo_err_hz: float
    timing_err_samples: float
    papr_db: float
    sigma2_est: float
    sigma2_true: float
    n_sym: int
    n_sym_received: int
    nmse_raw_db: float = float("nan")

    @property
    def error_free(self) -> bool:
        return self.bit_errors.errors == 0


def make_bits(config: SimulationConfig, seed: int = 0) -> np.ndarray:
    """Deterministic payload bits for a (config.seed, seed) pair."""
    ss = np.random.SeedSequence([int(config.seed), int(seed)])
    rng = np.random.default_rng(ss)
    return rng.integers(0, 2, size=config.payload_bytes * 8, dtype=np.uint8)


def transmit(config: SimulationConfig, bits: np.ndarray) -> Frame:
    return build_frame(bits, config)


def channel_and_impairments(
    frame: Frame,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply PA, IQ, channel, timing, SFO, CFO, phase noise and AWGN.

    Returns the received record and the true static channel response (used only
    as the NMSE reference).
    """
    num = config.numerology
    imp = config.impairments

    x = np.concatenate(
        [frame.samples, np.zeros(RECORD_TAIL, dtype=np.complex128)]
    )

    # ---- transmitter front end (Stage B) ------------------------------
    if imp.enable_iq:
        x = apply_iq_imbalance(x, imp.iq_gain_db, imp.iq_phase_deg)
    if imp.enable_pa:
        x = apply_pa(x, imp.pa_ibo_db)

    # ---- propagation ---------------------------------------------------
    realization = realize(config.channel, rng)
    true_h = realization.frequency_response(num)
    if config.channel.mode is not ChannelMode.AWGN:
        x = apply_tdl(
            x,
            realization.delays,
            realization.gains,
            num.fs,
            config.channel.doppler_hz,
            rng,
        )

    # ---- receiver impairments (Stage A) -------------------------------
    if imp.enable_timing:
        x = apply_timing(x, imp.timing_offset_samples)
    if imp.enable_sfo:
        x = apply_sfo(x, imp.sfo_ppm, num.fs)
    if imp.enable_cfo:
        x = apply_cfo(x, imp.cfo_hz, num.fs)
    if imp.enable_phase_noise:
        x = apply_phase_noise(x, imp.phase_noise_linewidth_hz, num.fs, rng)

    x = add_awgn(x, config.channel.snr_db, rng)
    return x, true_h


def simulate(
    config: SimulationConfig,
    seed: int = 0,
    equalizer: str = "zf",
    smoothing: int = 0,
    fit_slope: bool = False,
    tracking: bool = True,
    tracking_alpha: float = 1.0,
    slope_alpha: float = 0.25,
) -> Trial:
    """Run one complete link simulation and return every measurable quantity."""
    bits = make_bits(config, seed)
    frame = transmit(config, bits)
    ss = np.random.SeedSequence([int(config.seed), int(seed), 0x5EED])
    rng = np.random.default_rng(ss)

    rx_samples, true_h = channel_and_impairments(frame, config, rng)
    result: RxResult = receive(
        rx_samples,
        config,
        reference=frame,
        equalizer=equalizer,
        smoothing=smoothing,
        fit_slope=fit_slope,
        tracking=tracking,
        tracking_alpha=tracking_alpha,
        slope_alpha=slope_alpha,
    )

    bit_errors = count_bit_errors(bits, result.bits)
    if not result.header_ok:
        bit_errors = BitErrors(
            errors=bits.size,
            bits=bits.size,
            packets=1,
            packets_failed=1,
        )
    elif bit_errors.packets_failed:
        bit_errors = BitErrors(
            errors=bit_errors.errors,
            bits=bit_errors.bits,
            packets=1,
            packets_failed=1,
        )

    from .estimator import nmse_db as _nmse_db
    from .estimator import nmse_raw

    cfo_true = config.impairments.cfo_hz if config.impairments.enable_cfo else 0.0
    timing_true = (
        config.impairments.timing_offset_samples
        if config.impairments.enable_timing
        else 0.0
    )
    cfo_est = result.sync.cfo_hz if result.sync is not None else float("nan")
    ltf_est = result.sync.ltf_start if result.sync is not None else -1
    if result.detected:
        nmse_compensated = _nmse_db(result.h_est, true_h)
        raw = nmse_raw(result.h_est, true_h)
        nmse_uncompensated = 10.0 * np.log10(raw) if raw > 0 else float("-inf")
    else:
        nmse_compensated = float("nan")
        nmse_uncompensated = float("nan")

    return Trial(
        bit_errors=bit_errors,
        detected=result.detected,
        header_ok=result.header_ok,
        complete=result.complete,
        evm_db=result.evm_db,
        nmse_db=_nmse_db(result.h_est, true_h) if result.detected else float("nan"),
        data_snr_db=result.data_snr_db,
        cfo_est_hz=cfo_est,
        cfo_err_hz=cfo_est - cfo_true,
        timing_err_samples=(ltf_est - (frame.ltf_s1_offset + int(round(timing_true))))
        if ltf_est >= 0
        else float("nan"),
        papr_db=float(
            10.0 * np.log10(np.max(np.abs(frame.samples) ** 2))
            - 10.0 * np.log10(np.mean(np.abs(frame.samples) ** 2))
        ),
        sigma2_est=result.sigma2,
        sigma2_true=10.0 ** (-config.channel.snr_db / 10.0) * 52 / 64,
        n_sym=result.n_sym,
        n_sym_received=result.equalized.shape[0],
        nmse_raw_db=nmse_uncompensated,
    )


def run_trials(
    config: SimulationConfig,
    trials: int,
    **kwargs,
) -> list[Trial]:
    """Convenience wrapper: independent trials with seeds 0..trials-1."""
    return [simulate(config, seed=s, **kwargs) for s in range(trials)]
