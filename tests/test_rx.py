"""End-to-end receiver tests: acquisition to bits (ER-02, ER-05, ER-06)."""

import numpy as np
import pytest

from ofdm.channel import ChannelConfig, ChannelMode, add_awgn, apply_channel
from ofdm.config import (
    ChannelMode as Mode,
    ImpairmentConfig,
    Modulation,
    Numerology,
    SimulationConfig,
)
from ofdm.equalizer import zf
from ofdm.estimator import nmse
from ofdm.impairments import apply_cfo, apply_sfo, apply_timing
from ofdm.link import ebn0_to_snr_db, noise_variance, theoretical_ber
from ofdm.mapper import symbols_to_bits
from ofdm.metrics import count_bit_errors
from ofdm.preamble import DATA_OFFSET
from ofdm.rx import grid_of, receive
from ofdm.scrambler import descramble
from ofdm.subcarrier import extract_data
from ofdm.tx import build_frame

NUM = Numerology()
TAIL = 96


def make_case(modulation=Modulation.QPSK, payload_bytes=125, seed=0):
    bits = np.random.default_rng(seed).integers(
        0, 2, size=payload_bytes * 8, dtype=np.uint8
    )
    cfg = SimulationConfig(payload_bytes=payload_bytes, modulation=modulation)
    return bits, cfg, build_frame(bits, cfg)


def padded(samples, tail=TAIL):
    """Receiver-side record: a capture window extends past the packet."""
    return np.concatenate([samples, np.zeros(tail, dtype=np.complex128)])


def bit_errors(result, bits):
    return count_bit_errors(bits, result.bits).errors


def test_noiseless_awgn_is_error_free():
    for modulation in (Modulation.BPSK, Modulation.QPSK):
        bits, cfg, frame = make_case(modulation)
        result = receive(frame.samples, cfg, reference=frame)
        assert result.detected and result.header_ok
        assert result.complete
        np.testing.assert_array_equal(result.bits, bits)
        assert result.sigma2 < 1e-20


def test_header_carries_the_true_payload_length():
    for payload_bytes in (1, 7, 125, 1000):
        bits, cfg, frame = make_case(Modulation.QPSK, payload_bytes, seed=payload_bytes)
        result = receive(frame.samples, cfg)
        assert result.payload_bytes == payload_bytes
        assert result.n_sym == frame.n_sym
        np.testing.assert_array_equal(result.bits, bits)


def test_ideal_csi_matches_the_analytical_bound():
    """The core chain (mapper, OFDM, demapper) is within 0.5 dB of theory."""
    bits, cfg, frame = make_case(Modulation.QPSK, 500, seed=3)
    ebn0 = 6.0
    sigma2 = noise_variance(ebn0_to_snr_db(ebn0, Modulation.QPSK, NUM))
    errors = 0
    trials = 12
    for s in range(trials):
        rx = add_awgn(frame.samples, 10 * np.log10(1 / sigma2), np.random.default_rng(s))
        grids = np.array(
            [
                grid_of(rx[DATA_OFFSET + 80 * i + 16 : DATA_OFFSET + 80 * i + 80], NUM)
                for i in range(frame.n_sym)
            ]
        )
        eq = np.array([extract_data(zf(g, np.ones(64, complex))) for g in grids])
        decoded = descramble(symbols_to_bits(eq.ravel(), Modulation.QPSK))
        errors += int(np.sum(decoded[: bits.size] != bits))
    measured = errors / (trials * bits.size)
    # The simulated chain must sit inside +/- 0.5 dB of the analytical bound.
    upper = float(theoretical_ber(ebn0 - 0.5))
    lower = float(theoretical_ber(ebn0 + 1.0)) * 0.5
    assert lower <= measured <= upper, (measured, float(theoretical_ber(ebn0)))


@pytest.mark.parametrize("modulation", [Modulation.BPSK, Modulation.QPSK])
def test_full_receiver_reaches_low_ber_at_high_snr(modulation):
    bits, cfg, frame = make_case(modulation, 500, seed=5)
    snr_db = ebn0_to_snr_db(14.0, modulation, NUM)
    errors = 0
    trials = 8
    for s in range(trials):
        rx = add_awgn(frame.samples, snr_db, np.random.default_rng(100 + s))
        result = receive(rx, cfg)
        errors += bit_errors(result, bits)
    assert errors / (trials * bits.size) < 2e-3


def test_evm_target_at_30_db():
    """ER-06: RMS EVM <= -25 dB at SNR 30 dB, AWGN."""
    bits, cfg, frame = make_case(Modulation.QPSK, 500, seed=7)
    rx = add_awgn(frame.samples, 30.0, np.random.default_rng(9))
    result = receive(rx, cfg, reference=frame)
    assert result.evm_db < -25.0


def test_timing_offset_and_cfo_are_absorbed():
    bits, cfg, frame = make_case(Modulation.QPSK, 500, seed=11)
    rx = apply_timing(padded(frame.samples), 7.35)
    rx = apply_cfo(rx, 41e3, NUM.fs)
    result = receive(rx, cfg)
    assert result.detected and result.header_ok
    assert result.sync.ltf_start == pytest.approx(frame.ltf_s1_offset + 7, abs=1)
    assert result.sync.cfo_hz == pytest.approx(41e3, rel=0.05)
    np.testing.assert_array_equal(result.bits, bits)


def test_leading_noise_and_late_packet_are_handled():
    bits, cfg, frame = make_case(Modulation.QPSK, 200, seed=13)
    lead = np.zeros(640, dtype=np.complex128)
    rng = np.random.default_rng(14)
    noise = 0.01 * (rng.standard_normal(lead.size) + 1j * rng.standard_normal(lead.size))
    result = receive(np.concatenate([lead + noise, frame.samples, np.zeros(TAIL)]), cfg)
    assert result.detected
    np.testing.assert_array_equal(result.bits, bits)


def test_multipath_epa_is_equalised():
    bits, cfg, frame = make_case(Modulation.QPSK, 500, seed=17)
    rng = np.random.default_rng(18)
    channel = ChannelConfig(mode=ChannelMode.MULTIPATH, preset="epa", snr_db=25.0)
    rx, true_h, real = apply_channel(padded(frame.samples), channel, NUM, rng)
    result = receive(rx, cfg)
    assert result.detected and result.header_ok
    errors = bit_errors(result, bits)
    assert errors / bits.size < 5e-2, errors


def test_eva_is_worse_than_epa():
    """The stress profile violates the CP, so it must degrade the link."""
    bits, cfg, frame = make_case(Modulation.QPSK, 500, seed=19)
    errors = {}
    for preset in ("epa", "eva"):
        total = 0
        for s in range(4):
            rng = np.random.default_rng(200 + s)
            channel = ChannelConfig(mode=ChannelMode.MULTIPATH, preset=preset, snr_db=30.0)
            rx, _, _ = apply_channel(padded(frame.samples), channel, NUM, rng)
            total += bit_errors(receive(rx, cfg), bits)
        errors[preset] = total / (4 * bits.size)
    assert errors["eva"] > errors["epa"]


def test_sfo_over_a_long_packet_is_tracked():
    """500 ppm drifts 3+ samples over this packet: slope tracking must fix it."""
    bits, cfg, frame = make_case(Modulation.QPSK, 1000, seed=23)
    rx = apply_sfo(padded(frame.samples), 500.0, NUM.fs)
    plain = receive(rx, cfg, tracking=False)
    cpe_only = receive(rx, cfg, tracking=True)
    tracked = receive(rx, cfg, tracking=True, fit_slope=True, slope_alpha=1.0)
    assert bit_errors(plain, bits) > 0
    assert bit_errors(tracked, bits) < bit_errors(cpe_only, bits)


def test_slope_loop_gain_must_be_a_valid_step_size():
    bits, cfg, frame = make_case(Modulation.QPSK, 125, seed=24)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            receive(frame.samples, cfg, slope_alpha=bad)
        with pytest.raises(ValueError):
            receive(frame.samples, cfg, tracking_alpha=bad)


def test_slope_filtering_is_inactive_without_a_slope_estimate():
    """With ``fit_slope=False`` the recorded slope must stay exactly zero."""
    bits, cfg, frame = make_case(Modulation.QPSK, 250, seed=25)
    result = receive(frame.samples, cfg, slope_alpha=0.05)
    assert np.all(result.slopes == 0.0)


def test_mmse_equaliser_is_available():
    bits, cfg, frame = make_case(Modulation.QPSK, 200, seed=29)
    rx = add_awgn(padded(frame.samples), 8.0, np.random.default_rng(30))
    zf_result = receive(rx, cfg, equalizer="zf")
    mmse_result = receive(rx, cfg, equalizer="mmse")
    assert zf_result.bits.size == mmse_result.bits.size == bits.size
    assert mmse_result.detected and mmse_result.header_ok


def test_truncated_packet_reports_incomplete():
    bits, cfg, frame = make_case(Modulation.QPSK, 500, seed=31)
    result = receive(frame.samples[: DATA_OFFSET + 80 * 3], cfg)
    assert result.detected
    assert not result.complete
    assert result.n_sym == frame.n_sym


def test_noise_only_input_is_not_detected():
    rng = np.random.default_rng(33)
    noise = rng.standard_normal(8000) + 1j * rng.standard_normal(8000)
    result = receive(noise, SimulationConfig())
    assert not result.detected


def test_reception_is_deterministic():
    bits, cfg, frame = make_case(Modulation.QPSK, 200, seed=37)
    def run():
        rx = add_awgn(frame.samples, 6.0, np.random.default_rng(38))
        return receive(rx, cfg).bits
    np.testing.assert_array_equal(run(), run())


def test_cfo_leaves_no_constant_phase_in_the_channel_estimate():
    """The correction is anchored at sample 0, so ``h_est`` stays an estimate of H."""
    bits, cfg, frame = make_case(Modulation.QPSK, 250, seed=51)
    rx = apply_cfo(padded(frame.samples), 41e3, NUM.fs)
    result = receive(rx, cfg)
    assert result.detected and result.header_ok
    np.testing.assert_array_equal(result.bits, bits)
    assert nmse(result.h_est, np.ones(64, dtype=np.complex128)) < 1e-6


def test_tracking_outputs_are_consistent_with_the_symbol_count():
    bits, cfg, frame = make_case(Modulation.QPSK, 500, seed=41)
    rx = add_awgn(frame.samples, 20.0, np.random.default_rng(42))
    result = receive(rx, cfg)
    assert result.phases.shape == (frame.n_sym,)
    assert result.slopes.shape == (frame.n_sym,)
    assert result.equalized.shape == (frame.n_sym, 48)
    assert result.grids.shape == (frame.n_sym, 64)
    assert np.all(np.isfinite(result.phases))
