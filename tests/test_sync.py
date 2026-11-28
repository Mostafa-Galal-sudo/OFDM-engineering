"""Packet detection and synchronisation (UR-04, ER-05)."""

import numpy as np
import pytest

from ofdm.config import ChannelConfig, ChannelMode, Modulation, Numerology, SimulationConfig
from ofdm.impairments import apply_cfo, apply_timing
from ofdm.preamble import DATA_OFFSET, LTF_S1_OFFSET
from ofdm.sync import (
    coarse_cfo,
    detect_packet,
    fine_cfo,
    find_ltf,
    schmidl_cox_metric,
    synchronize,
)
from ofdm.tx import build_frame

NUM = Numerology()


def make_frame(n_bytes=200, seed=0, noise_snr=None):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n_bytes * 8, dtype=np.uint8)
    cfg = SimulationConfig(payload_bytes=n_bytes, modulation=Modulation.QPSK)
    return build_frame(bits, cfg)


def test_metric_peaks_on_the_stf():
    frame = make_frame()
    metric, _ = schmidl_cox_metric(frame.samples)
    assert metric.max() <= 1.0 + 1e-9
    assert metric[0] > 0.9
    assert np.argmax(metric) < 160


def test_detect_packet_finds_the_start():
    frame = make_frame()
    start, peak, _ = detect_packet(frame.samples)
    assert start == 0
    assert peak > 0.9


def test_detection_fails_on_noise():
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(4000) + 1j * rng.standard_normal(4000)
    start, peak, _ = detect_packet(noise)
    assert start == -1
    assert peak == 0.0


def test_ltf_search_returns_the_expected_offset():
    frame = make_frame()
    index = find_ltf(
        frame.samples, NUM, search_start=96, search_end=224
    )
    assert index == LTF_S1_OFFSET


@pytest.mark.parametrize("cfo", [-600e3, -300e3, -50e3, 0.0, 50e3, 300e3, 600e3])
def test_cfo_estimation_accuracy(cfo):
    frame = make_frame()
    rx = apply_cfo(frame.samples, cfo, NUM.fs)
    result = synchronize(rx, NUM)
    assert result.detected
    tolerance = max(2000.0, abs(cfo) * 0.01)
    assert result.cfo_hz == pytest.approx(cfo, abs=tolerance)


def test_timing_and_cfo_together():
    frame = make_frame()
    rx = apply_timing(frame.samples, 5.0)
    rx = apply_cfo(rx, 137e3, NUM.fs)
    result = synchronize(rx, NUM)
    assert result.detected
    assert result.ltf_start == pytest.approx(LTF_S1_OFFSET + 5, abs=2)
    assert result.cfo_hz == pytest.approx(137e3, abs=2000)


def test_sync_survives_awgn():
    frame = make_frame()
    rng = np.random.default_rng(3)
    sigma2 = 10 ** (-10 / 10)
    noise = np.sqrt(sigma2 / 2) * (
        rng.standard_normal(frame.samples.size) + 1j * rng.standard_normal(frame.samples.size)
    )
    result = synchronize(frame.samples + noise, NUM)
    assert result.detected
    assert result.ltf_start == pytest.approx(LTF_S1_OFFSET, abs=1)
    assert result.cfo_hz == pytest.approx(0.0, abs=3000)


def test_sync_result_payload_start():
    frame = make_frame()
    result = synchronize(frame.samples, NUM)
    assert result.payload_start == DATA_OFFSET - 80


def test_coarse_cfo_range_and_sign():
    frame = make_frame()
    for cfo in (-400e3, 400e3):
        rx = apply_cfo(frame.samples, cfo, NUM.fs)
        metric, corr = schmidl_cox_metric(rx)
        start = int(np.argmax(metric > 0.5))
        estimate = coarse_cfo(corr, start, NUM)
        assert estimate == pytest.approx(cfo, abs=20e3)


def test_fine_cfo_is_zero_without_offset():
    frame = make_frame()
    assert fine_cfo(frame.samples, LTF_S1_OFFSET, NUM) == pytest.approx(0.0, abs=100)
