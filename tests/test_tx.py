"""Frame assembly (UR-04, ER-02)."""

import numpy as np
import pytest

from ofdm.config import Modulation, Numerology, SimulationConfig
from ofdm.preamble import DATA_OFFSET, decode_signal_bits
from ofdm.tx import bits_per_ofdm_symbol, build_frame, symbols_for_bytes


@pytest.fixture
def cfg():
    return SimulationConfig(payload_bytes=1000, modulation=Modulation.QPSK)


def make_bits(n_bits, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n_bits, dtype=np.uint8)


def test_symbol_count(cfg):
    assert bits_per_ofdm_symbol(Modulation.QPSK) == 96
    assert bits_per_ofdm_symbol(Modulation.BPSK) == 48
    assert symbols_for_bytes(1000, Modulation.QPSK) == 84
    assert symbols_for_bytes(1000, Modulation.BPSK) == 167


def test_frame_length_and_offsets(cfg):
    bits = make_bits(cfg.payload_bytes * 8)
    frame = build_frame(bits, cfg)
    assert frame.n_sym == 84
    assert frame.samples.size == DATA_OFFSET + frame.n_sym * 80
    assert frame.preamble_samples == 320
    assert frame.data_offset == 400


def test_signal_field_is_decodable(cfg):
    frame = build_frame(make_bits(cfg.payload_bytes * 8), cfg)
    decoded = decode_signal_bits(frame.signal_bits)
    assert decoded is not None
    mod, n_bytes = decoded
    assert mod is Modulation.QPSK
    assert n_bytes == 1000


def test_padding_is_appended(cfg):
    bits = make_bits(cfg.payload_bytes * 8)
    frame = build_frame(bits, cfg)
    assert frame.bits.size == frame.n_sym * 96
    assert frame.bits.size >= bits.size
    np.testing.assert_array_equal(frame.bits[: bits.size], bits)
    assert np.all(frame.bits[bits.size :] == 0)


def test_frame_is_deterministic(cfg):
    bits = make_bits(cfg.payload_bytes * 8)
    a = build_frame(bits, cfg)
    b = build_frame(bits, cfg)
    np.testing.assert_array_equal(a.samples, b.samples)


def test_different_payloads_differ(cfg):
    a = build_frame(make_bits(cfg.payload_bytes * 8, seed=1), cfg)
    b = build_frame(make_bits(cfg.payload_bytes * 8, seed=2), cfg)
    assert not np.allclose(a.samples, b.samples)


def test_frame_power_is_approximately_unity(cfg):
    frame = build_frame(make_bits(cfg.payload_bytes * 8), cfg)
    power = np.mean(np.abs(frame.samples) ** 2)
    assert power == pytest.approx(1.0, rel=0.05)


def test_bpsk_frame(cfg):
    bpsk = SimulationConfig(payload_bytes=200, modulation=Modulation.BPSK)
    frame = build_frame(make_bits(200 * 8), bpsk)
    assert decode_signal_bits(frame.signal_bits)[0] is Modulation.BPSK
    assert frame.samples.size == DATA_OFFSET + frame.n_sym * 80
