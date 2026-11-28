"""Numerology, configuration and validation (ER-01, UR-06, UR-08)."""

import pytest

from ofdm.config import (
    ChannelConfig,
    ChannelMode,
    ImpairmentConfig,
    Modulation,
    Numerology,
    SimulationConfig,
)


def test_default_numerology_matches_80211a():
    num = Numerology()
    assert num.fs == 20e6
    assert num.n_fft == 64
    assert num.n_cp == 16
    assert num.subcarrier_spacing == pytest.approx(312.5e3, rel=1e-12)
    assert num.t_u == pytest.approx(3.2e-6, rel=1e-12)
    assert num.t_cp == pytest.approx(0.8e-6, rel=1e-12)
    assert num.t_sym == pytest.approx(4.0e-6, rel=1e-12)
    assert num.n_samples_sym == 80
    assert num.symbol_rate == pytest.approx(250e3, rel=1e-12)
    assert num.cp_overhead == pytest.approx(0.2, rel=1e-12)


@pytest.mark.parametrize("bad_n_fft", [0, -64, 60, 100])
def test_non_power_of_two_fft_is_rejected(bad_n_fft):
    with pytest.raises(ValueError):
        Numerology(n_fft=bad_n_fft)


@pytest.mark.parametrize("bad_n_cp", [0, -1, 64, 100])
def test_invalid_cyclic_prefix_is_rejected(bad_n_cp):
    with pytest.raises(ValueError):
        Numerology(n_cp=bad_n_cp)


def test_non_positive_sample_rate_is_rejected():
    with pytest.raises(ValueError):
        Numerology(fs=0.0)


def test_modulation_metadata():
    assert Modulation.BPSK.bits_per_symbol == 1
    assert Modulation.BPSK.order == 2
    assert Modulation.QPSK.bits_per_symbol == 2
    assert Modulation.QPSK.order == 4
    assert Modulation.QPSK.label == "QPSK"


def test_impairment_stages_are_independent():
    assert not ImpairmentConfig().stage_a_active()
    assert not ImpairmentConfig().stage_b_active()
    assert ImpairmentConfig(enable_cfo=True).stage_a_active()
    assert ImpairmentConfig(enable_pa=True).stage_b_active()
    assert not ImpairmentConfig(enable_pa=True).stage_a_active()


def test_awgn_mode_rejects_doppler():
    with pytest.raises(ValueError):
        ChannelConfig(mode=ChannelMode.AWGN, doppler_hz=12.0)


def test_tap_validation():
    with pytest.raises(ValueError):
        ChannelConfig(
            mode=ChannelMode.MULTIPATH,
            taps=((0.0, 1e-7), (0.0,)),
        )
    with pytest.raises(ValueError):
        ChannelConfig(mode=ChannelMode.MULTIPATH, taps=((), ()))
    with pytest.raises(ValueError):
        ChannelConfig(mode=ChannelMode.MULTIPATH, taps=((-1e-7,), (0.0,)))

    cfg = ChannelConfig(mode=ChannelMode.MULTIPATH, taps=((0.0, 1e-7), (0.0, -3.0)))
    assert cfg.taps is not None
    assert len(cfg.taps[0]) == 2


def test_simulation_config_is_immutable():
    cfg = SimulationConfig()
    with pytest.raises(Exception):
        cfg.seed = 5  # type: ignore[misc]
