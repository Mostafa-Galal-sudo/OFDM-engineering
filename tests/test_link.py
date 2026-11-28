"""Link-budget conventions and analytical reference curves (ER-06)."""

import numpy as np
import pytest

from ofdm.config import Modulation, Numerology
from ofdm.link import (
    data_rate_bps,
    ebn0_to_snr_db,
    noise_variance,
    snr_to_ebn0_db,
    theoretical_ber,
    throughput_bps,
)


@pytest.fixture
def num():
    return Numerology()


@pytest.mark.parametrize("mod", [Modulation.BPSK, Modulation.QPSK])
def test_ebn0_snr_round_trip(mod, num):
    for ebn0_db in (-5.0, 0.0, 10.0, 25.0):
        snr_db = ebn0_to_snr_db(ebn0_db, mod, num)
        assert snr_to_ebn0_db(snr_db, mod, num) == pytest.approx(ebn0_db)


def test_ebn0_to_snr_offset_is_derived_correctly(num):
    # Eb/N0 = (N / (N_active * log2 M)) * SNR, N_active = 48 data + 4 pilots.
    # BPSK: N/(52*1) = 1.2308  ->  SNR = Eb/N0 - 0.9025 dB
    assert ebn0_to_snr_db(10.0, Modulation.BPSK, num) == pytest.approx(
        10.0 + 10.0 * np.log10(52 / 64)
    )
    # QPSK: N/(52*2) = 0.6154  ->  SNR = Eb/N0 + 2.1103 dB
    assert ebn0_to_snr_db(10.0, Modulation.QPSK, num) == pytest.approx(
        10.0 + 10.0 * np.log10(104 / 64)
    )


def test_pilot_energy_is_not_counted_as_information_energy(num):
    """The conversion must use N_active, not N_data: the pilots cost 0.35 dB."""
    qpsk = ebn0_to_snr_db(10.0, Modulation.QPSK, num)
    if_it_had_counted_data_only = 10.0 - 10.0 * np.log10(64 / 96)
    assert qpsk - if_it_had_counted_data_only == pytest.approx(
        10.0 * np.log10(104 / 96), abs=1e-9
    )


def test_data_rate(num):
    assert data_rate_bps(Modulation.BPSK, num) == pytest.approx(12e6)
    assert data_rate_bps(Modulation.QPSK, num) == pytest.approx(24e6)


def test_throughput_accounts_for_preamble_overhead(num):
    payload_symbols = 100
    preamble_samples = 400  # STF 160 + LTF 160 + SIGNAL 80
    raw = data_rate_bps(Modulation.QPSK, num)
    eff = throughput_bps(Modulation.QPSK, num, preamble_samples=preamble_samples,
                         payload_symbols=payload_symbols)
    assert eff < raw
    expected = 48 * 2 * 100 * num.fs / (100 * 80 + preamble_samples)
    assert eff == pytest.approx(expected)


def test_noise_variance_matches_snr(num):
    for snr_db in (0.0, 10.0, 20.0):
        assert noise_variance(snr_db) == pytest.approx(10 ** (-snr_db / 10))


def test_theoretical_ber_reference_values():
    assert theoretical_ber(0.0) == pytest.approx(0.0786496, rel=1e-4)
    assert theoretical_ber(10.0) == pytest.approx(3.8721e-6, rel=1e-3)
    assert theoretical_ber(20.0) < 1e-10


def test_theoretical_ber_is_monotone():
    ebn0 = np.arange(-2.0, 21.0, 0.5)
    ber = theoretical_ber(ebn0)
    assert np.all(np.diff(ber) < 0)
