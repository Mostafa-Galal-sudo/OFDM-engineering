"""Stage 0 smoke demonstration.

Runs the deterministic core end to end on an ideal channel and writes
artifacts to ``results/``:

    bits -> scramble -> QPSK -> grid -> IFFT -> CP -> (ideal) -> FFT
         -> extract -> demap -> descramble -> BER

This script is a demonstration, not a verification gate. Verification
lives in ``tests/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ofdm.config import Modulation, Numerology  # noqa: E402
from ofdm.link import data_rate_bps  # noqa: E402
from ofdm.mapper import bits_to_symbols, symbols_to_bits  # noqa: E402
from ofdm.ofdm import demodulate, modulate  # noqa: E402
from ofdm.scrambler import descramble, scramble  # noqa: E402
from ofdm.subcarrier import (  # noqa: E402
    N_DATA,
    allocate,
    extract_data,
    pilot_polarity,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"


def papr_db(x: np.ndarray) -> float:
    power = np.abs(x) ** 2
    return float(10.0 * np.log10(np.max(power) / np.mean(power)))


def main() -> int:
    RESULTS.mkdir(exist_ok=True)

    num = Numerology()
    mod = Modulation.QPSK
    payload_bytes = 1000
    seed = 0

    rng = np.random.default_rng(seed)
    n_bits = payload_bytes * 8
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)

    # pad to a whole number of OFDM symbols
    per_symbol = N_DATA * mod.bits_per_symbol
    n_sym = -(-n_bits // per_symbol)  # ceil
    padded = np.zeros(n_sym * per_symbol, dtype=np.uint8)
    padded[:n_bits] = bits

    scrambled = scramble(padded)
    symbols = bits_to_symbols(scrambled, mod).reshape(n_sym, N_DATA)
    pilots = pilot_polarity(n_sym)

    grid = np.stack(
        [allocate(symbols[i], pilots[i] * np.ones(4, dtype=np.complex128))
         for i in range(n_sym)]
    )

    tx = modulate(grid, num).ravel()

    # ideal channel: no impairment, no noise
    rx = tx
    grid_rx = demodulate(rx.reshape(n_sym, num.n_samples_sym), num)

    recovered = symbols_to_bits(extract_data(grid_rx).ravel(), mod)
    bits_out = descramble(recovered)[:n_bits]
    errors = int(np.count_nonzero(bits_out != bits))
    ber = errors / n_bits

    metrics = {
        "numerology": {
            "fs_hz": num.fs,
            "n_fft": num.n_fft,
            "n_cp": num.n_cp,
            "subcarrier_spacing_hz": num.subcarrier_spacing,
            "symbol_duration_s": num.t_sym,
        },
        "modulation": mod.label,
        "payload_bits": int(n_bits),
        "ofdm_symbols": int(n_sym),
        "tx_samples": int(tx.size),
        "payload_data_rate_bps": data_rate_bps(mod, num),
        "ber_ideal_channel": ber,
        "bit_errors": errors,
        "average_power": float(np.mean(np.abs(tx) ** 2)),
        "papr_db": papr_db(tx),
        "papr_max_possible_db": float(10 * np.log10(num.n_fft + num.n_cp)),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    data_rx = extract_data(grid_rx).ravel()
    axes[0].scatter(data_rx.real, data_rx.imag, s=4, alpha=0.35)
    axes[0].set_title("Recovered QPSK constellation (ideal channel)")
    axes[0].set_xlabel("I")
    axes[0].set_ylabel("Q")
    axes[0].grid(alpha=0.3)
    axes[0].set_aspect("equal")

    f, psd = welch(tx, fs=num.fs, nperseg=1024, return_onesided=False)
    order = np.argsort(f)
    axes[1].plot(np.fft.fftshift(f) / 1e6, np.fft.fftshift(psd))
    axes[1].set_title("Transmitted PSD")
    axes[1].set_xlabel("Frequency (MHz)")
    axes[1].set_ylabel("PSD (dB/Hz)")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS / "stage0_demo.png", dpi=140)
    plt.close(fig)

    (RESULTS / "stage0_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    print(f"\nartifacts -> {RESULTS}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
