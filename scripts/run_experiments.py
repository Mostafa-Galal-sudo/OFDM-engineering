"""Run the full experiment program and write every figure, CSV and JSON.

Usage::

    python scripts/run_experiments.py            # report-grade budget
    python scripts/run_experiments.py --quick    # a few minutes, for CI
    python scripts/run_experiments.py --only ber_awgn,sync

Design rules:

* every number in the figures also lands in ``results/data/*.csv`` or
  ``results/data/*.json``, so a figure can be re-drawn without re-simulating;
* every experiment records the budget it was run with, because "BER 1e-5"
  means nothing without the number of bits behind it;
* the run is deterministic: all randomness is seeded from the constants below.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from ofdm import experiments as ex
from ofdm import plots
from ofdm.config import (
    ChannelConfig,
    ChannelMode,
    ImpairmentConfig,
    Modulation,
    Numerology,
    SimulationConfig,
)
from ofdm.link import ebn0_to_snr_db
from ofdm.metrics import BitErrors
from ofdm.sim import simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = RESULTS / "data"
FIGURES = RESULTS / "figures"

NUM = Numerology()
SEED = 0

QUICK = {
    "ebn0_awgn": (0.0, 3.0, 6.0, 9.0),
    "ebn0_multipath": (2.0, 8.0, 14.0, 20.0),
    "max_packets": 80,
    "min_errors": 40,
    "min_bits": 40_000,
    "packets": 8,
    "sync_packets": 60,
    "papr_symbols": 800,
    "stack_packets": 12,
}
FULL = {
    "ebn0_awgn": (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0),
    "ebn0_multipath": (0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0),
    "max_packets": 400,
    "min_errors": 100,
    "min_bits": 200_000,
    "packets": 16,
    "sync_packets": 200,
    "papr_symbols": 4000,
    "stack_packets": 40,
}


# ------------------------------------------------------------------ helpers
def write_csv(path: Path, rows: list[dict]) -> Path:
    """Union-of-keys CSV; list values are JSON-encoded into the cell."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value)
                    if isinstance(value, (list, tuple, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )
    return path


def write_json(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (complex, np.complexfloating)):
        # stored as a pair of reals: JSON has no complex type and a reader
        # should not have to guess what a string "1+2j" means
        return {"re": float(np.real(value)), "im": float(np.imag(value))}
    raise TypeError(f"not serialisable: {type(value)!r}")


def _ber_at_rate(rows, modulation, mode, curve, target=1e-3):
    """First Eb/N0 at which a curve reaches ``target`` BER (linear interp in log)."""
    selected = sorted(
        [
            r
            for r in rows
            if r["curve"] == curve
            and r["modulation"] == modulation
            and r["mode"] == mode
            and r["ber"] > 0
        ],
        key=lambda r: r["ebn0_db"],
    )
    for previous, current in zip(selected, selected[1:]):
        if previous["ber"] >= target >= current["ber"]:
            x0, x1 = previous["ebn0_db"], current["ebn0_db"]
            y0, y1 = np.log10(previous["ber"]), np.log10(current["ber"])
            fraction = (np.log10(target) - y0) / (y1 - y0)
            return round(float(x0 + fraction * (x1 - x0)), 2)
    return None


# -------------------------------------------------------------- experiments
def run_ber(budget) -> dict:
    awgn_rows: list[dict] = []
    for modulation in (Modulation.BPSK, Modulation.QPSK):
        awgn_rows += ex.ber_sweep(
            modulation,
            ebn0_db=budget["ebn0_awgn"],
            channel=ChannelConfig(mode=ChannelMode.AWGN),
            max_packets=budget["max_packets"],
            min_errors=budget["min_errors"],
            min_bits=budget["min_bits"],
            seed=SEED,
        )

    multipath_rows: list[dict] = []
    for preset in ("epa", "eva"):
        multipath_rows += ex.ber_sweep(
            Modulation.QPSK,
            ebn0_db=budget["ebn0_multipath"],
            channel=ChannelConfig(mode=ChannelMode.MULTIPATH, preset=preset)
            if preset == "epa"
            else ChannelConfig(mode=ChannelMode.STRESS, preset="eva"),
            max_packets=budget["max_packets"],
            min_errors=budget["min_errors"],
            min_bits=budget["min_bits"],
            seed=SEED,
        )

    write_csv(DATA / "ber_awgn.csv", awgn_rows)
    write_csv(DATA / "ber_multipath.csv", multipath_rows)
    plots.plot_ber(awgn_rows, FIGURES / "fig_ber_awgn.png", "BER, AWGN channel")
    plots.plot_ber(
        multipath_rows, FIGURES / "fig_ber_multipath.png", "BER, multipath channels"
    )

    penalties = {}
    for label, rows, mode in (
        ("awgn_bpsk", awgn_rows, "awgn"),
        ("awgn_qpsk", awgn_rows, "awgn"),
        ("epa_qpsk", multipath_rows, "multipath"),
        ("eva_qpsk", multipath_rows, "stress"),
    ):
        modulation = "BPSK" if label.endswith("bpsk") else "QPSK"
        receiver = _ber_at_rate(rows, modulation, mode, "receiver")
        ideal = _ber_at_rate(rows, modulation, mode, "ideal")
        penalties[label] = {
            "ebn0_at_ber_1e-3_receiver": receiver,
            "ebn0_at_ber_1e-3_ideal": ideal,
            "penalty_db": None
            if receiver is None or ideal is None
            else round(receiver - ideal, 2),
        }
    return {"rows": len(awgn_rows) + len(multipath_rows), "penalties": penalties}


def run_evm_nmse(budget) -> dict:
    rows: list[dict] = []
    snr_db = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
    for channel in (
        ChannelConfig(mode=ChannelMode.AWGN),
        ChannelConfig(mode=ChannelMode.MULTIPATH, preset="epa"),
        ChannelConfig(mode=ChannelMode.STRESS, preset="eva"),
    ):
        rows += ex.evm_nmse_sweep(
            snr_db=snr_db, channel=channel, packets=budget["packets"], seed=SEED
        )
    write_csv(DATA / "evm_nmse.csv", rows)
    plots.plot_evm_nmse(rows, FIGURES / "fig_evm_nmse.png")

    # The LS estimate is unbiased but noisy; a 3-bin smoothed estimate trades a
    # little bias for a lot of variance. The trade-off flips sign between the
    # EPA and the stress profile, so both are measured and reported.
    smoothing_rows: list[dict] = []
    for preset, mode in (("epa", ChannelMode.MULTIPATH), ("eva", ChannelMode.STRESS)):
        channel = ChannelConfig(mode=mode, preset=preset)
        for smoothing in (0, 3, 5):
            point = ex.evm_nmse_sweep(
                snr_db=(20.0,),
                channel=channel,
                packets=budget["packets"],
                seed=SEED,
                smoothing=smoothing,
            )[0]
            smoothing_rows.append({**point, "preset": preset, "smoothing": smoothing})
    write_csv(DATA / "nmse_smoothing.csv", smoothing_rows)

    headline = {}
    for row in rows:
        if abs(row["snr_db"] - 30.0) < 1e-9:
            headline[f"evm_db_at_30db_{row['mode']}"] = round(row["evm_db"], 2)
        if abs(row["snr_db"] - 20.0) < 1e-9:
            headline[f"nmse_db_at_20db_{row['mode']}"] = round(row["nmse_db"], 2)
            headline[f"nmse_raw_db_at_20db_{row['mode']}"] = round(row["nmse_raw_db"], 2)
    for row in smoothing_rows:
        headline[f"nmse_db_at_20db_{row['preset']}_smoothing{row['smoothing']}"] = round(
            row["nmse_db"], 2
        )
    return {"rows": len(rows) + len(smoothing_rows), "headline": headline}


def run_sync(budget) -> dict:
    rows = ex.sync_accuracy(packets=budget["sync_packets"], seed=SEED)
    write_csv(DATA / "sync_accuracy.csv", rows)
    plots.plot_sync(rows, FIGURES / "fig_sync_accuracy.png")
    headline = {
        "exact_timing_at_10db": next(
            (r["exact_timing_fraction"] for r in rows if r["ebn0_db"] == 10.0), None
        ),
        "cfo_rms_normalised_at_10db": next(
            (r["cfo_rms_normalised"] for r in rows if r["ebn0_db"] == 10.0), None
        ),
    }
    return {"rows": len(rows), "headline": headline}


def run_stage_a(budget) -> dict:
    rows = ex.impairment_stack(
        ebn0_db=(0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0),
        packets=budget["stack_packets"],
        seed=SEED,
    )
    write_csv(DATA / "stage_a_stack.csv", rows)
    plots.plot_impairment_stack(
        rows,
        FIGURES / "fig_stage_a_stack.png",
        "BER with Stage A impairments added one at a time",
    )
    return {"rows": len(rows)}


def run_impairments(budget) -> dict:
    ebn0 = 16.0
    packets = max(10, budget["packets"])
    sweeps = {
        "cfo": (0.0, 1e3, 5e3, 10e3, 25e3, 50e3, 100e3, 200e3),
        "timing": (0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0),
        "sfo": (0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 500.0),
        "phase_noise": (0.0, 10.0, 50.0, 100.0, 500.0, 1e3, 5e3),
        "iq": (0.0, 0.25, 0.5, 1.0, 2.0, 4.0),
        "pa": (20.0, 15.0, 10.0, 6.0, 3.0, 1.0, 0.0),
    }
    rows: list[dict] = []
    by_kind: dict[str, list[dict]] = {}
    for kind, values in sweeps.items():
        receiver = {"fit_slope": True} if kind == "sfo" else {}
        kind_rows = ex.impairment_sweep(
            kind,
            values,
            ebn0_db=ebn0,
            packets=packets,
            seed=SEED,
            **receiver,
        )
        rows += kind_rows
        by_kind[kind] = kind_rows

    # The same SFO sweep without slope tracking, to isolate what ER-05 buys.
    sfo_untracked = ex.impairment_sweep(
        "sfo", sweeps["sfo"], ebn0_db=ebn0, packets=packets, seed=SEED, fit_slope=False
    )
    for row in sfo_untracked:
        row["kind"] = "sfo_untracked"
    rows += sfo_untracked
    by_kind["sfo (no slope tracking)"] = sfo_untracked

    write_csv(DATA / "impairment_sweeps.csv", rows)
    plots.plot_impairments(
        by_kind, FIGURES / "fig_impairments.png", f"Impairment sensitivity at {ebn0:.0f} dB Eb/N0"
    )
    return {"rows": len(rows)}


def run_papr(budget) -> dict:
    stats = ex.papr_statistics(n_symbols=budget["papr_symbols"], seed=SEED)
    write_json(DATA / "papr.json", stats)
    write_csv(
        DATA / "papr_ccdf.csv",
        [
            {"threshold_db": t, "ccdf": c}
            for t, c in zip(stats["thresholds_db"], stats["ccdf"])
        ],
    )
    plots.plot_papr(stats, FIGURES / "fig_papr_ccdf.png")
    return {
        "symbols": stats["symbols"],
        "frames": stats["frames"],
        "mean_db": round(stats["mean_db"], 2),
        "p99_db": round(stats["p99_db"], 2),
        "p99_9_db": round(stats["p999_db"], 2),
    }


def run_smoothing(budget) -> dict:
    """Documented bias/variance trade-off: LS vs 3-bin smoothing."""
    rows: list[dict] = []
    ebn0_points = (6.0, 10.0, 14.0, 20.0)
    for mode, preset in (
        (ChannelMode.AWGN, "flat"),
        (ChannelMode.MULTIPATH, "epa"),
        (ChannelMode.STRESS, "eva"),
    ):
        for smoothing in (0, 3):
            channel = ChannelConfig(mode=mode, preset=preset)
            for point in ex.ber_sweep(
                Modulation.QPSK,
                ebn0_db=ebn0_points,
                channel=channel,
                curves=("receiver",),
                max_packets=budget["max_packets"],
                min_errors=budget["min_errors"],
                min_bits=budget["min_bits"] // 2,
                seed=SEED,
                smoothing=smoothing,
            ):
                rows.append({**point, "smoothing": smoothing})
    write_csv(DATA / "smoothing_comparison.csv", rows)
    return {"rows": len(rows)}


def run_slope_cost(budget) -> dict:
    """Cost of enabling the pilot-slope loop in a channel with no SFO."""
    rows: list[dict] = []
    packets = max(20, budget["stack_packets"])
    for ebn0 in (6.0, 8.0, 10.0):
        snr = ebn0_to_snr_db(ebn0, Modulation.QPSK, NUM)
        config = SimulationConfig(
            numerology=NUM,
            modulation=Modulation.QPSK,
            channel=ChannelConfig(mode=ChannelMode.AWGN, snr_db=snr),
            payload_bytes=250,
            seed=SEED,
        )
        for fit_slope, alpha in ((False, 0.25), (True, 1.0), (True, 0.5), (True, 0.25), (True, 0.1)):
            totals = BitErrors()
            for s in range(packets):
                totals = totals + simulate(
                    config, seed=s, fit_slope=fit_slope, slope_alpha=alpha
                ).bit_errors
            rows.append(
                {
                    "ebn0_db": ebn0,
                    "fit_slope": fit_slope,
                    "slope_alpha": alpha,
                    **totals.as_dict(),
                }
            )
    write_csv(DATA / "slope_tracking_cost.csv", rows)
    return {"rows": len(rows)}


def run_capture(budget) -> dict:
    capture = ex.trial_capture(
        Modulation.QPSK, snr_db=12.0, cfo_hz=25e3, payload_bytes=250, seed=SEED
    )
    plots.plot_capture(capture, FIGURES / "fig_capture.png")
    plots.plot_constellation(capture, FIGURES / "fig_constellation.png")
    write_json(
        DATA / "capture.json",
        {key: value for key, value in capture.items()},
    )
    return {
        "evm_db": round(capture["evm_db"], 2),
        "evm_clean_db": round(capture["evm_clean_db"], 2),
        "nmse_db": round(capture["nmse_db"], 2),
    }


def run_spectra(budget) -> dict:
    data = ex.spectral_comparison(seed=SEED)
    plots.plot_spectra(data, FIGURES / "fig_spectra_pa.png")
    write_json(DATA / "spectra_pa.json", data)
    return {"curves": len(data["curves"])}


EXPERIMENTS = {
    "ber": run_ber,
    "evm_nmse": run_evm_nmse,
    "sync": run_sync,
    "stage_a": run_stage_a,
    "impairments": run_impairments,
    "papr": run_papr,
    "smoothing": run_smoothing,
    "slope_cost": run_slope_cost,
    "capture": run_capture,
    "spectra": run_spectra,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small budget, for CI")
    parser.add_argument(
        "--only",
        default="",
        help=f"comma-separated subset of {', '.join(EXPERIMENTS)}",
    )
    parser.add_argument(
        "--full-only",
        action="store_true",
        help="skip the experiments that are too slow for a quick run",
    )
    args = parser.parse_args(argv)

    budget = QUICK if args.quick else FULL
    selected = [name.strip() for name in args.only.split(",") if name.strip()]
    if not selected:
        selected = list(EXPERIMENTS)
    if args.quick and args.full_only:
        selected = [name for name in selected if name not in ("smoothing", "slope_cost")]

    DATA.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "quick" if args.quick else "full",
        "budget": {k: v for k, v in budget.items()},
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "experiments": {},
    }

    for name in selected:
        if name not in EXPERIMENTS:
            print(f"unknown experiment {name!r}", file=sys.stderr)
            return 2
        started = time.perf_counter()
        print(f"[{name}] running...", flush=True)
        result = EXPERIMENTS[name](budget)
        elapsed = time.perf_counter() - started
        result["seconds"] = round(elapsed, 1)
        summary["experiments"][name] = result
        print(f"[{name}] done in {elapsed:.1f} s", flush=True)

    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(RESULTS / "summary.json", summary)
    print(f"\nsummary written to {RESULTS / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
