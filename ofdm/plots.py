"""Figure generation for the OFDM link simulator.

The plotting layer is deliberately dumb: every function takes the row
dictionaries produced by :mod:`ofdm.experiments` (or a capture dict) and an
output path, and knows nothing about the physics. That keeps the numbers in
the CSV files authoritative and the figures a view of them.

Matplotlib runs on the ``Agg`` backend so the figures can be produced on a
headless machine and written straight to PNG.

Honesty rule for BER figures: a point with zero observed errors is *not* a
measured BER. Those points are dropped from the line rather than plotted at an
invented floor value, and ``_plot_ber_panel`` returns the number of dropped
points so the runner can record it in the JSON metadata.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "plot_ber",
    "plot_evm_nmse",
    "plot_sync",
    "plot_impairments",
    "plot_impairment_stack",
    "plot_papr",
    "plot_capture",
    "plot_spectra",
    "plot_constellation",
]

DPI = 300
FIGSIZE = (7.2, 4.8)

_CURVE_STYLE = {
    "theory": dict(color="black", linestyle="--", marker="", label="theory (uncoded)"),
    "ideal": dict(color="0.45", linestyle="-.", marker="s", ms=3.5, label="ideal sync + CSI"),
    "receiver": dict(color="#1f5fbf", linestyle="-", marker="o", ms=4, label="full receiver"),
}
_MODE_STYLE = {
    "awgn": dict(color="#1f5fbf", linestyle="-", marker="o", ms=4, label="AWGN"),
    "multipath": dict(color="#b8560f", linestyle="-", marker="s", ms=4, label="multipath (EPA)"),
    "stress": dict(color="#7a1f9c", linestyle="-", marker="^", ms=4, label="stress (EVA)"),
}


def _save(fig, path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return str(path)


def _log_floor(rows) -> float:
    values = [r["ber"] for r in rows if r.get("ber", 0.0) > 0.0]
    return max(min(values + [1e-6]) / 5.0, 1e-7)


# --------------------------------------------------------------------- BER
def _plot_ber_panel(ax, rows, modulation: str, mode: str) -> int:
    dropped = 0
    plotted: list[np.ndarray] = []
    for curve, style in _CURVE_STYLE.items():
        selected = [
            r
            for r in rows
            if r["curve"] == curve and r["modulation"] == modulation and r["mode"] == mode
        ]
        selected.sort(key=lambda r: r["ebn0_db"])
        if not selected:
            continue
        x = np.array([r["ebn0_db"] for r in selected], dtype=float)
        y = np.array([r["ber"] for r in selected], dtype=float)
        zero = y <= 0.0
        dropped += int(zero.sum())
        y = np.where(zero, np.nan, y)
        kwargs = dict(style)
        kwargs.setdefault("label", curve)
        ax.plot(x, y, **kwargs)
        plotted.append(y[np.isfinite(y) & (y > 0)])
    finite = np.concatenate(plotted) if plotted else np.ones(1)
    ax.set_yscale("log")
    # Explicit limits: left to autoscaling, a theoretical point at 1e-40 would
    # stretch the axis by 40 decades and flatten every simulated curve.
    ax.set_ylim(_log_floor(rows), float(np.clip(finite.max() * 1.8, 1e-4, 1.0)))
    ax.set_xlabel("$E_b/N_0$ [dB]")
    ax.set_ylabel("BER")
    ax.set_title(f"{modulation} / {mode}")
    ax.grid(True, which="both", alpha=0.3)
    return dropped


def plot_ber(rows, path, title: str = "Bit error rate") -> str:
    """One panel per (modulation, channel mode), theory/ideal/receiver overlaid."""
    keys = sorted({(r["modulation"], r["mode"]) for r in rows})
    n = len(keys)
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 4.2), squeeze=False)
    dropped = 0
    for ax, (modulation, mode) in zip(axes[0], keys):
        dropped += _plot_ber_panel(ax, rows, modulation, mode)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(
        f"{title}"
        + (
            f"  ({dropped} zero-error point{'s' if dropped != 1 else ''} omitted)"
            if dropped
            else ""
        ),
        fontsize=10,
    )
    return _save(fig, path)


def plot_constellation(capture, path) -> str:
    """Quick scatter of ``equalized`` symbols from a capture dict."""
    eq = np.asarray(capture["equalized_impaired"]).ravel()
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot(eq.real, eq.imag, ".", ms=1.6, alpha=0.5, color="#1f5fbf")
    ax.set_xlabel("I")
    ax.set_ylabel("Q")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        f"{capture.get('modulation', '')} SNR {capture.get('snr_db', 0.0):.1f} dB, "
        f"EVM {capture.get('evm_db', float('nan')):.1f} dB"
    )
    return _save(fig, path)


# --------------------------------------------------------------- EVM / NMSE
def plot_evm_nmse(rows, path, title: str = "EVM and channel-estimate NMSE") -> str:
    keys = sorted({(r["modulation"], r["mode"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    color_cycle = ["#1f5fbf", "#b8560f", "#7a1f9c", "#0f7a5f"]
    for index, key in enumerate(keys):
        modulation, mode = key
        selected = [r for r in rows if (r["modulation"], r["mode"]) == key]
        selected.sort(key=lambda r: r["snr_db"])
        snr = np.array([r["snr_db"] for r in selected])
        evm = np.array([r["evm_db"] for r in selected])
        nmse = np.array([r["nmse_db"] for r in selected])
        raw = np.array([r["nmse_raw_db"] for r in selected])
        label = f"{modulation} / {mode}"
        color = color_cycle[index % len(color_cycle)]
        axes[0].plot(snr, evm, "-o", ms=4, color=color, label=label)
        axes[1].plot(snr, nmse, "-o", ms=4, color=color, label=f"{label} (delay-comp.)")
        axes[1].plot(snr, raw, "--", lw=1.0, color=color, alpha=0.7, label=f"{label} (raw)")
    axes[0].axhline(-25.0, color="black", ls=":", lw=1.2)
    axes[0].text(
        0.02, 0.06, "ER-06 target -25 dB", transform=axes[0].transAxes, fontsize=7
    )
    axes[0].set_xlabel("SNR [dB]")
    axes[0].set_ylabel("EVM [dB]")
    axes[0].set_title("Error vector magnitude")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False)

    axes[1].axhline(-20.0, color="black", ls=":", lw=1.2)
    axes[1].text(
        0.02, 0.06, "ER-06 target -20 dB", transform=axes[1].transAxes, fontsize=7
    )
    axes[1].set_xlabel("SNR [dB]")
    axes[1].set_ylabel("NMSE [dB]")
    axes[1].set_title("Channel-estimate NMSE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle(title, fontsize=10)
    return _save(fig, path)


# -------------------------------------------------------------------- sync
def plot_sync(rows, path, title: str = "Acquisition accuracy") -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for index, modulation in enumerate(sorted({r["modulation"] for r in rows})):
        selected = [r for r in rows if r["modulation"] == modulation]
        selected.sort(key=lambda r: r["ebn0_db"])
        ebn0 = np.array([r["ebn0_db"] for r in selected])
        exact = np.array([r["exact_timing_fraction"] for r in selected])
        cfo = np.array([r["cfo_rms_normalised"] for r in selected])
        color = ["#1f5fbf", "#b8560f"][index % 2]
        axes[0].plot(ebn0, exact, "-o", ms=4, color=color, label=modulation)
        axes[1].semilogy(ebn0, cfo, "-o", ms=4, color=color, label=modulation)
    axes[0].axhline(0.99, color="black", ls=":", lw=1.2)
    axes[0].text(0.02, 0.03, "ER-06 target 0.99", transform=axes[0].transAxes, fontsize=7)
    axes[0].set_ylim(0.5, 1.02)
    axes[0].set_xlabel("$E_b/N_0$ [dB]")
    axes[0].set_ylabel("fraction with exact timing")
    axes[0].set_title("Timing estimation")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)

    axes[1].axhline(0.01, color="black", ls=":", lw=1.2)
    axes[1].text(0.02, 0.03, "ER-06 target 0.01", transform=axes[1].transAxes, fontsize=7)
    axes[1].set_xlabel("$E_b/N_0$ [dB]")
    axes[1].set_ylabel("normalised CFO RMS ($\\sigma_f/\\Delta f$)")
    axes[1].set_title("Carrier-offset estimation")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    return _save(fig, path)


# ------------------------------------------------------------- impairments
def plot_impairments(rows_by_kind, path, title: str = "Impairment sensitivity") -> str:
    """rows_by_kind: ``{kind: [rows]}``; one panel per impairment.

    Two quantities share a panel on purpose: BER/PER are the link-level
    verdict, while EVM keeps working in the regime where every packet still
    decodes (which is most of the Stage A sweeps at a working SNR). A BER
    curve that is simply error-free would say nothing about how much margin
    is left; the EVM curve on the secondary axis does.
    """
    kinds = list(rows_by_kind)
    n = len(kinds)
    cols = 3
    rows_n = max(1, -(-n // cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.5 * rows_n), squeeze=False)
    axes_flat = [ax for row in axes for ax in row]
    floor = 1e-6
    for ax, kind in zip(axes_flat, kinds):
        selected = sorted(rows_by_kind[kind], key=lambda r: r["value"])
        x = np.array([r["value"] for r in selected], dtype=float)
        ber = np.array([r["ber"] for r in selected], dtype=float)
        per = np.array([r["per"] for r in selected], dtype=float)
        evm = np.array([r["evm_db"] for r in selected], dtype=float)

        ax.semilogy(x, np.maximum(ber, floor), "-o", ms=4, color="#1f5fbf",
                    label="BER (hollow = 0 errors)")
        ax.semilogy(x, np.maximum(per, floor), "--s", ms=3.5, color="#b8560f",
                    label="PER (hollow = 0 failures)")
        zero_ber = ber <= 0.0
        zero_per = per <= 0.0
        if zero_ber.any():
            ax.semilogy(x[zero_ber], np.full(int(zero_ber.sum()), floor), "o", ms=4,
                        mfc="none", color="#1f5fbf")
        if zero_per.any():
            ax.semilogy(x[zero_per], np.full(int(zero_per.sum()), floor), "s", ms=3.5,
                        mfc="none", color="#b8560f")
        ax.axhline(floor, color="0.8", lw=0.8, zorder=0)
        ax.set_ylim(floor / 3.0, 1.0)

        if np.isfinite(evm).any():
            twin = ax.twinx()
            twin.plot(x, evm, ":", lw=1.3, marker="^", ms=3.2, color="0.35",
                      label="EVM [dB] (right)")
            twin.set_ylabel("EVM [dB]", fontsize=8, color="0.35")
            twin.tick_params(axis="y", labelsize=7, colors="0.35")
            # A flat EVM curve autoscaled to its own noise looks like a dramatic
            # dependence on the impairment. Keep a floor of 8 dB on the window.
            lo, hi = float(np.nanmin(evm)), float(np.nanmax(evm))
            mid, span = 0.5 * (lo + hi), max(8.0, 1.4 * (hi - lo))
            twin.set_ylim(mid - span / 2.0, mid + span / 2.0)
            handles, labels = ax.get_legend_handles_labels()
            handles2, labels2 = twin.get_legend_handles_labels()
            # A transparent frame here puts the text straight on top of the
            # zero-BER floor lines, which reads as a doubled legend. Keep a
            # near-opaque frame and let matplotlib pick the emptiest corner.
            ax.legend(handles + handles2, labels + labels2, fontsize=6,
                      loc="best", frameon=True, framealpha=0.88,
                      facecolor="white", edgecolor="0.8")

        ax.set_xlabel(_IMPAIRMENT_AXIS.get(kind.split(" ")[0], "value"))
        ax.set_ylabel("rate")
        ax.set_title(kind.replace("_", " "), fontsize=9)
        ax.grid(True, which="both", alpha=0.25)
        if kind.startswith("pa"):
            # a lower back-off is the harsher setting; keep "harder" on the left
            ax.invert_xaxis()
    for ax in axes_flat[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    return _save(fig, path)


_IMPAIRMENT_AXIS = {
    "cfo": "CFO [Hz]",
    "timing": "timing offset [samples]",
    "sfo": "SFO [ppm]",
    "phase_noise": "phase-noise linewidth [Hz]",
    "iq": "IQ gain imbalance [dB] (2$^\\circ$)",
    "pa": "PA input back-off [dB]",
}


# -------------------------------------------------------------------- PAPR
def plot_papr(stats, path, title: str = "PAPR CCDF") -> str:
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    thresholds = np.asarray(stats["thresholds_db"], dtype=float)
    ccdf = np.asarray(stats["ccdf"], dtype=float)
    ax.semilogy(thresholds, np.maximum(ccdf, 1e-5), "-o", ms=3, color="#1f5fbf")
    ax.axvline(stats["p99_db"], color="#b8560f", ls="--", lw=1.2, label="99 %")
    ax.axvline(stats["p999_db"], color="#7a1f9c", ls=":", lw=1.2, label="99.9 %")
    ax.set_xlabel("PAPR [dB]")
    ax.set_ylabel("P(PAPR > x)")
    ax.set_title(
        f"{stats['modulation']} PAPR, {stats['symbols']} symbols "
        f"({stats['frames']} frames), mean {stats['mean_db']:.2f} dB"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    return _save(fig, path)


# ---------------------------------------------------------- capture figures
def plot_capture(capture, path, title: str = "Packet capture") -> str:
    """Constellations (clean/untracked/tracked), spectrum, phase trace."""
    fig = plt.figure(figsize=(11.2, 7.0))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.85])
    panels = [
        ("equalized_clean", "clean (reference)", "#0f7a5f", "evm_clean_db"),
        ("equalized_untracked", "no pilot tracking", "#b8560f", None),
        ("equalized_impaired", "with tracking", "#1f5fbf", "evm_db"),
    ]
    limit = 0.0
    for key, _, _, _ in panels:
        eq = np.asarray(capture[key]).ravel()
        if eq.size:
            limit = max(limit, 1.15 * float(np.max(np.abs(eq.real))), 1.15 * float(np.max(np.abs(eq.imag))))
    limit = max(limit, 1.0)
    for index, (key, label, color, evm_key) in enumerate(panels):
        ax = fig.add_subplot(grid[0, index])
        eq = np.asarray(capture[key]).ravel()
        ax.plot(eq.real, eq.imag, ".", ms=1.6, alpha=0.55, color=color)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        caption = label
        if evm_key is not None:
            caption += f"\nEVM {capture.get(evm_key, float('nan')):.1f} dB"
        ax.set_title(caption, fontsize=8)
        ax.set_xlabel("I")
        ax.set_ylabel("Q")

    ax_psd = fig.add_subplot(grid[1, :2])
    ax_psd.plot(capture["freqs_mhz"], capture["psd_db"], lw=0.8, color="#1f5fbf")
    ax_psd.set_xlabel("frequency [MHz]")
    ax_psd.set_ylabel("normalised PSD [dB]")
    ax_psd.set_title("Transmitted spectrum", fontsize=9)
    ax_psd.set_ylim(-80.0, 3.0)
    ax_psd.grid(True, alpha=0.3)

    ax_ph = fig.add_subplot(grid[1, 2])
    colors_loop = {"untracked": "#b8560f", "alpha=1": "#1f5fbf",
                   "alpha=0.5": "#7a1f9c", "alpha=0.25": "#0f7a5f"}
    for label, values in capture["cpe_lag_deg"].items():
        name = "no tracking" if label == "untracked" else f"$\\alpha$ = {label.split('=')[1]}"
        ax_ph.plot(values, "-o", ms=2.5, lw=0.9,
                   color=colors_loop.get(label, "0.4"), label=name)
    ax_ph.set_xlabel("data symbol")
    ax_ph.set_ylabel("phase left after correction [deg]")
    ax_ph.set_title("Residual CPE vs loop gain", fontsize=9)
    ax_ph.grid(True, alpha=0.3)
    ax_ph.legend(fontsize=7, frameon=False)
    fig.suptitle(f"{title}  ({capture.get('modulation', '')}, SNR {capture.get('snr_db', 0):.1f} dB)",
                 fontsize=10)
    return _save(fig, path)


def plot_impairment_stack(rows, path, title: str = "Stage A impairment stack") -> str:
    """BER vs Eb/N0 with impairments enabled cumulatively (one line per step)."""
    steps: list[str] = []
    for row in rows:
        if row["step"] not in steps:
            steps.append(row["step"])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    colors = ["#1f5fbf", "#0f7a5f", "#b8560f", "#7a1f9c", "#8c1d1d", "#555555"]
    for index, step in enumerate(steps):
        selected = sorted([r for r in rows if r["step"] == step], key=lambda r: r["ebn0_db"])
        x = np.array([r["ebn0_db"] for r in selected], dtype=float)
        y = np.array([r["ber"] for r in selected], dtype=float)
        y = np.where(y > 0.0, y, np.nan)
        ax.semilogy(
            x, y, "-o", ms=4, color=colors[index % len(colors)], label=step
        )
    values = [r["ber"] for r in rows if r["ber"] > 0]
    if values:
        ax.set_ylim(max(min(values) / 5.0, 1e-7), float(np.clip(max(values) * 1.8, 1e-4, 1.0)))
    ax.set_xlabel("$E_b/N_0$ [dB]")
    ax.set_ylabel("BER")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    return _save(fig, path)


def plot_spectra(data, path, title: str = "Spectral regrowth from PA nonlinearity") -> str:
    """data: ``{freqs_mhz, curves: {label: psd_db}}`` (first curve = linear reference)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    colors = ["#1f5fbf", "#0f7a5f", "#b8560f", "#7a1f9c", "#8c1d1d"]
    freqs = np.asarray(data["freqs_mhz"], dtype=float)
    labels = list(data["curves"])
    for index, label in enumerate(labels):
        psd = np.asarray(data["curves"][label], dtype=float)
        axes[0].plot(freqs, psd, lw=0.9, color=colors[index % len(colors)], label=label)
        if index:
            reference = np.asarray(data["curves"][labels[0]], dtype=float)
            axes[1].plot(freqs, psd - reference, lw=1.0,
                         color=colors[index % len(colors)], label=label)

    axes[0].set_xlabel("frequency [MHz]")
    axes[0].set_ylabel("PSD [dB], all curves on the linear peak")
    axes[0].set_ylim(-45.0, 3.0)
    axes[0].set_title("Absolute spectrum")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False)

    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xlabel("frequency [MHz]")
    axes[1].set_ylabel("PSD - linear [dB]")
    axes[1].set_title("Regrowth relative to the linear reference")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    return _save(fig, path)
