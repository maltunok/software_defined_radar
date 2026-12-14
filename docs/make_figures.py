"""Draw the figures of docs/RADAR_BASICS.md with the sdradar code itself.  Run:  python docs/make_figures.py"""
import dataclasses
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sdradar import RadarConfig, make_pulse, Processor                    # noqa: E402
from sdradar.config import C                                              # noqa: E402
from sdradar.frontends import SimulatorFrontend                           # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "img")
BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2,
                     "legend.frameon": False})
CFG = RadarConfig()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=110)
    plt.close(fig)
    print("wrote", name)


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def fig_pulses():
    """Transmit a short pulse, then listen. The echo's delay is the range."""
    fs, pri, tp = 25e6, 8e-6, 1e-6                  # shortened PRI so three pulses fit the drawing
    t = np.arange(int(3 * pri * fs)) / fs
    tx = ((t % pri) < tp).astype(float)
    delay = 2 * 600 / C                             # target at 600 m -> 4 us round trip
    rx = 0.3 * (((t - delay) % pri) < tp) * (t >= delay)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(t * 1e6, tx, color=BLUE, label="transmitted pulse (loud, short)")
    ax.plot(t * 1e6, rx, color=ORANGE, label="echo from a target at 600 m (weak, late)")
    ax.annotate("", xy=(delay * 1e6, 0.45), xytext=(0, 0.45), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(delay * 1e6 + 0.3, 0.42, "round trip 4 µs  →  R = c·t/2 = 600 m", ha="left", color=INK)
    ax.annotate("", xy=(pri * 1e6, 1.12), xytext=(0, 1.12), arrowprops=dict(arrowstyle="<->", color=INK2))
    ax.text(pri * 1e6 / 2, 1.17, "PRI (pulse repetition interval)", ha="center", color=INK2)
    ax.set(xlabel="time (µs)", yticks=[], ylim=(-0.05, 1.3))
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
    save(fig, "1_pulses.png")


def fig_compression():
    """LFM pulse: frequency sweeps across the pulse. Matched filter squeezes it into a narrow peak."""
    p = make_pulse(CFG)
    n = len(p)
    t = np.arange(n) / CFG.fs * 1e6
    finst = np.diff(np.unwrap(np.angle(p))) * CFG.fs / (2 * np.pi) / 1e6
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    axs[0].plot(t, p.real, color=BLUE)
    axs[0].set(title="LFM ('chirp') pulse, real part", xlabel="time in pulse (µs)", yticks=[])
    axs[1].plot(t[1:], finst, color=BLUE)
    axs[1].set(title="its frequency sweeps 20 MHz", xlabel="time in pulse (µs)", ylabel="frequency (MHz)")
    up = 16
    pad = np.concatenate([np.zeros(n), p, np.zeros(n)])
    for w, col, lab in [(np.ones(n), ORANGE, "no window"), (np.hamming(n), BLUE, "Hamming window (used)")]:
        ac = np.abs(np.correlate(pad, p * w, "valid"))
        from scipy.signal import resample
        ac = np.abs(resample(ac, up * len(ac)))
        lag = (np.arange(len(ac)) / up - n) * CFG.range_bin
        axs[2].plot(lag, 20 * np.log10(ac / ac.max() + 1e-9), color=col, label=lab, lw=1.5)
    axs[2].set(title="after the matched filter", xlabel="range offset (m)", ylabel="dB", ylim=(-60, 3),
               xlim=(-330, 330))
    axs[2].legend(loc="upper center", fontsize=8, bbox_to_anchor=(0.5, -0.2), ncol=2)
    axs[2].annotate("pulse is 300 m long,\npeak is ~10 m wide", (0, 0), xytext=(60, -12), fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="->", color=INK2))
    save(fig, "2_pulse_compression.png")


def fig_doppler():
    """A moving target's echo phase turns a little from pulse to pulse; an FFT turns that into velocity."""
    cfg = dataclasses.replace(CFG, n_pulses=64)
    v, R = 20.0, 300.0
    m = np.arange(cfg.n_pulses)
    ph = -4 * np.pi * (R - v * m * cfg.pri) / cfg.lam
    rng = np.random.default_rng(1)
    z = np.exp(1j * ph) + 0.15 * (rng.normal(size=len(m)) + 1j * rng.normal(size=len(m)))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    axs[0].plot(m, z.real, "o-", color=BLUE, ms=4, lw=1, label="real (I)")
    axs[0].plot(m, z.imag, "o-", color=ORANGE, ms=4, lw=1, label="imaginary (Q)")
    axs[0].set(title="echo at 300 m, one sample per pulse (car, +20 m/s)", xlabel="pulse number")
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    spec = np.fft.fftshift(np.abs(np.fft.fft(z * np.hanning(len(z)))) ** 2)
    vel = np.fft.fftshift(np.fft.fftfreq(len(z), cfg.pri)) * cfg.lam / 2
    axs[1].plot(vel, db(spec / spec.max()), color=BLUE)
    axs[1].axvline(v, color=INK2, ls="--", lw=1)
    axs[1].text(v + 3, -5, "true speed 20 m/s", color=INK2, fontsize=8)
    axs[1].plot([], [], " ", label=" ")      # keeps both panels the same height (left one has a legend)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    axs[1].set(title="FFT over the pulses = velocity spectrum", xlabel="radial velocity (m/s, + approaching)",
               ylabel="dB", ylim=(-50, 3))
    save(fig, "3_doppler.png")


def fig_range_doppler_mti():
    pulse = make_pulse(CFG)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, mti in zip(axs, ["none", "mean"]):
        cfg = dataclasses.replace(CFG, mti=mti)
        fe = SimulatorFrontend(seed=0)
        fe.configure(cfg, pulse)
        proc = Processor(cfg, pulse)
        power, dets = proc.process(fe.capture())
        d = db(power) - np.median(db(power))
        im = ax.imshow(d, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=45,
                       extent=[proc.ranges[0], proc.ranges[-1], proc.velocities[0], proc.velocities[-1]])
        ax.plot([x.range for x in dets], [x.velocity for x in dets], "o", mfc="none", mec=ORANGE, ms=13, mew=2)
        for name, r, v in fe.truth(0.0):
            ax.annotate(name, (r, v), xytext=(10, -14), textcoords="offset points", fontsize=8, color=INK)
        ax.set(ylim=(-40, 40), xlabel="range (m)",
               title="without MTI: ground clutter at 0 m/s" if mti == "none" else "with MTI ('mean'): clutter removed")
    axs[0].set_ylabel("velocity (m/s)")
    fig.colorbar(im, ax=axs, label="dB above median", shrink=0.9)
    fig.savefig(os.path.join(OUT, "4_range_doppler_mti.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote 4_range_doppler_mti.png")


def fig_cfar():
    """One Doppler row through a very strong target: power, CFAR threshold, the sidelobe ghost."""
    pulse = make_pulse(CFG)
    fe = SimulatorFrontend(targets=[{"name": "big", "range": 400, "velocity": 10, "rcs": 500},
                                    ], clutter=[])
    fe.configure(CFG, pulse)
    proc = Processor(CFG, pulse)
    power = np.abs(proc.range_doppler(fe.capture())) ** 2
    med = np.median(power)
    i = int(np.argmax(power.max(axis=1)))
    thr = proc.threshold(power)
    blanked = proc.detect(power)
    raw = dataclasses.replace(CFG, sidelobe_blanking=False)
    raw_dets = Processor(raw, pulse).detect(power)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(proc.ranges, db(power[i] / med), color=BLUE, lw=1.3, label="power in the target's Doppler row")
    ax.plot(proc.ranges, db(thr[i] / med), color=ORANGE, lw=1.5, label="CFAR threshold")
    for d in raw_dets:
        kept = any(abs(d.range - k.range) < 1 for k in blanked)
        ax.plot(d.range, d.snr_db, "o" if kept else "X", ms=10, mfc="none" if kept else ORANGE,
                mec=INK if kept else ORANGE, mew=2)
        ax.annotate("target" if kept else "ghost = range sidelobe\n(removed by sidelobe blanking)",
                    (d.range, d.snr_db), xytext=(10, 6), textcoords="offset points", fontsize=8, color=INK)
    ax.set(xlabel="range (m)", ylabel="dB above median noise", ylim=(-10, 50))
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "5_cfar_sidelobes.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_pulses()
    fig_compression()
    fig_doppler()
    fig_range_doppler_mti()
    fig_cfar()
