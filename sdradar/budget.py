"""Link budget: predict each target's SNR on the range-Doppler map from the radar equation.

    received power      P_r = P_t * G^2 * lambda^2 * rcs / ((4 pi)^3 * R^4)
    noise power         N   = k * T0 * F * fs            (thermal noise in the sampled bandwidth)
    SNR per sample      P_r / N
    + pulse compression gain   = samples in the pulse    (matched filter adds them up coherently)
    + Doppler (FFT) gain       = pulses in the CPI       (FFT adds the pulses up coherently)
    - window losses, MTI response

The simulator draws its noise and echoes from the same formulas, so `sdradar budget` can put the
prediction next to what the processing chain actually measures.
"""
from dataclasses import dataclass
import numpy as np

from .processing import WINDOWS, resolve_window

K_B = 1.380649e-23
T0 = 290.0


@dataclass
class Budget:
    name: str
    range: float
    rcs: float
    snr_sample_db: float     # one sample, before any processing
    pc_gain_db: float        # pulse compression (incl. range-window loss)
    doppler_gain_db: float   # Doppler FFT (incl. Doppler-window loss)
    mti_db: float            # MTI filter response at the target's Doppler (0 for 'mean')
    snr_db: float            # on the range-Doppler map, relative to the mean noise level


def window_loss_db(w):
    """SNR lost by weighting: a window lowers sidelobes but no longer adds all samples with equal weight."""
    w = np.asarray(w, float)
    return 10 * np.log10(w.sum() ** 2 / (len(w) * np.sum(w ** 2)))


def mti_response_db(cfg, velocity):
    """Signal gain / noise gain of the MTI canceller for a target at this radial velocity."""
    x = np.pi * (2 * velocity / cfg.lam) * cfg.pri          # pi * f_doppler * PRI
    s = np.sin(x) ** 2
    if cfg.mti == "two_pulse":                              # |1 - z^-1|^2 = 4 sin^2, noise gain 2
        return 10 * np.log10(max(2 * s, 1e-12))
    if cfg.mti == "three_pulse":                            # |1 - z^-1|^4 = 16 sin^4, noise gain 6
        return 10 * np.log10(max(16 * s ** 2 / 6, 1e-12))
    return 0.0                                               # 'mean' removes only exactly 0 m/s; 'none'


def pulses_after_mti(cfg):
    return cfg.n_pulses - {"two_pulse": 1, "three_pulse": 2}.get(cfg.mti, 0)


def link_budget(cfg, tx_power, antenna_gain_dbi, noise_figure_db, targets):
    G = 10 ** (antenna_gain_dbi / 10)
    noise = K_B * T0 * 10 ** (noise_figure_db / 10) * cfg.fs
    n_pc, n_dop = cfg.n_pulse_samples, pulses_after_mti(cfg)
    pc = 10 * np.log10(n_pc) + window_loss_db(WINDOWS[resolve_window(cfg)](n_pc))
    dop = 10 * np.log10(n_dop) + window_loss_db(np.hanning(n_dop))
    rows = []
    for t in targets:
        R, rcs, v = float(t["range"]), float(t["rcs"]), float(t.get("velocity", 0.0))
        pr = tx_power * G ** 2 * cfg.lam ** 2 * rcs / ((4 * np.pi) ** 3 * R ** 4)
        s1 = 10 * np.log10(pr / noise)
        mti = mti_response_db(cfg, v)
        rows.append(Budget(t.get("name", "?"), R, rcs, s1, pc, dop, mti, s1 + pc + dop + mti))
    return rows


def required_snr_db(pfa):
    """Threshold above the mean noise level that pure noise exceeds with probability pfa (known noise level).
    A target needs roughly this much SNR, plus a few dB, to be detected reliably."""
    return 10 * np.log10(-np.log(pfa))
