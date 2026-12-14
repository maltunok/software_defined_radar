"""Signal processing chain: pulse compression -> MTI -> Doppler FFT -> CFAR -> detections."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import ndimage, optimize, special, stats
from .config import C

WINDOWS = {"none": np.ones, "hamming": np.hamming, "hann": np.hanning, "blackman": np.blackman}


def resolve_window(cfg):
    """'auto': taper only LFM. A taper on a phase code is a mismatch that raises its sidelobes."""
    if cfg.window != "auto":
        return cfg.window
    return "hamming" if cfg.waveform in ("lfm", "p4") else "none"


@dataclass
class Detection:
    range: float      # m
    velocity: float   # m/s, positive = approaching
    snr_db: float     # peak above median of the map


class Processor:
    def __init__(self, cfg, pulse):
        self.cfg = cfg
        n = 1 << int(np.ceil(np.log2(cfg.n_window + len(pulse))))
        self.nfft = n
        self.window = resolve_window(cfg)
        self.ref = np.conj(np.fft.fft(pulse * WINDOWS[self.window](len(pulse)), n))
        self.sidelobes = sidelobe_envelope(pulse, WINDOWS[self.window](len(pulse)))
        self.ranges = np.arange(cfg.n_range_gates) * cfg.range_bin - cfg.range_offset
        self.velocities = np.fft.fftshift(np.fft.fftfreq(cfg.n_pulses, cfg.pri)) * cfg.lam / 2

    def compress(self, cube):
        return np.fft.ifft(np.fft.fft(cube, self.nfft, axis=1) * self.ref, axis=1)[:, : self.cfg.n_range_gates]

    def mti(self, y):
        kind = self.cfg.mti
        if kind == "none": return y
        if kind == "mean": return y - y.mean(axis=0)
        if kind == "two_pulse": return y[1:] - y[:-1]
        if kind == "three_pulse": return y[2:] - 2 * y[1:-1] + y[:-2]
        raise ValueError(f"Unknown MTI '{kind}'")

    def doppler(self, y):
        w = np.hanning(len(y))[:, None]
        return np.fft.fftshift(np.fft.fft(y * w, self.cfg.n_pulses, axis=0), axes=0)

    def range_doppler(self, cube):
        """Complex range-Doppler map, shape (n_pulses, n_range_gates)."""
        return self.doppler(self.mti(self.compress(cube)))

    # ---- CFAR: Constant False Alarm Rate detector ----
    # Around each cell under test (CUT) sits a box of training cells with a hole of guard cells in the middle:
    #
    #        T T T T T T T          T: training cells -> estimate the local noise level
    #        T T G G G T T          G: guard cells    -> skipped, the target's own energy spills into them
    #        T T G X G T T          X: cell under test
    #        T T G G G T T
    #        T T T T T T T          (rows: Doppler, columns: range; real sizes come from cfg.guard/cfg.train)

    def _pad(self, power, hd, hr):
        """Doppler axis is circular (wrap); range axis is not (mirror at the ends)."""
        return np.pad(np.pad(power, ((hd, hd), (0, 0)), "wrap"), ((0, 0), (hr, hr)), "symmetric")

    def threshold(self, power):
        """Detection threshold for every cell: scale factor x noise estimate from its training cells.
        The scale factor is chosen so that pure noise crosses the threshold with probability cfg.pfa."""
        cfg = self.cfg
        (gd, gr), (td, tr) = cfg.guard, cfg.train
        hd, hr = gd + td, gr + tr
        x = self._pad(power, hd, hr)
        D, R = power.shape
        S = np.zeros((x.shape[0] + 1, x.shape[1] + 1))
        S[1:, 1:] = x.cumsum(0).cumsum(1)           # integral image: any rectangle sum in 4 lookups

        def rect(r0, r1, c0, c1):
            """Sum over Doppler offsets r0..r1 and range offsets c0..c1 around every CUT."""
            a0, a1, b0, b1 = hd + r0, hd + r1 + 1, hr + c0, hr + c1 + 1
            return (S[a1:a1 + D, b1:b1 + R] - S[a0:a0 + D, b1:b1 + R]
                    - S[a1:a1 + D, b0:b0 + R] + S[a0:a0 + D, b0:b0 + R])

        n_ring = (2 * hd + 1) * (2 * hr + 1) - (2 * gd + 1) * (2 * gr + 1)
        if cfg.cfar == "ca":
            ring = rect(-hd, hd, -hr, hr) - rect(-gd, gd, -gr, gr)
            return ca_factor(n_ring, cfg.pfa) * ring / n_ring
        if cfg.cfar == "go":                         # nearer half and farther half (in range), take the larger
            lead = rect(-hd, hd, -hr, -1) - rect(-gd, gd, -gr, -1)
            lag = rect(-hd, hd, 1, hr) - rect(-gd, gd, 1, gr)
            n = (2 * hd + 1) * hr - (2 * gd + 1) * gr
            return go_factor(n, cfg.pfa) * np.maximum(lead, lag) / n
        if cfg.cfar == "os":                         # sort the training cells, take the k-th smallest
            ring = np.ones((2 * hd + 1, 2 * hr + 1), bool)
            ring[td: td + 2 * gd + 1, tr: tr + 2 * gr + 1] = False
            k = os_k(n_ring, cfg.os_rank)
            est = ndimage.rank_filter(x, k - 1, footprint=ring, mode="constant")[hd: hd + D, hr: hr + R]
            return os_factor(n_ring, k, cfg.pfa) * est
        raise ValueError(f"Unknown CFAR '{cfg.cfar}'")

    def cfar(self, power):
        return power > self.threshold(power)

    def detect(self, power):
        thr = self.threshold(power)
        mask = power > thr
        mask[:, self.ranges < self.cfg.min_range] = False
        # The Doppler axis is circular: +v_max and -v_max are neighbours. Roll an empty Doppler row to the
        # edge so that no cluster of detections is cut in two by the array boundary.
        empty = np.flatnonzero(~mask.any(axis=1))
        shift = -int(empty[0]) if empty.size else 0
        m, pw = np.roll(mask, shift, axis=0), np.roll(power, shift, axis=0)
        labels, count = ndimage.label(m, structure=np.ones((3, 3)))
        med = np.median(power)
        nd = len(power)
        dv = self.velocities[1] - self.velocities[0]
        vmax = self.cfg.max_velocity
        peaks = []
        for i_r, j in ndimage.maximum_position(pw, labels, range(1, count + 1)):
            peaks.append(((i_r - shift) % nd, j))       # row in the original map
        if self.cfg.sidelobe_blanking:
            peaks = self._blank_sidelobes(power, thr, peaks)
        dets = []
        for i, j in peaks:
            di = _parabolic(power[[(i - 1) % nd, i, (i + 1) % nd], j])
            dj = _parabolic(power[i, j - 1: j + 2]) if 0 < j < power.shape[1] - 1 else 0.0
            v = (self.velocities[i] + di * dv + vmax) % (2 * vmax) - vmax
            dets.append(Detection(self.ranges[j] + dj * self.cfg.range_bin, v,
                                  10 * np.log10(power[i, j] / med)))
        return sorted(dets, key=lambda d: d.range)

    def _blank_sidelobes(self, power, thr, peaks, margin_db=6.0, doppler_bins=2):
        """Pulse compression leaves sidelobes along range, in the target's own Doppler row. We know their
        level (self.sidelobes). Remove the sidelobe power (with a safety margin) that each stronger peak
        nearby in Doppler puts on this cell; if what is left no longer crosses the CFAR threshold, the
        peak was sidelobe (+ noise), not a target. Strongest first, so a blanked peak never blanks another."""
        nd, env = len(power), self.sidelobes
        margin = 10 ** (margin_db / 10)
        kept = []
        for i, j in sorted(peaks, key=lambda p: -power[p]):
            spill = sum(env[abs(j - jk)] * power[ik, jk] for ik, jk in kept
                        if abs(j - jk) < len(env) and min((i - ik) % nd, (ik - i) % nd) <= doppler_bins)
            if power[i, j] - margin * spill > thr[i, j]:
                kept.append((i, j))
        return kept

    def process(self, cube):
        rd = self.range_doppler(cube)
        power = np.abs(rd) ** 2
        return power, self.detect(power)


def sidelobe_envelope(pulse, window, up=16):
    """Worst-case matched-filter output (power, peak = 1) at each whole range-bin offset from a target.
    Taken over all sub-bin target positions, because real targets do not sit on bin centres."""
    from scipy.signal import resample
    n = len(pulse)
    ac = np.correlate(np.concatenate([np.zeros(n), pulse, np.zeros(n)]), pulse * window, "valid")
    ac = np.abs(resample(ac, up * len(ac))) ** 2
    ac /= ac.max()
    pk = int(np.argmax(ac))
    m = min(len(ac) - pk, pk + 1)
    one_side = np.maximum(ac[pk: pk + m], ac[pk::-1][:m])          # worse of the two sides
    env = ndimage.maximum_filter1d(one_side, up + 1)               # +-half a bin around each offset
    return env[::up][: n + 1]


def _parabolic(three):
    a, b, c = 10 * np.log10(np.maximum(three, 1e-300))
    den = a - 2 * b + c
    return 0.0 if den == 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


# ---- CFAR scale factors -------------------------------------------------------------------------------
# After square-law detection, noise power in each cell is exponentially distributed. For each CFAR type
# the false-alarm probability is a known function of the scale factor T; we solve Pfa(T) = pfa for T.

@lru_cache(maxsize=None)
def ca_factor(n, pfa):
    """Cell-averaging: Pfa = (1 + T/n)^-n."""
    return n * (pfa ** (-1 / n) - 1)


@lru_cache(maxsize=None)
def go_factor(n, pfa):
    """Greatest-of two halves of n cells each: Pfa(T) = E[exp(-T max(m1, m2))], m = mean of n cells.
    Each mean is Gamma(n, 1/n); integrate numerically in log space."""
    g = stats.gamma(n, scale=1 / n)
    def log_pfa(T):
        x = np.linspace(1e-9, 1 + 40 / np.sqrt(n), 20001)
        f = np.log(2) + g.logcdf(x) + g.logpdf(x) - T * x
        return special.logsumexp(f) + np.log(x[1] - x[0])
    return optimize.brentq(lambda T: log_pfa(T) - np.log(pfa), 1e-6, 1e4)


def os_k(n, rank):
    return min(n, max(1, int(round(rank * n))))


@lru_cache(maxsize=None)
def os_factor(n, k, pfa):
    """Ordered-statistic: noise estimate is the k-th smallest of n cells. Pfa = prod_{i<k} (n-i)/(n-i+T)."""
    i = np.arange(k)
    log_pfa = lambda T: np.sum(np.log(n - i) - np.log(n - i + T))
    return optimize.brentq(lambda T: log_pfa(T) - np.log(pfa), 1e-9, 1e9)
