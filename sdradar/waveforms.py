"""Waveform library. Adding a waveform = writing one function and decorating it with @register."""
import numpy as np

WAVEFORMS = {}


def register(name):
    def deco(fn):
        WAVEFORMS[name] = fn
        return fn
    return deco


def make_pulse(cfg):
    """Complex baseband pulse, unit amplitude, cfg.n_pulse_samples long."""
    if cfg.waveform not in WAVEFORMS:
        raise ValueError(f"Unknown waveform '{cfg.waveform}'. Available: {sorted(WAVEFORMS)}")
    p = np.asarray(WAVEFORMS[cfg.waveform](cfg.n_pulse_samples, cfg), dtype=np.complex128)
    return p / np.sqrt(np.mean(np.abs(p) ** 2))


def _phase_coded(n, phases_rad):
    """Stretch a chip sequence to n samples."""
    idx = np.arange(n) * len(phases_rad) // n
    return np.exp(1j * np.asarray(phases_rad)[idx])


@register("cw_pulse")
def cw_pulse(n, cfg):
    return np.ones(n)


@register("lfm")
def lfm(n, cfg):
    t = np.arange(n) / cfg.fs
    T = n / cfg.fs
    return np.exp(1j * np.pi * cfg.bandwidth / T * (t - T / 2) ** 2)


@register("barker13")
def barker13(n, cfg):
    return _phase_coded(n, np.pi * (np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1]) < 0))


@register("frank16")
def frank16(n, cfg):
    N = 4
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return _phase_coded(n, (2 * np.pi / N * i * j).ravel())


@register("p4")
def p4(n, cfg):
    N = max(2, int(round(cfg.bandwidth * cfg.pulse_width)))
    k = np.arange(N)
    return _phase_coded(n, np.pi * k ** 2 / N - np.pi * k)


@register("phase_code")
def phase_code(n, cfg):
    if not cfg.code:
        raise ValueError("waveform 'phase_code' needs radar.code: list of phases in degrees")
    return _phase_coded(n, np.deg2rad(cfg.code))


def properties(pulse, fs, window=None, up=16):
    """Matched-filter mainlobe width (m, -3 dB) and peak sidelobe level (dB),
    measured on a 16x interpolated output so sidelobe peaks between samples are not missed."""
    from scipy.signal import resample
    ref = pulse * (window if window is not None else 1)
    ac = np.correlate(np.concatenate([np.zeros(len(pulse)), pulse, np.zeros(len(pulse))]), ref, "valid")
    ac = np.abs(resample(ac, up * len(ac)))
    ac /= ac.max()
    pk = int(np.argmax(ac))
    r = pk
    while r + 1 < len(ac) and ac[r + 1] <= ac[r]: r += 1
    l = pk
    while l - 1 >= 0 and ac[l - 1] <= ac[l]: l -= 1
    side = np.concatenate([ac[:l], ac[r + 1:]])
    pslr = 20 * np.log10(side.max()) if side.size else -np.inf
    width = np.sum(ac[l:r + 1] >= 10 ** (-3 / 20)) / up
    return width / fs * 299_792_458.0 / 2, pslr
