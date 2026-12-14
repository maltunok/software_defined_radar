"""Radar parameters. Everything that defines the radar lives here, not in the hardware."""
from dataclasses import dataclass, field, fields
import yaml

C = 299_792_458.0


@dataclass
class RadarConfig:
    # RF / timing
    fc: float = 5.8e9             # carrier frequency (Hz)
    fs: float = 25e6              # sample rate (Hz)
    bandwidth: float = 20e6       # waveform bandwidth (Hz), used by LFM/P4
    pulse_width: float = 2e-6     # (s)
    pri: float = 100e-6           # pulse repetition interval (s)
    n_pulses: int = 128           # pulses per CPI
    max_range: float = 1000.0     # last processed range (m)
    # waveform
    waveform: str = "lfm"         # see sdradar.waveforms.WAVEFORMS
    code: list = field(default_factory=list)   # phase code in degrees, for waveform "phase_code"
    # processing
    window: str = "auto"          # range window: auto | none | hamming | hann | blackman
    mti: str = "mean"             # none | mean | two_pulse | three_pulse
    cfar: str = "ca"              # ca (cell-averaging) | go (greatest-of) | os (ordered-statistic)
    pfa: float = 1e-7             # CFAR false-alarm probability
    os_rank: float = 0.75         # OS-CFAR: which fraction of the sorted training cells is the noise estimate
    guard: tuple = (4, 4)         # CFAR guard cells (doppler, range)
    train: tuple = (8, 8)         # CFAR training cells (doppler, range)
    sidelobe_blanking: bool = True   # drop detections that are only range sidelobes of a stronger target
    min_range: float = 0.0        # ignore detections closer than this (m), e.g. leakage residue
    range_offset: float = 0.0     # calibration: subtracted from every range (m), e.g. cable delay

    # ---- derived quantities ----
    @property
    def lam(self): return C / self.fc
    @property
    def n_pulse_samples(self): return int(round(self.pulse_width * self.fs))
    @property
    def pri_samples(self): return int(round(self.pri * self.fs))
    @property
    def n_range_gates(self): return int(2 * self.max_range / C * self.fs) + 1
    @property
    def n_window(self): return self.n_range_gates + self.n_pulse_samples
    @property
    def range_resolution(self): return C / (2 * self.bandwidth)
    @property
    def range_bin(self): return C / (2 * self.fs)
    @property
    def velocity_resolution(self): return self.lam / (2 * self.n_pulses * self.pri)
    @property
    def max_velocity(self): return self.lam / (4 * self.pri)
    @property
    def unambiguous_range(self): return C * self.pri / 2
    @property
    def cpi_duration(self): return self.n_pulses * self.pri

    def validate(self):
        errs = []
        if abs(self.pri * self.fs - self.pri_samples) > 1e-6:
            errs.append(f"pri*fs = {self.pri * self.fs} must be an integer number of samples")
        if self.n_window > self.pri_samples:
            errs.append(f"max_range + pulse ({self.n_window} samples) does not fit in one PRI ({self.pri_samples})")
        if self.max_range > self.unambiguous_range:
            errs.append("max_range beyond unambiguous range c*PRI/2")
        if self.bandwidth > self.fs:
            errs.append("bandwidth must not exceed sample rate")
        if self.n_pulse_samples < 2:
            errs.append("pulse is shorter than 2 samples")
        for name, allowed in [("window", ("auto", "none", "hamming", "hann", "blackman")),
                              ("mti", ("none", "mean", "two_pulse", "three_pulse")),
                              ("cfar", ("ca", "go", "os"))]:
            if getattr(self, name) not in allowed:
                errs.append(f"{name} '{getattr(self, name)}' is not one of {', '.join(allowed)}")
        if not 0 < self.pfa < 1:
            errs.append("pfa must be between 0 and 1")
        if not 0 < self.os_rank < 1:
            errs.append("os_rank must be between 0 and 1")
        if len(self.guard) != 2 or len(self.train) != 2 or min(self.guard) < 0 or min(self.train) < 1:
            errs.append("guard and train are (doppler, range) pairs; guard >= 0, train >= 1")
        elif 2 * (self.guard[0] + self.train[0]) + 1 > self.n_pulses:
            errs.append("CFAR window is taller than the Doppler axis (reduce guard/train or add pulses)")
        elif 2 * (self.guard[1] + self.train[1]) + 1 > self.n_range_gates:
            errs.append("CFAR window is wider than the range axis (reduce guard/train or raise max_range)")
        if errs:
            raise ValueError("Invalid radar config:\n  " + "\n  ".join(errs))
        return self

    def summary(self):
        return (f"fc {self.fc / 1e9:.3f} GHz | {self.waveform}, B {self.bandwidth / 1e6:.0f} MHz, "
                f"T {self.pulse_width * 1e6:.1f} us | PRI {self.pri * 1e6:.0f} us x {self.n_pulses}\n"
                f"range res {self.range_resolution:.1f} m, bin {self.range_bin:.1f} m, max {self.max_range:.0f} m | "
                f"vel res {self.velocity_resolution:.2f} m/s, unambiguous +-{self.max_velocity:.0f} m/s")


# Fields that describe how the data was *acquired*. A recording fixes them; the rest (MTI, CFAR, ...) is
# processing and may be changed freely when the recording is replayed.
ACQUISITION_FIELDS = ("fc", "fs", "bandwidth", "pulse_width", "pri", "n_pulses", "max_range", "waveform", "code")


def _coerce(radar):
    """YAML/JSON give strings ("2e6") and lists; convert each value to its field's type."""
    defaults = RadarConfig()
    for k, v in radar.items():
        d = getattr(defaults, k)
        if isinstance(d, bool): radar[k] = bool(v)
        elif isinstance(d, float): radar[k] = float(v)
        elif isinstance(d, int): radar[k] = int(v)
        elif isinstance(d, tuple): radar[k] = tuple(int(x) for x in v)
        elif isinstance(d, list): radar[k] = [float(x) for x in v]
    return radar


def load_config(path):
    """YAML with sections: radar (RadarConfig fields), frontend (type + params), display (optional)."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    names = {f.name for f in fields(RadarConfig)}
    radar = raw.get("radar", {})
    unknown = set(radar) - names
    if unknown:
        raise ValueError(f"Unknown radar keys: {sorted(unknown)}")
    return RadarConfig(**_coerce(radar)).validate(), raw.get("frontend", {"type": "sim"})


def recording_config(path, cfg):
    """Config for replaying `path`: acquisition fields from the recording, processing fields from `cfg`."""
    import json
    import numpy as np
    with np.load(path, allow_pickle=False) as d:
        if "config" not in d:
            return cfg
        rec = json.loads(str(d["config"]))
    acq = _coerce({k: rec[k] for k in ACQUISITION_FIELDS if k in rec})
    return RadarConfig(**{**cfg.__dict__, **acq}).validate()
