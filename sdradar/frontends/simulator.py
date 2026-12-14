"""Physics-based stand-in for an SDR: radar equation, thermal noise, TX leakage, phase noise, ADC quantisation."""
import numpy as np
from .base import Frontend

K_B = 1.380649e-23
C = 299_792_458.0

DEFAULT_TARGETS = [
    {"name": "car",        "range": 300.0, "velocity": 20.0,  "rcs": 10.0},
    {"name": "motorcycle", "range": 303.0, "velocity": -12.0, "rcs": 2.0},
    {"name": "drone",      "range": 120.0, "velocity": 8.0,   "rcs": 0.05},
    {"name": "truck",      "range": 600.0, "velocity": -25.0, "rcs": 50.0},
]
DEFAULT_CLUTTER = [{"range": 90.0, "rcs": 200.0}, {"range": 210.0, "rcs": 1000.0}, {"range": 450.0, "rcs": 3000.0}]


class SimulatorFrontend(Frontend):
    def __init__(self, targets=None, clutter=None, tx_power=0.1, antenna_gain_dbi=15.0, noise_figure_db=6.0,
                 isolation_db=40.0, adc_bits=12, phase_noise_deg=0.0, cpi_interval=0.2, seed=0):
        self.targets = [dict(t) for t in (DEFAULT_TARGETS if targets is None else targets)]
        self.clutter = [dict(c) for c in (DEFAULT_CLUTTER if clutter is None else clutter)]
        self.tx_power, self.G = tx_power, 10 ** (antenna_gain_dbi / 10)
        self.F, self.isolation = 10 ** (noise_figure_db / 10), 10 ** (-isolation_db / 10)
        self.adc_bits, self.phase_noise = adc_bits, np.deg2rad(phase_noise_deg)
        self.cpi_interval = cpi_interval
        self.rng = np.random.default_rng(seed)
        self.timestamp = 0.0

    def configure(self, cfg, pulse):
        self.cfg, self.pulse = cfg, pulse
        self.nfft = 1 << int(np.ceil(np.log2(cfg.n_window + len(pulse))))
        self.P = np.fft.fft(pulse, self.nfft)
        self.f = np.fft.fftfreq(self.nfft, 1 / cfg.fs)
        if self.cpi_interval < cfg.cpi_duration:
            raise ValueError("cpi_interval shorter than one CPI")

    def _delayed(self, tau):
        """Pulse delayed by tau seconds (exact fractional delay for a band-limited pulse)."""
        return np.fft.ifft(self.P * np.exp(-2j * np.pi * self.f * tau))[: self.cfg.n_window]

    def _echo(self, R0, v, rcs, tm):
        cfg = self.cfg
        R_mid = R0 - v * (self.timestamp + cfg.cpi_duration / 2)
        R = R0 - v * (self.timestamp + tm)                      # range at each pulse
        p_r = self.tx_power * self.G ** 2 * cfg.lam ** 2 * rcs / ((4 * np.pi) ** 3 * R_mid ** 4)
        return np.sqrt(p_r) * np.exp(-4j * np.pi * R / cfg.lam)[:, None] * self._delayed(2 * R_mid / C)[None, :]

    def truth(self, t=None):
        t = self.timestamp if t is None else t
        return [(tg["name"], tg["range"] - tg["velocity"] * t, tg["velocity"]) for tg in self.targets]

    def noise_power(self):
        return K_B * 290 * self.cfg.fs * self.F

    def capture(self):
        cfg = self.cfg
        tm = np.arange(cfg.n_pulses) * cfg.pri
        x = np.sqrt(self.tx_power * self.isolation) * np.tile(self._delayed(0.0), (cfg.n_pulses, 1))
        for tg in self.targets:
            x = x + self._echo(tg["range"], tg["velocity"], tg["rcs"], tm)
        for cl in self.clutter:
            x = x + self._echo(cl["range"], 0.0, cl["rcs"], tm)
        if self.phase_noise:
            x = x * np.exp(1j * self.rng.normal(0, self.phase_noise, (cfg.n_pulses, 1)))
        pn = self.noise_power()
        x = x + np.sqrt(pn / 2) * (self.rng.normal(size=x.shape) + 1j * self.rng.normal(size=x.shape))
        if self.adc_bits:
            full = 1.1 * max(np.abs(x.real).max(), np.abs(x.imag).max())
            lsb = 2 * full / 2 ** self.adc_bits
            x = lsb * (np.round(x.real / lsb) + 1j * np.round(x.imag / lsb))
        self.last_timestamp = self.timestamp
        self.timestamp += self.cpi_interval
        return x
