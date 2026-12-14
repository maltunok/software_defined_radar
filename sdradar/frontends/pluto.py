"""ADALM-Pluto (AD9363) frontend via pyadi-iio.

How a pulsed radar is made from an SDR that has no notion of pulses:
  * TX: one PRI of samples (pulse + zeros) in a *cyclic* buffer -> the DAC repeats it forever.
  * RX: grab (n_pulses + 2) PRIs in one burst.
  * TX and RX streams are not time-aligned, so the strongest return (TX->RX leakage, ~0 m)
    is located by matched filtering and used as the time origin. Then the burst is cut into pulses.
TX and RX share one reference clock, so the pulse-to-pulse phase is coherent (needed for Doppler).
"""
import time
import warnings
import numpy as np
from .base import Frontend

AD9363_RANGE = (325e6, 3.8e9)
AD9364_RANGE = (70e6, 6.0e9)       # common firmware "hack" (unsupported by ADI)


class PlutoFrontend(Frontend):
    def __init__(self, uri="ip:192.168.2.1", rx_gain_db=30, tx_gain_db=-30, rf_bandwidth=None,
                 extended_range=False, min_leakage_db=15.0, sdr=None):
        self.uri, self.rx_gain, self.tx_gain = uri, rx_gain_db, tx_gain_db
        self.rf_bandwidth, self.extended_range = rf_bandwidth, extended_range
        self.min_leakage_db, self.sdr = min_leakage_db, sdr

    def configure(self, cfg, pulse):
        lo, hi = AD9364_RANGE if self.extended_range else AD9363_RANGE
        if not lo <= cfg.fc <= hi:
            raise ValueError(f"Pluto cannot tune to {cfg.fc / 1e9:.3f} GHz (supported {lo / 1e9:.3f}-{hi / 1e9:.1f} GHz)")
        if self.tx_gain > 0:
            raise ValueError("tx_gain_db is an attenuation and must be <= 0")
        self.cfg, self.pulse = cfg, pulse
        if self.sdr is None:
            import adi                                   # only needed for real hardware
            self.sdr = adi.Pluto(self.uri)
        s = self.sdr
        s.sample_rate = int(cfg.fs)
        bw = int(self.rf_bandwidth or cfg.fs)
        s.rx_rf_bandwidth = s.tx_rf_bandwidth = bw
        s.rx_lo = s.tx_lo = int(cfg.fc)
        s.gain_control_mode_chan0 = "manual"
        s.rx_hardwaregain_chan0 = self.rx_gain
        s.tx_hardwaregain_chan0 = self.tx_gain
        s.rx_buffer_size = (cfg.n_pulses + 2) * cfg.pri_samples
        frame = np.zeros(cfg.pri_samples, complex)
        frame[: len(pulse)] = pulse / np.abs(pulse).max() * 2 ** 14 * 0.5
        s.tx_cyclic_buffer = True
        s.tx(frame)
        n = 1 << int(np.ceil(np.log2(2 * cfg.pri_samples + len(pulse))))
        self._nfft, self._ref = n, np.conj(np.fft.fft(pulse, n))
        for _ in range(3):                               # let AGC/LO settle, drop stale buffers
            s.rx()

    def _align(self, x):
        """Sample index (mod PRI) where the pulse is transmitted, from the leakage peak."""
        P = self.cfg.pri_samples
        mf = np.abs(np.fft.ifft(np.fft.fft(x[: 2 * P], self._nfft) * self._ref)[: 2 * P]) ** 2
        folded = mf[:P] + mf[P:2 * P]                    # integrate two PRIs
        k = int(np.argmax(folded))
        ratio = 10 * np.log10(folded[k] / np.median(folded))
        if ratio < self.min_leakage_db:
            warnings.warn(f"leakage peak only {ratio:.1f} dB above median; time alignment may be wrong "
                          "(raise tx/rx gain or improve the loop)")
        return k

    def capture(self):
        cfg = self.cfg
        x = np.asarray(self.sdr.rx(), complex) / 2 ** 11  # 12-bit ADC -> about +-1
        self.timestamp = time.monotonic()
        k = self._align(x)
        P = cfg.pri_samples
        cube = x[k: k + cfg.n_pulses * P].reshape(cfg.n_pulses, P)
        return cube[:, : cfg.n_window]

    def close(self):
        if self.sdr is not None:
            for fn in ("tx_destroy_buffer", "rx_destroy_buffer"):
                try: getattr(self.sdr, fn)()
                except Exception: pass
