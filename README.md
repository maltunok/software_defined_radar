# sdradar: software-defined pulse-Doppler radar in Python

> **New to radar?** [docs/RADAR_BASICS.md](docs/RADAR_BASICS.md) explains radar from zero, using this project's code, numbers and figures.

Everything that makes up the radar is code: the waveform, timing, signal processing, detection and tracking. The hardware only sends and receives I/Q samples. The same code runs unchanged on the simulator, on an ADALM-Pluto, and on recorded data.

```
 configs/*.yaml ─► RadarConfig ─► waveforms.make_pulse ─► Frontend.capture() ─► Processor ─► Tracker ─► display
                   (parameters)    (lfm, barker13, ...)     sim | pluto | replay   compression   alpha-beta
                                                                                     MTI, Doppler
                                                                                     CFAR (ca|go|os)
                                                                                     sidelobe blanking
```

## Installation and first run

```bash
pip install -e .                 # numpy, scipy, matplotlib, pyyaml, pillow
python -m sdradar run --live     # simulator, live range-Doppler display
python -m pytest tests           # 29 tests
```

Other commands:

```bash
python -m sdradar waveforms                        # resolution and sidelobe table of the waveforms
python -m sdradar budget                           # radar equation: predicted vs measured SNR of each target
python -m sdradar run --cfar os                    # choose the CFAR type from the command line
python -m sdradar run -w barker13 -n 10            # choose the waveform from the command line
python -m sdradar run --gif demo.gif --png last.png  # save output without a screen
python -m sdradar record -c configs/pluto.yaml -n 50 -o rec.npz
python -m sdradar run -f replay -i rec.npz         # acquisition settings (fc, fs, PRI...) are read from the recording
```

From Jupyter:

```python
from sdradar import load_config, make_pulse, make_frontend, Processor
cfg, fe_spec = load_config("configs/sim.yaml")
pulse = make_pulse(cfg)
with make_frontend(fe_spec) as fe:
    fe.configure(cfg, pulse)
    power, detections = Processor(cfg, pulse).process(fe.capture())
```

## Files

| File | Purpose |
|---|---|
| `config.py` | All parameters and derived quantities (resolution, ambiguity limits). `validate()` rejects inconsistent settings. |
| `waveforms.py` | Waveform library: `lfm`, `barker13`, `frank16`, `p4`, `cw_pulse`, `phase_code` (your own phase code from YAML). |
| `frontends/simulator.py` | Radar equation, thermal noise, transmitter leakage, phase noise, ADC. Targets move between CPIs. |
| `frontends/pluto.py` | ADALM-Pluto (pyadi-iio). Details below. |
| `frontends/replay.py` | Plays back data recorded with `record`. |
| `processing.py` | Pulse compression, MTI (`mean`, `two_pulse`, `three_pulse`), Doppler FFT, CFAR (`ca`, `go`, `os`), range-sidelobe blanking, sub-bin estimation. |
| `budget.py` | Radar equation: single-sample SNR + pulse compression gain + Doppler gain + MTI response. |
| `tracker.py` | Nearest-neighbour association + alpha-beta filter; confirmation after 3 hits. |
| `display.py` | Range-Doppler map, detections, tracks, ground truth (simulator only). |
| `docs/` | Beginner's guide, and `make_figures.py`, which draws its figures. |

## Adding a new waveform

This is the core of a software-defined radar: write a function, register it, and name it in the YAML.

```python
from sdradar import register
import numpy as np

@register("my_code")
def my_code(n, cfg):              # n: number of samples in the pulse
    return np.exp(1j * np.pi * np.random.default_rng(7).integers(0, 2, n))
```

You can also give a phase code without writing any code:

```yaml
radar:
  waveform: phase_code
  code: [0, 0, 0, 180, 180, 0, 180]     # Barker-7, degrees
```

Applying a Hamming window to a phase code does not lower its sidelobes; it raises them (see the `waveforms` table). That is why `window: auto` applies the window only to LFM and P4.

## Simulator results (configs/sim.yaml, 20 noise realisations)

| Waveform | Missed targets | False alarms (sidelobe blanking off) | False alarms (on, default) |
|---|---|---|---|
| lfm | 0 / 80 | 0 | 0 |
| p4 | 0 / 80 | 0 | 0 |
| frank16 | 0 / 80 | 4 | 0 |
| barker13 | 0 / 80 | 15 | 1 |

Barker's false alarms are range sidelobes of the car, the strongest target. They appear at the car's speed, about 88 m away from it. CFAR cannot remove them: the sidelobes lie only in the target's own Doppler row, while CFAR averages over 25 rows. `sidelobe_blanking: true` computes the sidelobe envelope from the waveform. If a candidate no longer crosses the CFAR threshold once the sidelobe power of stronger detections (with a 6 dB margin) is subtracted, it is removed.

CFAR types:
- `ca`: cell-averaging. The default and the most sensitive.
- `go`: greatest-of the nearer and farther half. Good at clutter edges.
- `os`: ordered-statistic. It sees a weak target right next to a strong one, which `ca` masks. It takes about 125 ms per frame.

All three threshold factors are computed exactly from `pfa`, and a test checks each one against simulated noise.

## Running with the ADALM-Pluto

An SDR has no notion of a pulse. A pulsed radar is built like this:

1. **Transmit:** One PRI of samples (pulse + zeros) is written to a *cyclic* buffer; the DAC repeats it continuously.
2. **Receive:** `n_pulses + 2` PRIs of samples are captured in one burst.
3. **Alignment:** The transmit and receive streams do not start at the same moment. The signal leaking from transmitter to receiver (at about 0 m) is located with a matched filter and taken as the time origin. A warning is issued if the leakage peak is less than 15 dB above the median.
4. TX and RX use the same reference clock, so the phase is coherent from pulse to pulse; Doppler depends on this.

This logic was tested with a fake Pluto in `tests/` (random start each time, target at 150 m and 10 m/s). **It has not been tried on a real device.**

Preparation:
- On Windows, first install [libiio](https://github.com/analogdevicesinc/libiio/releases), then run `pip install -e .[pluto]`.
- Find the device address with `iio_info -s` and put it in `uri` in `configs/pluto.yaml`.
- The Pluto operates between 325 MHz and 3.8 GHz. The configuration uses 2.44 GHz.

**Suggested order:**
1. **Cable test:** TX → 30–40 dB attenuator → RX. The map should show only leakage around 0 m. Zero the displayed range with `range_offset`.
2. **With a delay line:** Add a cable of known length and compare the measured range with the cable's electrical length.
3. **With antennas:** Two separate antennas with some distance between them. A walking person is easily visible at 2.44 GHz with 1.2 m/s resolution.

**Transmit limits:** In Turkey's BTK licence-exempt table, the limit for radiodetermination at 2400–2483.5 MHz is 25 mW e.i.r.p. The Pluto's output plus antenna gain can exceed this; keep it low with `tx_gain_db` and check the current regulations for your country.

## Known limitations

- The Pluto's 12-bit ADC and limited TX/RX isolation cause the same problem in real life that the 8-bit simulation experiment shows. Separate antennas with a metal screen between them help a lot.
- Phase noise spreads the leakage along the Doppler axis (try `phase_noise_deg: 1.0`). MTI cannot remove it completely; `min_range` excludes the nearest ranges from detection.
- Targets are assumed not to change range cell within a CPI (true for slow targets).
- A target faster than ±v_max aliases (for example, 140 m/s appears as −118 m/s). This is a physical limit; a shorter PRI raises v_max.
- No angle information: there is only one receive channel. With a Pluto+ (2 RX) or an ADALM-PHASER, the MUSIC algorithm from your `musicalgo` project could be added here.
