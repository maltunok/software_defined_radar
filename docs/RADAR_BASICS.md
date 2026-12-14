# Radar from zero, using this project

This guide explains how a radar works, assuming you know nothing about radar. Every idea is tied to the
file in `sdradar/` that implements it and to a command you can run to see it. The numbers come from
[`configs/sim.yaml`](../configs/sim.yaml). The figures are drawn by [`make_figures.py`](make_figures.py)
using this code, so they always match it.

Only two pieces of school physics are needed: radio waves travel at the speed of light
(c ≈ 300 000 km/s = 0.3 m per nanosecond), and a wave is a repeating oscillation with a frequency and a phase.

---

## 1. What a radar does

A radar **shouts and listens**. It sends out a short burst of radio energy (a *pulse*). Anything in the way
reflects a tiny part of it back. From the echo the radar works out:

| Question | Measured from | This project |
|---|---|---|
| *How far?* (range) | how long the echo took to come back | yes |
| *How fast, towards or away?* (radial velocity) | how the echo's phase changes from pulse to pulse (Doppler) | yes |
| *In which direction?* (angle) | which antenna element heard it first | no (one receive channel) |
| *Is it really something?* (detection) | is the echo clearly stronger than the noise around it | yes |

![pulses](img/1_pulses.png)

**Range.** The echo travels out *and back*, so `R = c · t / 2`. An echo 4 µs after the pulse means
`R = 3e8 × 4e-6 / 2 = 600 m`.

**PRI (pulse repetition interval).** The radar repeats the pulse every PRI (100 µs here) and listens in between.
An echo that comes back *after* the next pulse has gone out cannot be told apart from a close target, which
limits the **unambiguous range** to `c · PRI / 2` = 15 km. The project only processes up to `max_range` = 1000 m.

**Why "software-defined"?** In a classic radar the pulse shape, timing and filters are built into hardware.
Here the hardware (an SDR such as the ADALM-Pluto) only converts between radio waves and streams of numbers
(**I/Q samples**, see the box below). Everything else is Python. Changing the waveform is a line in a YAML file.

> **I/Q samples in one paragraph.** The receiver shifts the radio signal (5.8 GHz here) down to 0 Hz and
> samples it `fs` = 25 million times per second. Each sample is a complex number `I + jQ`: its *size* is the
> signal strength, its *angle* is the phase of the wave at that moment. Keeping the phase is what makes
> velocity measurement possible (section 4).

## 2. The processing chain

```
 configs/*.yaml ─► RadarConfig ─► make_pulse ─► Frontend.capture() ─► Processor ──────────────────────────► Tracker
                   parameters     waveform      sim | pluto | replay   pulse compression → MTI → Doppler FFT  alpha-beta
                                                                       → CFAR → sidelobe blanking
```

One **CPI** (coherent processing interval) is a burst of `n_pulses` = 128 pulses. The frontend returns it as a
**data cube** (really a 2-D array): one row per pulse and one column per range sample ("fast time"). The column
index is range and the row index is pulse time ("slow time"). Every stage below turns this array into a
more useful array.

| Step | File | Input → output |
|---|---|---|
| Waveform | [`waveforms.py`](../sdradar/waveforms.py) | parameters → one pulse (50 complex samples) |
| Frontend | [`frontends/`](../sdradar/frontends/) | pulse → 128 × 217 cube of received samples |
| Pulse compression | [`processing.py`](../sdradar/processing.py) `compress` | cube → sharp peaks at each target's range |
| MTI | `mti` | removes everything that does not move |
| Doppler FFT | `doppler` | 128 pulses → 128 velocity bins: the **range-Doppler map** |
| CFAR | `threshold` | map → yes/no per cell: "clearly above local noise?" |
| Sidelobe blanking, peak picking | `detect` | yes/no cells → list of detections (range, velocity, SNR) |
| Tracking | [`tracker.py`](../sdradar/tracker.py) | detections over time → stable, numbered tracks |

## 3. Pulse compression: long pulse, sharp range

Two wishes conflict:

* **Energy.** The echo of a small drone is around 10 dB *below* the receiver's own noise (see section 7).
  A longer pulse puts more energy on the target.
* **Resolution.** A 2 µs pulse is 300 m long in space. Two cars 10 m apart would blur into one echo.

The trick is to make the pulse long but *not uniform*. The **LFM chirp** sweeps its frequency from −10 to
+10 MHz during the pulse, so every part of it is different. The receiver runs a **matched filter**: it slides
a copy of the transmitted pulse along the received signal and adds up the products. Only at the exact
alignment do all 50 samples add up in phase, which gives a peak about `c / (2B)` = 7.5 m wide. The 300 m pulse has been
*compressed* to 7.5 m, and the target's energy is collected into one cell.

![pulse compression](img/2_pulse_compression.png)

* **Range resolution** `c / (2·bandwidth)` depends only on the bandwidth, not on the pulse length.
* **Processing gain.** Signal adds up coherently (×50 in amplitude, i.e. ×2500 in power) while noise adds up randomly
  (×50 in power). The gain is 50 = **+17 dB**.
* **Sidelobes.** Not all energy ends up in the peak. The orange curve (no window) has sidelobes at −13 dB, so a
  strong target would make fake small targets near it. Weighting the filter with a **window** (Hamming, blue)
  pushes them to about −34 dB at the cost of a slightly wider peak and 1.4 dB less gain. Run
  `python -m sdradar waveforms` to compare all waveforms. Phase codes (Barker, Frank, P4) are other ways of
  making a pulse "non-uniform".
* Implementation: `Processor.compress` does the sliding correlation as a multiplication in the frequency
  domain (FFT → multiply by conjugate of the pulse spectrum → inverse FFT), which is much faster.

## 4. Doppler: velocity from phase

The radio wave has wavelength `λ = c / fc` = 5.2 cm. If a car comes 2.6 cm closer between two pulses, its
echo path is 5.2 cm shorter, one full wavelength, and the echo's phase turns by a full circle.
Pulses are 100 µs apart, so a car at 20 m/s moves 2 mm per pulse. That is a small but steady phase step
from pulse to pulse. In the cube it shows up as a rotation down the column of that range cell:

![doppler](img/3_doppler.png)

A steady rotation is a frequency, the **Doppler frequency** `f_d = 2v/λ` (773 Hz for 20 m/s). An **FFT** across
the 128 pulses measures it and turns each range cell into 128 velocity bins. The result is the
**range-Doppler map**, the main picture of this project (`python -m sdradar run --live`).

* **Velocity resolution** `λ / (2 · n_pulses · PRI)` = 2.0 m/s. A longer CPI gives finer velocity.
* **Unambiguous velocity** ±`λ / (4·PRI)` = ±129 m/s. Faster targets *alias*: a target at 140 m/s shows
  up at −118 m/s, the same way a car wheel in a film seems to turn backwards. The velocity axis wraps around
  like a clock.
* The FFT also adds the 128 pulses coherently: another ×128 = **+21 dB** (minus 1.8 dB for the Hann window).
* "Radial" means only the speed component *towards or away* from the radar. A car crossing in front of the radar
  shows 0 m/s.

## 5. MTI: removing what does not move

Buildings, trees and the ground reflect far more than cars do. In the simulator, `clutter` objects of
200–3000 m² sit at 90, 210 and 450 m, compared with 0.05 m² for the drone. They do not move, so their phase is
the same in every pulse and they all land at 0 m/s. **MTI** (moving target indication) removes them before the
Doppler FFT:

* `mean`: subtract the average over the CPI. Anything that is the same in every pulse vanishes.
* `two_pulse` / `three_pulse`: subtract neighbouring pulses. Classic, but they also weaken slow targets
  (`sdradar budget` shows the loss in the `+MTI` column).

![MTI](img/4_range_doppler_mti.png)

The left map is processed with `mti: none`: a wall of clutter at 0 m/s and false detections on it (orange
circles). The right map uses `mti: mean`: four detections, all of them real. The same mechanism removes the
transmitter's own leakage into the receiver, which is the huge signal at 0 m.

## 6. Detection: CFAR and sidelobe blanking

Noise is random, so some noise cells will always be strong. "Detect everything above X dB" fails because the
noise level changes with gain, temperature and interference. **CFAR** (constant false alarm rate) estimates the
noise *locally*. For each cell under test, it averages a ring of **training cells** around it, skipping a few
**guard cells** that the target's own energy spills into. It then multiplies that average by a factor chosen
so that pure noise crosses the threshold with probability `pfa` (1e-7: about one false alarm in 10 million cells).

```
 T T T T T T T      T = training cells: estimate the noise here
 T T G G G T T      G = guard cells: skipped
 T T G X G T T      X = cell under test
 T T G G G T T
 T T T T T T T
```

Three variants are available (`cfar:` in the YAML, or `--cfar` on the command line):

| `cfar` | Noise estimate | Good at | Weak at | Speed |
|---|---|---|---|---|
| `ca` (default) | average of all training cells | uniform noise, best sensitivity | a strong target in the ring raises the threshold and **masks** a weak neighbour | 0.5 ms |
| `go` | larger of the "nearer" and "farther" half | edges of clutter regions | masking is worse | 6 ms |
| `os` | the 75 % value of the *sorted* training cells | **weak target next to a strong one** | slightly less sensitive | 125 ms |

All three factors are computed exactly from the statistics of radar noise, and a test checks them against a
noise simulation (`test_cfar_false_alarm_rate_matches_pfa`).

**Range sidelobes and blanking.** Section 3 showed that a compressed pulse has sidelobes about −34 dB down. A
very strong target (a truck or building at 44 dB above the noise) therefore has sidelobes about 10 dB above
the noise. They lie along its own Doppler row, up to one pulse length (300 m) on either side:

![CFAR and sidelobes](img/5_cfar_sidelobes.png)

CFAR averages over 25 Doppler rows, so this thin shelf barely raises the threshold (orange), and its highest
point crosses it: a **ghost** target 150 m in front of the real one. No CFAR variant fixes this, because the
shelf sits in a single row. The detector instead uses what it knows. It has the waveform, so it can compute exactly
how strong the sidelobes of every detected target are at every range offset (`sidelobe_envelope`). The
blanking step goes from the strongest detection to the weakest, subtracts the sidelobe power (+6 dB margin)
that stronger targets put on each candidate, and drops the candidate if the rest no longer crosses the CFAR
threshold. A real weak target is far above the sidelobe level and survives. A test checks that.

Results on the simulator scene, 20 noise realisations, 4 targets each (80 chances to miss):

| Waveform | Missed | False alarms before | False alarms now |
|---|---|---|---|
| lfm | 0 / 80 | 0 | 0 |
| p4 | 0 / 80 | 0 | 0 |
| frank16 | 0 / 80 | 4 | 0 |
| barker13 | 0 / 80 | 15 | 1 |

## 7. The radar equation: why the drone is visible at all

Run `python -m sdradar budget`:

```
target        R (m)    RCS | 1 sample +pulse c. +Doppler  +MTI = predicted | measured
car             300  10.00 |     -3.8     +15.6    +19.3  +0.0 =      31.1 |     29.3
drone           120   0.05 |    -10.9     +15.6    +19.3  +0.0 =      24.0 |     21.4
truck           600  50.00 |     -8.8     +15.6    +19.3  +0.0 =      26.0 |     21.1
```

* **Received power** `P_r = P_t G² λ² σ / ((4π)³ R⁴)`. `σ` (RCS, radar cross section, m²) is how big the
  target looks to the radar: about 0.05 for a small drone, 10 for a car, 50 for a truck. Note the **R⁴**: double the distance
  and the echo is 16 times (12 dB) weaker, because the wave spreads out on the way there *and* back.
* **Noise** `k · T · F · fs`: thermal noise of the electronics in the sampled bandwidth (`F` = noise figure).
* Per sample, every target is **below the noise** (negative SNR). Pulse compression (+15.6 dB) and the
  Doppler FFT (+19.3 dB) together add about 35 dB and lift them well above it.
* Detection needs about `10·log10(−ln pfa)` = 12 dB, plus a few dB of margin.
* "measured" is lower than predicted. Part of that is **straddle loss**: a target between two bins loses up
  to ~3 dB. With `adc_bits: 0` the gap shrinks to 0–1.5 dB. The rest is **ADC quantisation**. The analog-to-digital converter's full
  scale is set by the strongest signal (the 3000 m² clutter), and with 12 bits its rounding noise is about
  as large as the thermal noise. With 8 bits the drone disappears (`test_8bit_adc_fails_12bit_works`).
  Real radars fight the same problem.

## 8. Tracking

Detections are snapshots. The **tracker** ([`tracker.py`](../sdradar/tracker.py)) connects them over time:

1. **Predict** where each track should be now: `range − velocity × elapsed time`.
2. **Associate** each detection with the nearest predicted track inside a gate (± range, ± velocity).
3. **Update** with an **alpha-beta filter**: move the estimate a fraction `alpha` of the way towards the
   measurement. This smooths out the noise.
4. A new track is shown only after **3 hits** (confirmation), which filters out single false alarms. A track is
   deleted after 3 misses.

## 9. Real hardware (ADALM-Pluto)

An SDR has no idea what a "pulse" is. [`frontends/pluto.py`](../sdradar/frontends/pluto.py) builds one:

* **TX:** one PRI of samples (pulse + zeros) goes into a *cyclic* buffer, which the chip repeats forever.
* **RX:** one long burst of `n_pulses + 2` PRIs.
* **Alignment:** TX and RX start at unrelated moments. The transmitter always leaks a little directly into
  the receiver (range ≈ 0 m), so the strongest matched-filter peak marks "time zero", and the burst is cut
  into pulses from there.
* TX and RX share one clock, so the phase from pulse to pulse is stable. That is all Doppler needs.

Start with a **cable and a 30–40 dB attenuator** between TX and RX, never antennas first. Respect the
transmit limits for your country (the README has the Turkish limits).

## 10. Things to try

| Command | What you learn |
|---|---|
| `python -m sdradar run --live` | the range-Doppler map, live |
| `python -m sdradar run --live -w barker13` then `-w cw_pulse` | waveform → resolution and sidelobes (`cw_pulse` has no compression: 175 m blobs) |
| set `mti: none` in `configs/sim.yaml` | clutter at 0 m/s |
| set `sidelobe_blanking: false`, add a target `{range: 400, velocity: 10, rcs: 500}` | the ghost of section 6 |
| `--cfar ca` vs `--cfar os` with a weak target 30 m behind a strong one at the same speed | masking |
| set a target's `velocity: 140` | Doppler aliasing (appears at −118 m/s) |
| `adc_bits: 8` / `adc_bits: 0` and `python -m sdradar budget` | quantisation noise |
| `n_pulses: 256` | finer velocity, +3 dB, slower update |
| `python -m sdradar record -n 10 -o rec.npz`, then `run -f replay -i rec.npz --cfar os` | process the same data again with different settings |

## Glossary

| Term | Meaning |
|---|---|
| **ADC** | analog-to-digital converter; its number of bits sets how weak a signal can be next to a strong one |
| **Aliasing** | a value outside the measurable span wraps around and appears somewhere wrong |
| **CFAR** | detector whose threshold follows the local noise level, so the false alarm rate stays constant |
| **Clutter** | echoes from things you do not care about (ground, buildings, rain) |
| **CPI** | coherent processing interval: the group of pulses processed together (128 × 100 µs = 12.8 ms) |
| **dB** | 10·log10 of a power ratio. +3 dB = ×2, +10 dB = ×10, +20 dB = ×100 |
| **Doppler** | frequency shift caused by motion, `2v/λ` |
| **I/Q** | complex samples that keep both amplitude and phase |
| **LFM / chirp** | pulse whose frequency sweeps linearly |
| **Matched filter** | correlation with the transmitted pulse: the best filter for finding a known shape in noise |
| **MTI** | moving target indication: removes stationary echoes |
| **Pfa** | probability of false alarm per cell |
| **PRI / PRF** | time between pulses / pulses per second |
| **PSLR** | peak sidelobe level: the highest sidelobe relative to the main peak |
| **Range bin** | one sample in range, `c/(2·fs)` = 6 m here |
| **RCS (σ)** | radar cross section: how strongly an object reflects, in m² |
| **Resolution** | smallest separation at which two targets are seen as two (7.5 m, 2 m/s here) |
| **SNR** | signal-to-noise ratio |
| **Sidelobe** | energy that a filter leaks next to the main peak |
