import dataclasses
import numpy as np
import pytest

from sdradar import RadarConfig, make_pulse, Processor, Tracker, WAVEFORMS, load_config
from sdradar.config import C
from sdradar.frontends import SimulatorFrontend, PlutoFrontend, ReplayFrontend
from sdradar.frontends.replay import save_recording
from sdradar.waveforms import properties

CFG = RadarConfig()


def run_sim(cfg=CFG, n=1, **kw):
    pulse = make_pulse(cfg)
    fe, proc = SimulatorFrontend(**kw), Processor(cfg, pulse)
    fe.configure(cfg, pulse)
    out = []
    for _ in range(n):
        cube = fe.capture()
        out.append((proc.process(cube)[1], fe.truth(fe.last_timestamp)))
    return out


def matched(dets, truth, cfg=CFG):
    return [any(abs(d.range - r) < cfg.range_resolution and abs(d.velocity - v) < cfg.velocity_resolution
                for d in dets) for _, r, v in truth]


@pytest.mark.parametrize("name", [w for w in WAVEFORMS if w != "phase_code"])
def test_waveform_shape_and_energy(name):
    p = make_pulse(dataclasses.replace(CFG, waveform=name))
    assert len(p) == CFG.n_pulse_samples
    assert np.isclose(np.mean(np.abs(p) ** 2), 1)


def test_lfm_sidelobes_and_resolution():
    width, pslr = properties(make_pulse(CFG), CFG.fs)
    assert -14.5 < pslr < -12          # classic -13.3 dB of an unweighted LFM
    assert width < 1.5 * CFG.range_resolution


def test_custom_phase_code():
    cfg = dataclasses.replace(CFG, waveform="phase_code", code=[0, 0, 0, 180, 180, 0, 180])  # Barker-7
    _, pslr = properties(make_pulse(cfg), cfg.fs)
    assert pslr < -15


def test_config_validation():
    with pytest.raises(ValueError):
        RadarConfig(max_range=20000).validate()


@pytest.mark.parametrize("wf", ["lfm", "p4", "frank16"])
def test_sim_detects_all_targets_without_false_alarms(wf):
    cfg = dataclasses.replace(CFG, waveform=wf)
    (dets, truth), = run_sim(cfg)
    assert all(matched(dets, truth, cfg)), (wf, dets)
    assert len(dets) == len(truth), dets


def test_mti_off_shows_clutter_at_zero_doppler():
    cfg = dataclasses.replace(CFG, mti="none")
    (dets, _), = run_sim(cfg)
    assert any(abs(d.velocity) < 1 and abs(d.range - 450) < 8 for d in dets)


def test_8bit_adc_fails_12bit_works():
    (d8, truth), = run_sim(adc_bits=8)
    (d12, _), = run_sim(adc_bits=12)
    assert sum(matched(d8, truth)) < sum(matched(d12, truth)) == 4


def test_tracker_confirms_moving_targets():
    tr = Tracker(range_gate=22.5, velocity_gate=6)
    pulse = make_pulse(CFG)
    fe, proc = SimulatorFrontend(cpi_interval=0.5), Processor(CFG, pulse)
    fe.configure(CFG, pulse)
    for _ in range(8):
        cube = fe.capture()
        tracks = tr.update(proc.process(cube)[1], fe.last_timestamp)
    truth = fe.truth(fe.last_timestamp)
    assert len(tracks) == 4
    for _, r, v in truth:
        best = min(tracks, key=lambda t: abs(t.range - r))
        assert abs(best.range - r) < 5 and abs(best.velocity - v) < 1


class FakePluto:
    """Mimics pyadi-iio: cyclic TX buffer, RX bursts that start at an arbitrary point of the TX cycle."""
    def __init__(self, delay_samples, doppler_hz, seed=1):
        self.d, self.fd, self.rng = delay_samples, doppler_hz, np.random.default_rng(seed)
        self.m = 0

    def tx(self, frame): self.frame = np.asarray(frame)
    def tx_destroy_buffer(self): pass
    def rx_destroy_buffer(self): pass

    def rx(self):
        P, L = len(self.frame), self.rx_buffer_size
        blocks = []
        for _ in range(L // P + 2):
            echo = np.roll(self.frame, self.d) * 0.02 * np.exp(2j * np.pi * self.fd * self.m / self.sample_rate * P)
            blocks.append(0.5 * self.frame + echo); self.m += 1
        x = np.concatenate(blocks)[self.rng.integers(0, P):][:L] / 2 ** 3
        x = x + 20 * (self.rng.normal(size=L) + 1j * self.rng.normal(size=L))
        return np.round(x.real) + 1j * np.round(x.imag)


def test_pluto_frontend_alignment_with_fake_device():
    cfg, fe_spec = load_config("configs/pluto.yaml")
    pulse = make_pulse(cfg)
    R, v = 150.0, 10.0
    delay = int(round(2 * R / C * cfg.fs))
    fe = PlutoFrontend(sdr=FakePluto(delay, 2 * v / cfg.lam))
    fe.configure(cfg, pulse)
    proc = Processor(cfg, pulse)
    for _ in range(3):                                # different random RX start every time
        dets = proc.process(fe.capture())[1]
        assert any(abs(d.range - delay * cfg.range_bin) < 2 and abs(d.velocity - v) < cfg.velocity_resolution / 2 for d in dets), dets
    fe.close()


def test_pluto_rejects_out_of_band():
    cfg = dataclasses.replace(load_config("configs/pluto.yaml")[0], fc=5.8e9)
    with pytest.raises(ValueError):
        PlutoFrontend(sdr=FakePluto(0, 0)).configure(cfg, make_pulse(cfg))


def test_record_replay_roundtrip(tmp_path):
    pulse = make_pulse(CFG)
    fe = SimulatorFrontend(); fe.configure(CFG, pulse)
    cubes = [fe.capture() for _ in range(2)]
    path = tmp_path / "rec.npz"
    save_recording(path, dataclasses.asdict(CFG), cubes, [0.0, 0.2])
    rp = ReplayFrontend(path); rp.configure(CFG, pulse)
    proc = Processor(CFG, pulse)
    a, b = proc.process(cubes[0])[1], proc.process(rp.capture())[1]
    assert [round(d.range, 1) for d in a] == [round(d.range, 1) for d in b]


# ---- CFAR variants, Doppler wrap, link budget, replay config ----

@pytest.mark.parametrize("kind", ["ca", "go", "os"])
def test_cfar_false_alarm_rate_matches_pfa(kind):
    """On pure noise (exponential power) every CFAR type must hit the requested false-alarm rate."""
    cfg = dataclasses.replace(CFG, cfar=kind, pfa=1e-3)
    proc, rng = Processor(cfg, make_pulse(cfg)), np.random.default_rng(0)
    rate = np.mean([proc.cfar(rng.exponential(size=(cfg.n_pulses, cfg.n_range_gates))).mean() for _ in range(10)])
    assert 0.7e-3 < rate < 1.4e-3, rate


def test_sidelobe_blanking_removes_ghost_of_strong_target():
    big = [{"name": "big", "range": 400, "velocity": 10, "rcs": 500}]
    for blank, expected in [(False, 2), (True, 1)]:     # without blanking: a ghost ~150 m in front
        cfg = dataclasses.replace(CFG, sidelobe_blanking=blank)
        (dets, _), = run_sim(cfg, targets=big, clutter=[])
        assert len(dets) == expected, (blank, dets)


def test_os_cfar_sees_weak_target_next_to_strong_one_and_blanking_keeps_it():
    """A real target ~22 dB weaker, 30 m behind, same speed. CA-CFAR averages the strong target into its
    noise estimate and misses it (masking); OS-CFAR ignores the few strong training cells and finds it.
    It is far above the strong target's sidelobes, so sidelobe blanking must keep it."""
    tg = [{"name": "big", "range": 400, "velocity": 10, "rcs": 500},
          {"name": "small", "range": 430, "velocity": 10, "rcs": 5}]
    found = {}
    for kind in ["ca", "os"]:
        (dets, truth), = run_sim(dataclasses.replace(CFG, cfar=kind), targets=tg, clutter=[])
        found[kind] = matched(dets, truth)
    assert found == {"ca": [True, False], "os": [True, True]}, found


@pytest.mark.parametrize("v", [127.0, 128.5, 129.0])
def test_target_at_doppler_edge_is_one_detection(v):
    (dets, _), = run_sim(targets=[{"name": "fast", "range": 300, "velocity": v, "rcs": 10}], clutter=[])
    assert len(dets) == 1, dets
    assert abs(dets[0].velocity - v) < CFG.velocity_resolution
    assert abs(dets[0].velocity) <= CFG.max_velocity


def test_config_rejects_unknown_names():
    for bad in [dict(mti="meen"), dict(cfar="xx"), dict(window="kaiser"), dict(pfa=2.0)]:
        with pytest.raises(ValueError):
            dataclasses.replace(CFG, **bad).validate()


def test_link_budget_matches_simulator_without_adc():
    from sdradar.budget import link_budget
    fe = SimulatorFrontend(adc_bits=0)
    rows = link_budget(CFG, fe.tx_power, 10 * np.log10(fe.G), 10 * np.log10(fe.F), fe.targets)
    (dets, truth), = run_sim(adc_bits=0)
    for b, (_, r, v) in zip(rows, truth):
        d = min(dets, key=lambda d: abs(d.range - r) + abs(d.velocity - v))
        measured = d.snr_db - 10 * np.log10(1 / np.log(2))      # median -> mean noise reference
        assert -3.5 < measured - b.snr_db < 1.0, (b.name, measured, b.snr_db)


def test_replay_takes_acquisition_settings_from_recording(tmp_path):
    from sdradar.config import recording_config
    path = tmp_path / "rec.npz"
    save_recording(path, dataclasses.asdict(CFG), [np.zeros((CFG.n_pulses, CFG.n_window), complex)], [0.0])
    other = load_config("configs/pluto.yaml")[0]
    cfg = recording_config(path, other)
    assert (cfg.fc, cfg.n_pulses, cfg.pri) == (CFG.fc, CFG.n_pulses, CFG.pri)    # from the recording
    assert (cfg.pfa, cfg.min_range) == (other.pfa, other.min_range)           # processing from the YAML


def test_track_history_is_bounded():
    tr = Tracker()
    from sdradar import Detection
    for k in range(500):
        tr.update([Detection(100.0, 0.0, 20.0)], k * 0.1)
    assert len(tr.tracks) == 1 and len(tr.tracks[0].history) == 200
