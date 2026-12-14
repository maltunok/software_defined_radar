"""Command line: sdradar run | record | waveforms | budget"""
import argparse
import dataclasses
import sys
import time
import numpy as np

from .config import load_config, recording_config
from .waveforms import WAVEFORMS, make_pulse, properties
from .processing import Processor, WINDOWS, resolve_window
from .tracker import Tracker
from .frontends import make_frontend
from .frontends.replay import save_recording


def _setup(args):
    cfg, fe_spec = load_config(args.config)
    if getattr(args, "waveform", None):
        cfg = dataclasses.replace(cfg, waveform=args.waveform).validate()
    if getattr(args, "cfar", None):
        cfg = dataclasses.replace(cfg, cfar=args.cfar).validate()
    if getattr(args, "frontend", None):
        if args.frontend == "replay" and not args.input:
            sys.exit("--frontend replay needs -i/--input <recording.npz>")
        fe_spec = {"type": args.frontend, **({"path": args.input} if args.input else {})}
    if fe_spec.get("type") == "replay":
        # The recording knows how it was acquired (fc, fs, PRI, waveform...); only processing settings
        # (MTI, CFAR, window...) come from the YAML, so any config can be used to replay any recording.
        cfg = recording_config(fe_spec["path"], cfg)
    pulse = make_pulse(cfg)
    return cfg, fe_spec, pulse


def cmd_run(args):
    cfg, fe_spec, pulse = _setup(args)
    print(cfg.summary())
    proc, tracker = Processor(cfg, pulse), Tracker(range_gate=max(3 * cfg.range_resolution, 10),
                                                   velocity_gate=3 * cfg.velocity_resolution)
    show = args.live or args.gif or args.png
    if show:
        import matplotlib
        if not args.live: matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from .display import RDDisplay
        disp = RDDisplay(proc)
        if args.live: plt.ion(); plt.show()
    frames = []
    with make_frontend(fe_spec) as fe:
        fe.configure(cfg, pulse)
        for n in range(args.cpis):
            try:
                cube = fe.capture()
            except StopIteration:
                break
            t0 = time.perf_counter()
            power, dets = proc.process(cube)
            t_cap = getattr(fe, "last_timestamp", fe.timestamp)
            tracks = tracker.update(dets, t_cap)
            dt = (time.perf_counter() - t0) * 1e3
            print(f"\nCPI {n + 1:3d}  t={t_cap:6.2f}s  processing {dt:5.1f} ms  detections {len(dets)}")
            for tr in tracks:
                print(f"   T{tr.id:<3d} R {tr.range:7.1f} m   v {tr.velocity:+6.1f} m/s   hits {tr.hits}")
            if show:
                truth = fe.truth(t_cap) if hasattr(fe, "truth") else None
                disp.update(power, dets, tracks, f"CPI {n + 1}  |  {cfg.waveform}  |  t = {t_cap:.1f} s", truth)
                if args.live: plt.pause(0.01)
                if args.gif: frames.append(disp.frame())
    if args.png and show:
        disp.fig.savefig(args.png, dpi=110); print(f"\nsaved {args.png}")
    if args.gif and frames:
        from PIL import Image
        ims = [Image.fromarray(f) for f in frames]
        ims[0].save(args.gif, save_all=True, append_images=ims[1:], duration=400, loop=0)
        print(f"saved {args.gif}")


def cmd_record(args):
    cfg, fe_spec, pulse = _setup(args)
    cubes, times = [], []
    with make_frontend(fe_spec) as fe:
        fe.configure(cfg, pulse)
        for n in range(args.cpis):
            cubes.append(fe.capture()); times.append(getattr(fe, "last_timestamp", fe.timestamp))
            print(f"\rrecorded {n + 1}/{args.cpis}", end="")
    save_recording(args.output, dataclasses.asdict(cfg), cubes, times)
    print(f"\nsaved {args.output}  ({len(cubes)} CPIs)")


def cmd_waveforms(args):
    cfg, _, _ = _setup(args)
    print(f"{'waveform':12s} {'-3dB width (m)':>15s} {'PSLR (dB)':>10s} {'PSLR hamming':>13s}  used by 'auto'")
    for name in WAVEFORMS:
        if name == "phase_code" and not cfg.code:
            continue
        c = dataclasses.replace(cfg, waveform=name)
        p = make_pulse(c)
        w, s = properties(p, cfg.fs)
        _, sw = properties(p, cfg.fs, np.hamming(len(p)))
        fmt = lambda x: f"{x:.1f}" if x > -40 else "none"
        print(f"{name:12s} {w:15.1f} {fmt(s):>10s} {fmt(sw):>13s}  {resolve_window(c)}")


def cmd_budget(args):
    """Radar equation per simulated target, next to the SNR the processing chain measures."""
    from .budget import link_budget, required_snr_db
    from .frontends import SimulatorFrontend
    cfg, fe_spec, pulse = _setup(args)
    if fe_spec.get("type", "sim") != "sim":
        sys.exit("budget needs a simulator config (absolute power levels of real hardware are unknown)")
    spec = {k: v for k, v in fe_spec.items() if k != "type"}
    fe = SimulatorFrontend(**spec)
    rows = link_budget(cfg, fe.tx_power, 10 * np.log10(fe.G), 10 * np.log10(fe.F), fe.targets)
    fe.configure(cfg, pulse)
    power, dets = Processor(cfg, pulse).process(fe.capture())
    ln2_db = 10 * np.log10(1 / np.log(2))        # detections report SNR above the *median* noise level
    print(cfg.summary())
    print(f"\nThreshold for Pfa {cfg.pfa:g}: {required_snr_db(cfg.pfa):.1f} dB above mean noise "
          f"(+ about 1-3 dB CFAR loss)\n")
    print(f"{'target':11s} {'R (m)':>7s} {'RCS':>6s} | {'1 sample':>8s} {'+pulse c.':>9s} {'+Doppler':>8s} "
          f"{'+MTI':>5s} = {'predicted':>9s} | {'measured':>8s}")
    for b, (_, r, v) in zip(rows, fe.truth(0.0)):
        m = [d for d in dets if abs(d.range - r) < cfg.range_resolution and abs(d.velocity - v) < cfg.velocity_resolution]
        meas = f"{m[0].snr_db - ln2_db:8.1f}" if m else "  missed"
        print(f"{b.name:11s} {b.range:7.0f} {b.rcs:6.2f} | {b.snr_sample_db:8.1f} {b.pc_gain_db:+9.1f} "
              f"{b.doppler_gain_db:+8.1f} {b.mti_db:+5.1f} = {b.snr_db:9.1f} | {meas}")
    print("\nAll values in dB. 'measured' is lower when the target falls between range or Doppler bins "
          "(straddle loss, up to ~3 dB)\nand when ADC quantisation noise adds to thermal noise "
          "(the strongest echo sets the ADC full scale; try adc_bits: 0).")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sdradar", description="Software-defined pulse-Doppler radar")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("run", cmd_run), ("record", cmd_record), ("waveforms", cmd_waveforms), ("budget", cmd_budget)]:
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("-c", "--config", default="configs/sim.yaml")
        p.add_argument("-w", "--waveform", help=f"override waveform: {', '.join(WAVEFORMS)}")
        p.add_argument("--cfar", choices=["go", "ca", "os"], help="override CFAR detector")
        if name not in ("waveforms", "budget"):
            p.add_argument("-f", "--frontend", choices=["sim", "pluto", "replay"], help="override frontend")
            p.add_argument("-i", "--input", help="recording for --frontend replay")
            p.add_argument("-n", "--cpis", type=int, default=20)
        if name == "run":
            p.add_argument("--live", action="store_true", help="live range-Doppler window")
            p.add_argument("--gif", help="save an animated GIF")
            p.add_argument("--png", help="save the last frame")
        if name == "record":
            p.add_argument("-o", "--output", required=True)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
