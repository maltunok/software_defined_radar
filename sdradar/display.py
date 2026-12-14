"""Range-Doppler display with detections, tracks and (for the simulator) ground truth."""
import numpy as np
import matplotlib.pyplot as plt


class RDDisplay:
    def __init__(self, proc, vlim=None, dynamic_db=40):
        cfg = proc.cfg
        self.proc = proc
        self.fig, self.ax = plt.subplots(figsize=(10, 5.5))
        r, v = proc.ranges, proc.velocities
        self.im = self.ax.imshow(np.zeros((len(v), len(r))), aspect="auto", origin="lower",
                                 extent=[r[0], r[-1], v[0], v[-1]], vmin=0, vmax=dynamic_db, cmap="viridis")
        vl = vlim or min(cfg.max_velocity, 50)
        self.ax.set_ylim(-vl, vl)
        self.ax.set_xlabel("range (m)"); self.ax.set_ylabel("velocity (m/s, + approaching)")
        self.fig.colorbar(self.im, ax=self.ax, label="dB above median")
        self.dets, = self.ax.plot([], [], "o", mfc="none", mec="white", ms=12, mew=1.5, label="detection")
        self.truth, = self.ax.plot([], [], "x", color="red", ms=8, mew=2, label="truth (sim)")
        self.labels = []
        self.ax.legend(loc="upper right", fontsize=8)

    def update(self, power, detections, tracks, title="", truth=None):
        db = 10 * np.log10(power + 1e-30)
        self.im.set_data(db - np.median(db))
        self.dets.set_data([d.range for d in detections], [d.velocity for d in detections])
        if truth:
            self.truth.set_data([t[1] for t in truth], [t[2] for t in truth])
        for lb in self.labels: lb.remove()
        self.labels = [self.ax.annotate(f"T{tr.id}", (tr.range, tr.velocity), xytext=(8, 8),
                                        textcoords="offset points", color="white", fontsize=9, weight="bold")
                       for tr in tracks]
        self.ax.set_title(title)
        self.fig.canvas.draw()

    def frame(self):
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        return buf[..., :3].copy()
