"""Play back CPIs recorded with `sdradar record`, e.g. to process Pluto data offline in Jupyter."""
import numpy as np
from .base import Frontend


class ReplayFrontend(Frontend):
    def __init__(self, path, loop=False):
        d = np.load(path, allow_pickle=False)
        self.cubes, self.times, self.loop, self.i = d["cubes"], d["timestamps"], loop, 0

    def configure(self, cfg, pulse):
        if self.cubes.shape[1:] != (cfg.n_pulses, cfg.n_window):
            raise ValueError(f"Recording shape {self.cubes.shape[1:]} does not match config "
                             f"({cfg.n_pulses}, {cfg.n_window}); use the config it was recorded with")

    def capture(self):
        if self.i >= len(self.cubes):
            if not self.loop:
                raise StopIteration("end of recording")
            self.i = 0
        cube, self.timestamp = self.cubes[self.i], float(self.times[self.i])
        self.i += 1
        return cube


def save_recording(path, cfg_dict, cubes, timestamps):
    import json
    np.savez_compressed(path, cubes=np.asarray(cubes, np.complex64), timestamps=np.asarray(timestamps),
                        config=np.array(json.dumps(cfg_dict)))
