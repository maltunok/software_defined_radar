"""Minimal multi-target tracker: nearest-neighbour association + alpha-beta filter, M-of-N style confirmation."""
from collections import deque
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Track:
    id: int
    range: float
    velocity: float
    t: float
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=200))   # (t, range); bounded for long runs


class Tracker:
    def __init__(self, range_gate=15.0, velocity_gate=3.0, alpha=0.5, beta=0.4, confirm_hits=3, max_misses=3):
        self.rg, self.vg, self.alpha, self.beta = range_gate, velocity_gate, alpha, beta
        self.confirm_hits, self.max_misses = confirm_hits, max_misses
        self.tracks, self._next = [], 1

    def update(self, detections, t):
        # predict (positive velocity = approaching = range decreases)
        for tr in self.tracks:
            tr.range -= tr.velocity * (t - tr.t)
            tr.t = t
        # greedy nearest-neighbour association on normalised distance
        pairs = sorted(
            ((abs(d.range - tr.range) / self.rg) ** 2 + ((d.velocity - tr.velocity) / self.vg) ** 2, ti, di)
            for ti, tr in enumerate(self.tracks) for di, d in enumerate(detections)
            if abs(d.range - tr.range) < self.rg and abs(d.velocity - tr.velocity) < self.vg)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d: continue
            used_t.add(ti); used_d.add(di)
            tr, d = self.tracks[ti], detections[di]
            tr.range += self.alpha * (d.range - tr.range)
            tr.velocity += self.beta * (d.velocity - tr.velocity)
            tr.hits += 1; tr.misses = 0
            tr.confirmed |= tr.hits >= self.confirm_hits
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t: tr.misses += 1
        self.tracks = [tr for tr in self.tracks if tr.misses < (self.max_misses if tr.confirmed else 2)]
        for di, d in enumerate(detections):
            if di not in used_d:
                self.tracks.append(Track(self._next, d.range, d.velocity, t)); self._next += 1
        for tr in self.tracks:
            tr.history.append((t, tr.range))
        return [tr for tr in self.tracks if tr.confirmed]
