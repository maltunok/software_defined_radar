"""Hardware layer. Every frontend returns the same data cube, so processing never knows what produced it."""
from .base import Frontend
from .simulator import SimulatorFrontend
from .replay import ReplayFrontend
from .pluto import PlutoFrontend


def make_frontend(spec):
    spec = dict(spec or {"type": "sim"})
    kind = spec.pop("type", "sim")
    cls = {"sim": SimulatorFrontend, "pluto": PlutoFrontend, "replay": ReplayFrontend}.get(kind)
    if cls is None:
        raise ValueError(f"Unknown frontend '{kind}' (sim | pluto | replay)")
    return cls(**spec)
