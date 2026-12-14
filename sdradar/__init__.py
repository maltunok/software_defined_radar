"""Software-defined pulse-Doppler radar: waveform, hardware and processing are separate, swappable layers."""
from .config import RadarConfig, load_config
from .waveforms import make_pulse, WAVEFORMS, register
from .processing import Processor, Detection
from .tracker import Tracker
from .frontends import make_frontend

__all__ = ["RadarConfig", "load_config", "make_pulse", "WAVEFORMS", "register",
           "Processor", "Detection", "Tracker", "make_frontend"]
