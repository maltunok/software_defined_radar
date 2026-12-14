from abc import ABC, abstractmethod


class Frontend(ABC):
    """Contract: configure() once, then capture() returns a CPI as a complex array of shape
    (n_pulses, cfg.n_window), where column 0 is the instant the pulse leaves the transmitter."""

    timestamp = 0.0     # time of the last capture (s)

    @abstractmethod
    def configure(self, cfg, pulse): ...

    @abstractmethod
    def capture(self): ...

    def close(self): pass

    def __enter__(self): return self

    def __exit__(self, *exc): self.close()
