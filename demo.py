"""Generate a desk gesture sequence entirely in memory."""

import numpy as np

from desk_scroller import RATE, Detector


class Signals:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def room(self, seconds: float, level: float = 0.0003) -> np.ndarray:
        return self.rng.normal(scale=level, size=round(seconds * RATE))

    def tap(self) -> np.ndarray:
        # A low thump with a brief, sharper click at the start.
        t = np.arange(round(0.070 * RATE)) / RATE
        body = np.sin(2 * np.pi * 160 * t) * np.exp(-t / 0.012)
        click = self.rng.standard_normal(len(t)) * np.exp(-t / 0.002)
        wave = body + 0.4 * click
        return 0.5 * wave / np.abs(wave).max()

    def swipe(self, seconds: float = 0.35) -> np.ndarray:
        # Emphasize high frequencies and increase pressure over the stroke.
        n = round(seconds * RATE)
        noise = np.diff(self.rng.standard_normal(n + 1))
        wave = noise * (0.3 + 0.7 * np.hanning(2 * n)[:n])
        return 0.12 * wave / np.abs(wave).max()


def example() -> np.ndarray:
    s = Signals()
    return np.concatenate([
        s.room(0.5), s.tap(), s.room(0.25), s.tap(),
        s.room(0.6), s.swipe(), s.room(0.6), s.swipe(1.3), s.room(0.4),
    ])


if __name__ == "__main__":
    detector = Detector()
    events = detector.feed(example()) + detector.finish()
    print("Onset    Gesture       Crest    Sustain    Scroll intent")
    for e in events:
        print(f"{e.onset / RATE:5.2f}s   {e.gesture:11} {e.crest_db:5.1f} dB"
              f"    {e.sustain:4.0%}      {e.intent}")
