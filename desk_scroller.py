"""Recognize desk gestures in a stream of 48 kHz mono samples."""

from collections import deque
from dataclasses import dataclass

import numpy as np


RATE = 48_000
FRAME = 768  # 16 ms
PAIR_WINDOW = int(0.45 * RATE)


@dataclass(frozen=True)
class Event:
    """The onset is the first frame above threshold, measured from sample zero."""

    onset: int
    gesture: str
    intent: str
    duration_ms: int
    crest_db: float
    sustain: float


def _db(level: float) -> float:
    return float(20 * np.log10(max(level, 1e-10)))


def _classify(samples: np.ndarray) -> tuple[str, float, float]:
    """Summarize the event in 8 ms windows, including the lead-in."""
    envelope = np.sqrt(np.mean(samples.reshape(-1, FRAME // 2) ** 2, axis=1))
    peak = int(envelope.argmax())
    onset = int(np.argmax(envelope > envelope[peak] * 10 ** (-24 / 20)))
    attack_ms = (peak - onset) * 8
    sustain = float(np.mean(envelope > envelope[peak] * 10 ** (-12 / 20)))
    crest_db = _db(np.abs(samples).max()) - _db(np.sqrt(np.mean(samples**2)))
    ms = len(samples) * 1000 // RATE

    power = np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) ** 2
    freq = np.fft.rfftfreq(len(samples), 1 / RATE)
    total = max(power.sum(), 1e-20)
    low = power[freq < 350].sum() / total
    high = power[freq > 4000].sum() / total

    tap = ms <= 140 and attack_ms <= 30 and crest_db >= 11 and high <= 0.5
    swipe = 110 <= ms <= 1200 and sustain >= 0.35
    if tap and (not swipe or low > 0.5):
        gesture = "tap"
    elif 650 <= ms < 2500 and sustain >= 0.4 and crest_db < 20 and (high > 0.15 or low > 0.5):
        gesture = "drag"
    elif swipe:
        gesture = "swipe"
    else:
        gesture = "unknown"
    return gesture, crest_db, sustain


class Detector:
    """Use one instance per stream. Feed 128 ms of background before gestures."""

    def __init__(self) -> None:
        self._pending = np.empty(0)
        self._history: deque[np.ndarray] = deque(maxlen=3)
        self._active: list[np.ndarray] = []
        self._cursor = 0
        self._onset = 0
        self._quiet = 0
        self._floor = -65.0
        self._last_tap: int | None = None

    def feed(self, block: np.ndarray) -> list[Event]:
        """Accept any number of normalized mono samples and return completed events."""
        data = np.asarray(block, dtype=np.float64)
        if data.ndim != 1 or not np.isfinite(data).all() or np.any(np.abs(data) > 1):
            raise ValueError("Expected finite mono samples in the range [-1, 1]")
        data = np.concatenate((self._pending, data))
        stop = len(data) - len(data) % FRAME
        self._pending = data[stop:].copy()
        events = []
        for i in range(0, stop, FRAME):
            # Copy the frame so retained history cannot keep a whole stream alive.
            event = self._step(data[i : i + FRAME].copy())
            self._cursor += FRAME
            if event is not None:
                events.append(event)
        return events

    def finish(self) -> list[Event]:
        """Flush the final partial frame and any open event, then reset."""
        events = []
        if self._pending.size:
            events.extend(self.feed(np.zeros(FRAME - self._pending.size)))
        if self._active:
            events.append(self._close())
        self.__init__()
        return events

    def _step(self, frame: np.ndarray) -> Event | None:
        level = max(-96.0, _db(np.sqrt(np.mean(frame**2))))
        if self._cursor < 8 * FRAME:
            if self._cursor == 0:
                self._floor = level
            self._floor += 0.2 * (level - self._floor)
            self._history.append(frame)
        elif not self._active:
            if level >= self._floor + 15:
                self._onset = self._cursor
                self._active = [*self._history, frame]
                self._history.clear()
            else:
                self._floor += 0.05 * (level - self._floor)
                self._history.append(frame)
        else:
            self._active.append(frame)
            self._quiet = self._quiet + 1 if level < self._floor + 7 else 0
            # Slow adaptation keeps a loud event from raising its own threshold too fast.
            self._floor += 0.004 * max(0, level - self._floor)
            if self._quiet >= 6 or len(self._active) * 16 >= 2500:
                return self._close()
        return None

    def _close(self) -> Event:
        frames = self._active[: len(self._active) - self._quiet]
        self._active = []
        self._quiet = 0
        gesture, crest, sustain = _classify(np.concatenate(frames))
        intent = {"swipe": "next", "drag": "scroll"}.get(gesture, "none")
        if gesture == "tap":
            if self._last_tap is not None and self._onset - self._last_tap <= PAIR_WINDOW:
                gesture, intent = "double tap", "previous"
                self._last_tap = None
            else:
                self._last_tap = self._onset
        else:
            self._last_tap = None
        return Event(self._onset, gesture, intent, len(frames) * 16, crest, sustain)
