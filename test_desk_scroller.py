import unittest

import numpy as np

from demo import Signals, example
from desk_scroller import FRAME, RATE, Detector


def recognize(*parts):
    detector = Detector()
    events = []
    for part in parts:
        events.extend(detector.feed(part))
    return events + detector.finish()


class DeskGestureTests(unittest.TestCase):
    def setUp(self):
        self.s = Signals()

    def test_demo(self):
        events = recognize(example())
        self.assertEqual([(e.gesture, e.intent) for e in events], [
            ("tap", "none"), ("double tap", "previous"),
            ("swipe", "next"), ("drag", "scroll"),
        ])
        self.assertLess(events[0].sustain, events[2].sustain)
        self.assertGreater(events[0].crest_db, events[2].crest_db)

    def test_sensor_block_boundaries_do_not_change_results(self):
        signal = example()
        blocks = [signal[i : i + 503] for i in range(0, len(signal), 503)]
        self.assertEqual(recognize(*blocks), recognize(signal))

    def test_taps_too_far_apart(self):
        s = self.s
        events = recognize(s.room(0.5), s.tap(), s.room(0.5), s.tap(), s.room(0.2))
        self.assertEqual([e.intent for e in events], ["none", "none"])

    def test_three_taps_form_only_one_pair(self):
        s = self.s
        events = recognize(s.room(0.5), s.tap(), s.room(0.2), s.tap(), s.room(0.2), s.tap())
        self.assertEqual([e.intent for e in events], ["none", "previous", "none"])

    def test_swipe_clears_pending_tap(self):
        s = self.s
        events = recognize(s.room(0.5), s.tap(), s.room(0.14), s.swipe(0.1),
                           s.room(0.11), s.tap(), s.room(0.2))
        self.assertLess(events[-1].onset - events[0].onset, RATE * 0.45)
        self.assertEqual([e.intent for e in events], ["none", "next", "none"])

    def test_room_noise_and_silence(self):
        for level in (0, 0.0003, 0.01):
            with self.subTest(level=level):
                self.assertEqual(recognize(self.s.room(2, level)), [])

    def test_detection_with_different_noise_floors(self):
        for level in (0.0003, 0.003):
            with self.subTest(level=level):
                s = self.s
                events = recognize(s.room(0.6, level), s.tap(), s.room(0.4, level))
                self.assertEqual([e.gesture for e in events], ["tap"])

    def test_finish_flushes_and_resets_the_stream(self):
        detector = Detector()
        for _ in range(2):
            self.assertEqual(detector.feed(self.s.room(0.5)), [])
            self.assertEqual(detector.feed(self.s.tap()), [])
            event, = detector.finish()
            self.assertEqual(event.gesture, "tap")
            self.assertLess(abs(event.onset - RATE * 0.5), FRAME)
            self.assertEqual(detector.finish(), [])

    def test_invalid_samples(self):
        for samples in (np.zeros((2, 2)), [np.nan], [np.inf], [-1.1]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                Detector().feed(samples)


if __name__ == "__main__":
    unittest.main()
