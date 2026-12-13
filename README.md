# Desk Scroller

I built Desk Scroller to scroll by sliding a finger across my desk. It uses sound to tell a double tap (`previous`) from a short swipe (`next`) or a long drag (`scroll`).

![Two taps 320 ms apart, followed by a 350 ms swipe and a 1.3 s drag](gestures.svg)

## Demo

[demo.py](demo.py) generates the waveform above and prints the detected gestures. It uses Python 3.10+ and NumPy.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 demo.py
```

```text
Onset    Gesture       Crest    Sustain    Scroll intent
 0.50s   tap          19.4 dB     19%      none
 0.82s   double tap   19.2 dB     19%      previous
 1.49s   swipe        15.1 dB     86%      next
 2.43s   drag         16.6 dB     96%      scroll
```

The taps land 320 ms apart, inside the 450 ms window for a double tap. Changing the gap in `demo.py` from `s.room(0.25)` to `s.room(0.6)` gives two single taps.

## Detection

The [detector](desk_scroller.py) tracks background noise in 16 ms frames. When the signal rises 15 dB above that level, the detector starts an event and includes the previous 48 ms to catch the start of a tap.

A tap peaks sharply and dies away. A swipe stays loud for most of the stroke. The **crest factor** is the ratio of peak amplitude to RMS amplitude, in dB. **Sustain** is the fraction of 8 ms windows within 12 dB of the loudest one. The classifier also uses duration, attack time and the energy below 350 Hz and above 4 kHz.

`Detector.feed()` takes blocks of 48 kHz mono samples in `[-1, 1]` and returns completed events. Start with 128 ms of room noise. Call `finish()` to flush the last event and reset the detector.

Run the [tests](test_desk_scroller.py) with `python3 -m unittest -v`.

## References

The design draws on *Scratch Input* and *Knocker*. I used *PrintListener* and *parrot.py* as references for sound detection.
