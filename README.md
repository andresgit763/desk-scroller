# Desk Scroller

Two quick taps on the desk go back one item. A short swipe goes forward. A long drag keeps scrolling. Can you tell those gestures apart from the sound alone?

![The demo signal shows two sharp taps 320 milliseconds apart, a short swipe and a longer drag.](gestures.svg)

This is the gesture detector from a desktop scrolling experiment. The demo generates the sound waves in memory and prints the actions it recognizes. It never opens a microphone, plays audio or controls your computer.

## Try it

Use Python 3.10 or later. These commands install NumPy in a virtual environment and run the demo on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The example uses a fixed random seed.

```text
Onset    Gesture       Crest    Sustain    Scroll intent
 0.50s   tap          19.4 dB     19%      none
 0.82s   double tap   19.2 dB     19%      previous
 1.49s   swipe        15.1 dB     86%      next
 2.43s   drag         16.6 dB     96%      scroll
```

The first tap has a sharp peak and fades quickly. **Crest** measures how far the peak rises above the root mean square level of the event. **Sustain** measures how much of the event stays within 12 dB of its loudest short window. The swipe stays loud for most of the event.

Try changing `s.room(0.25)` in [demo.py](demo.py) to `s.room(0.6)`. The two taps now fall outside the 450 ms pairing window, so neither asks to scroll.

## How detection works

1. [The detector](desk_scroller.py) splits 48 kHz mono samples into 16 ms frames. It uses the first eight frames to estimate the background level.
2. A rise of 15 dB starts an event. The detector keeps up to 48 ms of preceding audio to capture the start of the sound. Six quiet frames close the event.
3. The classifier checks the duration, attack, crest, sustain and energy in low and high frequencies. A lone tap has no effect. Two taps close together request the previous item. A swipe requests the next item and a sustained drag requests scrolling.

To process a stream, pass successive blocks of mono samples in the range `[-1, 1]` to `Detector.feed()`. Each call returns completed events. Call `finish()` once at the end to flush a partial frame and reset the detector.

## Tests and limits

Run `python -m unittest -v` to check the [synthetic cases](test_desk_scroller.py), including background noise, timing, partial frames and irregular block sizes.

The thresholds are experimental. A keyboard click can resemble a tap, and a different surface can change the sound of a swipe. These tests establish repeatable behavior on generated signals. Real-world accuracy is unmeasured.

The design draws on the surface interaction work in *Scratch Input* and *Knocker*, acoustic feature ideas from *PrintListener*, and the sound detection approach in *parrot.py*.
