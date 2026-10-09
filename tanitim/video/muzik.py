"""Original score for the summary video, synthesised here: no samples, no third-party music.

    python tanitim/video/muzik.py      -> tanitim/video/muzik.wav (180 s, stereo, 44.1 kHz)

The cues follow the scene times in index.html (FO_KF and the ch(...) list).
"""
import wave
from pathlib import Path

import numpy as np

SR = 44100
DUR = 180.0
N = int(SR * DUR)
L = np.zeros(N)
R = np.zeros(N)
rng = np.random.default_rng(2204)
OUT = Path(__file__).resolve().parent / "muzik.wav"


def add(sig, start, pan=0.0):
    i = int(start * SR)
    if i < 0 or i >= N:
        return
    n = min(len(sig), N - i)
    gl, gr = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    L[i:i + n] += sig[:n] * gl
    R[i:i + n] += sig[:n] * gr


def pad(freqs, start, dur, amp=0.10, att=2.0, rel=3.0, pan=0.0):
    """A slow chord: detuned sine pairs with a few overtones, soft attack and release."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.minimum(1, t / att) * np.minimum(1, np.maximum(0, dur - t) / rel)
    s = np.zeros(n)
    for f in freqs:
        for det in (-0.0018, 0.0018):
            ff = f * (1 + det)
            s += np.sin(2 * np.pi * ff * t) + 0.30 * np.sin(4 * np.pi * ff * t) + 0.10 * np.sin(6 * np.pi * ff * t)
    add(s * env * amp / (2 * len(freqs)), start, pan)


def bell(f, start, amp=0.05, dec=2.6, pan=0.0):
    n = int(dec * 3.5 * SR)
    t = np.arange(n) / SR
    s = (np.sin(2 * np.pi * f * t)
         + 0.45 * np.exp(-2.0 * t) * np.sin(2 * np.pi * 2.76 * f * t)
         + 0.18 * np.exp(-4.0 * t) * np.sin(2 * np.pi * 5.4 * f * t))
    add(s * np.exp(-t / dec) * amp, start, pan)


def pluck(f, start, amp=0.07, dec=1.5, pan=0.0):
    n = int(dec * 4 * SR)
    t = np.arange(n) / SR
    s = (np.sin(2 * np.pi * f * t)
         + 0.35 * np.exp(-6 * t) * np.sin(4 * np.pi * f * t)
         + 0.12 * np.exp(-10 * t) * np.sin(6 * np.pi * f * t))
    add(s * np.exp(-t / dec) * np.minimum(1, t / 0.004) * amp, start, pan)


def thump(start, amp=0.2):
    """A low falling thud, slow enough to read as a heartbeat."""
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    f = 40 + 62 * np.exp(-14 * t)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-9 * t)
    add(s * amp, start)


def tick(start, amp=0.03, pan=0.0):
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    s = (0.6 * np.sin(2 * np.pi * 2100 * t) + 0.4 * rng.standard_normal(n)) * np.exp(-140 * t)
    add(s * amp, start, pan)


def whoosh(start, dur=1.8, amp=0.05):
    """Filtered noise that gets darker as it passes, used at scene changes."""
    n = int(dur * SR)
    x = rng.standard_normal(n)
    a = np.linspace(0.55, 0.985, n)
    y = np.empty(n)
    acc = 0.0
    for i in range(n):
        acc = a[i] * acc + (1 - a[i]) * x[i]
        y[i] = acc
    y /= np.max(np.abs(y)) + 1e-9
    env = np.sin(np.pi * np.linspace(0, 1, n)) ** 2
    add(y * env * amp, start, pan=float(rng.uniform(-0.5, 0.5)))


# 0-10 title: a low A minor chord, one soft bell
pad([110.0, 130.81, 164.81], 0, 25.5, amp=0.11, att=2.5, rel=3.5)
bell(659.25, 2.5, 0.04)

# 10-25 2023 in numbers: a slow heartbeat and a bell at each figure
for k in range(int(15 / 0.92)):
    thump(10 + k * 0.92, amp=0.14)
for t_, f_ in [(10.0, 880.0), (12.6, 659.25), (15.8, 880.0), (19.4, 783.99), (22.6, 880.0)]:
    bell(f_, t_, 0.04)

# 25-42 the messages and the volunteers: plucked notes over an F major chord
pad([87.31, 110.0, 130.81], 25.5, 17.0, amp=0.09, att=2.0, rel=3.5)
for k, f_ in enumerate([220.0, 261.63, 329.63, 440.0, 329.63, 261.63, 220.0, 261.63, 329.63, 261.63]):
    pluck(f_, 26 + 1.5 * k, 0.07)

# 42-52 three principles: a D minor chord and three low thuds
pad([73.42, 146.83, 220.0], 42, 10.5, amp=0.09, att=1.5, rel=3.0)
for t_ in (42.0, 46.0, 49.5):
    thump(t_, amp=0.22)

# 52-73 one message through the model: an E minor chord with a steady pulse
pad([82.41, 196.0, 246.94], 52, 21.5, amp=0.09, att=2.0, rel=3.0)
for k in range(int((73 - 52.5) / 0.25)):
    tick(52.5 + 0.25 * k, amp=0.05 if k % 4 == 0 else 0.028)

# 73-100 the numbers: a C major chord, then a rising arpeggio
pad([130.81, 164.81, 196.0], 73, 28.0, amp=0.10, att=1.5, rel=3.5)
arp = [523.25, 659.25, 783.99, 1046.5, 783.99, 659.25]
for k in range(int((90 - 79.5) / 0.25)):
    pluck(arp[k % len(arp)], 79.5 + 0.25 * k, 0.035, dec=1.2)
bell(659.25, 90.0, 0.04)

# 100-119 the learning loop: F major, two bells
pad([87.31, 110.0, 130.81], 100, 19.0, amp=0.09, att=2.0, rel=2.5)
bell(523.25, 106.0, 0.035)
bell(440.0, 113.0, 0.035)

# 119-124 silence: nothing at all, the message that some never call
# 124-153 the silence radar: a low A chord that fades in, sparse bells
pad([55.0, 82.41, 110.0], 124, 28.0, amp=0.06, att=6.0, rel=5.0)
for t_, f_ in [(128.0, 440.0), (134.0, 659.25), (141.0, 523.25), (148.0, 440.0)]:
    bell(f_, t_, 0.06)

# 153-166 the limits: a D minor chord, one bell
pad([73.42, 146.83, 174.61], 153, 13.0, amp=0.07, att=2.0, rel=4.0)
bell(587.33, 157.0, 0.04)

# 166-180 end card: an A major chord that resolves
pad([110.0, 164.81, 220.0, 277.18], 166, 14.0, amp=0.10, att=3.5, rel=4.0)
bell(880.0, 167.0, 0.05)
bell(659.25, 172.0, 0.05)

for t_ in (10.0, 25.0, 42.0, 52.0, 73.0, 100.0, 127.5, 153.0, 166.0):
    whoosh(t_, amp=0.05)

# master: fade in over 1.5 s, fade out over the last 3 s, peak at -1 dBFS
env = np.ones(N)
fi = int(1.5 * SR)
env[:fi] = np.linspace(0, 1, fi)
fo = int(3.0 * SR)
env[-fo:] *= np.linspace(1, 0, fo)
L *= env
R *= env
peak = max(np.max(np.abs(L)), np.max(np.abs(R)))
L *= 0.89 / peak
R *= 0.89 / peak

pcm = (np.clip(np.stack([L, R], axis=1), -1, 1) * 32767).astype("<i2")
with wave.open(str(OUT), "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print(OUT.name, DUR, "s, peak before normalising", round(float(peak), 3))
