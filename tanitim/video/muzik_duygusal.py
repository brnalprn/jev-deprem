"""Original score for the emotional cut: synthesised here, no samples, no third-party music.

The violin is a synthesised bowed-string model (vibrato, a violin-like spectrum, slow bow attack, a little echo). It is not
a recording of a real violin.

    python tanitim/video/muzik_duygusal.py
        -> muzik_duygusal.wav (172 s, stereo) and events.js (the flash and boom times that index_duygusal.html also uses)
"""
import json
import wave
from pathlib import Path

import numpy as np

SR = 44100
DUR = 172.0
N = int(SR * DUR)
L = np.zeros(N)
R = np.zeros(N)
rng = np.random.default_rng(2204)
HERE = Path(__file__).resolve().parent
OUT = HERE / "muzik_duygusal.wav"
EVENTS_JS = HERE / "events.js"

# (second, kind, strength). The picture flashes at each one; 'boom' also shakes the frame and fires a low boom here.
EVENTS = [(10.0, "flash", 0.35), (12.6, "flash", 0.3), (15.8, "flash", 0.3), (19.4, "flash", 0.3), (22.6, "flash", 0.35),
          (25.0, "flash", 0.6), (42.0, "flash", 0.5), (52.0, "flash", 0.8),
          (73.0, "boom", 1.0), (79.0, "boom", 0.8), (90.0, "boom", 0.9), (100.0, "boom", 0.9),
          (124.0, "flash", 0.6), (131.0, "boom", 1.0), (148.0, "flash", 0.5),
          (160.0, "boom", 1.0), (166.0, "flash", 0.4)]


def add(sig, start, pan=0.0):
    i = int(start * SR)
    if i < 0 or i >= N:
        return
    n = min(len(sig), N - i)
    gl, gr = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    L[i:i + n] += sig[:n] * gl
    R[i:i + n] += sig[:n] * gr


def pad(freqs, start, dur, amp=0.10, att=2.0, rel=3.0, pan=0.0):
    """A slow string-like chord: detuned sine pairs with a few overtones."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.minimum(1, t / att) * np.minimum(1, np.maximum(0, dur - t) / rel)
    s = np.zeros(n)
    for f in freqs:
        for det in (-0.0018, 0.0018):
            ff = f * (1 + det)
            s += np.sin(2 * np.pi * ff * t) + 0.30 * np.sin(4 * np.pi * ff * t) + 0.10 * np.sin(6 * np.pi * ff * t)
    add(s * env * amp / (2 * len(freqs)), start, pan)


def violin(f, start, dur, amp=0.1, pan=0.0):
    """Bowed-string tone: vibrato that comes in after the bow has settled, a spectrum with a body bump near the 3rd
    partial, a little bow noise, a slow attack, and two soft echoes."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    ramp = np.clip((t - 0.35) / 0.9, 0, 1)
    lfo = np.sin(2 * np.pi * 5.4 * t + rng.uniform(0, 2 * np.pi))
    phase = 2 * np.pi * np.cumsum(f * (1 + 0.006 * ramp * lfo)) / SR
    s = np.zeros(n)
    for k in range(1, 12):
        if k * f > 7000:
            break
        s += (1.0 / k) * (1 + 0.9 * np.exp(-((k - 3.2) / 1.3) ** 2)) * np.sin(k * phase)
    s /= np.max(np.abs(s)) + 1e-9
    bow = np.convolve(rng.standard_normal(n) * 0.02, np.ones(12) / 12, mode="same")
    att = np.clip(t / 0.16, 0, 1)
    rel = np.clip((dur - t) / 0.3, 0, 1)
    sig = (s + bow) * att * rel * amp
    add(sig, start, pan)
    add(sig * 0.30, start + 0.11, pan)
    add(sig * 0.14, start + 0.23, -pan)


def thump(start, amp=0.2):
    """A low falling thud, slow enough to read as a heartbeat."""
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    f = 40 + 62 * np.exp(-14 * t)
    add(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-9 * t) * amp, start)


def kick(start, amp=0.22):
    n = int(0.4 * SR)
    t = np.arange(n) / SR
    f = 45 + 80 * np.exp(-22 * t)
    add(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-7 * t) * amp, start)


def boom(start, amp=0.4):
    n = int(2.2 * SR)
    t = np.arange(n) / SR
    f = 26 + 95 * np.exp(-5 * t)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-2.0 * t)
    s += 0.22 * rng.standard_normal(n) * np.exp(-8 * t)
    add(s * amp, start)


def hit(start, amp=0.07):
    """A short noise crash for the flashes."""
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    s = rng.standard_normal(n) * np.exp(-9 * t) * 0.7 + 0.3 * np.sin(2 * np.pi * 1400 * t) * np.exp(-12 * t)
    add(s * amp, start, pan=float(rng.uniform(-0.6, 0.6)))


def whoosh(start, dur=1.8, amp=0.05):
    n = int(dur * SR)
    x = rng.standard_normal(n)
    a = np.linspace(0.55, 0.985, n)
    y = np.empty(n)
    acc = 0.0
    for i in range(n):
        acc = a[i] * acc + (1 - a[i]) * x[i]
        y[i] = acc
    y /= np.max(np.abs(y)) + 1e-9
    add(y * np.sin(np.pi * np.linspace(0, 1, n)) ** 2 * amp, start, pan=float(rng.uniform(-0.5, 0.5)))


# 0-10 title: A minor, the violin enters at 2 s
pad([110.0, 130.81, 164.81], 0, 25.5, amp=0.10, att=2.5, rel=3.5)
VIOLIN = [
    (2.0, [(659.25, 3.0), (587.33, 1.5), (523.25, 2.0), (493.88, 2.0), (440.0, 4.0)], 0.11),
    (14.5, [(440.0, 1.5), (523.25, 1.5), (659.25, 2.5), (783.99, 4.0)], 0.11),
    (25.5, [(329.63, 2.5), (293.66, 2.0), (329.63, 2.0), (261.63, 3.0), (246.94, 2.5), (220.0, 4.0)], 0.10),
    (42.5, [(293.66, 2.0), (349.23, 2.0), (440.0, 6.0)], 0.09),
    (100.5, [(349.23, 2.5), (440.0, 2.5), (523.25, 3.0), (440.0, 2.0), (392.0, 2.0), (349.23, 5.0)], 0.12),
    (124.5, [(880.0, 4.0), (783.99, 3.0), (659.25, 4.0), (587.33, 4.0)], 0.10),
    (139.5, [(523.25, 4.0), (440.0, 6.0)], 0.10),
    (153.5, [(440.0, 2.0), (523.25, 2.0), (659.25, 3.0)], 0.11),
    (161.0, [(659.25, 3.0), (880.0, 6.0)], 0.12),
]
for start, notes, amp in VIOLIN:
    t_ = start
    for f_, d_ in notes:
        violin(f_, t_, d_, amp, pan=0.15 * np.sin(t_))
        t_ += d_

# 10-25 the numbers: a slow heartbeat under the figures
for k in range(int(15 / 0.92)):
    thump(10 + k * 0.92, amp=0.14)

# 25-42 the messages: F major
pad([87.31, 110.0, 130.81], 25.5, 17.0, amp=0.08, att=2.0, rel=3.5)

# 42-52 the principles: D minor, three thuds
pad([73.42, 146.83, 220.0], 42, 10.5, amp=0.08, att=1.5, rel=3.0)
for t_ in (42.0, 46.0, 49.5):
    thump(t_, amp=0.22)

# 52-73 the model: E minor, a violin figure of eighths that climbs and tightens
pad([82.41, 196.0, 246.94], 52, 21.5, amp=0.08, att=2.0, rel=3.0)
for k, f_ in enumerate(np.tile([329.63, 392.0, 493.88, 659.25], 11)[:41]):
    violin(float(f_), 52.5 + 0.5 * k, 0.5, 0.05)

# 73-100 the numbers, loud: a kick on every beat (120 bpm), chord stabs, a violin arpeggio in eighths
pad([130.81, 164.81, 196.0], 73, 28.0, amp=0.09, att=1.5, rel=3.5)
for t_ in np.arange(73.0, 100.0, 0.5):
    kick(float(t_), amp=0.22)
CHORDS = [[261.63, 329.63, 392.0], [220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 246.94, 293.66]]
for k, t_ in enumerate(np.arange(73.0, 100.0, 2.0)):
    for f_ in CHORDS[k % 4]:
        pad([f_], float(t_), 1.6, amp=0.035, att=0.01, rel=1.2)
for k in range(int((100 - 73) / 0.25)):
    violin([523.25, 659.25, 783.99, 1046.5][k % 4], 73 + 0.25 * k, 0.25, 0.045)

# 100-119 the figure: F major, and the violin melody carries it
pad([87.31, 110.0, 130.81], 100, 19.0, amp=0.09, att=2.0, rel=2.5)

# 119-124 silence: nothing sounds

# 124-152 the silence radar: low strings, the violin high and long, a heartbeat that is steady and alone
pad([55.0, 82.41, 110.0], 124, 28.0, amp=0.06, att=6.0, rel=5.0)
for t_ in np.arange(131.0, 149.0, 1.0):
    thump(float(t_), amp=0.16)

# 153-160 the feeling: quiet A minor, one line on the violin
pad([110.0, 130.81, 164.81], 153, 8.0, amp=0.05, att=2.0, rel=3.0)

# 160-172 the end card: A major, swelling, resolving
pad([110.0, 164.81, 220.0, 277.18], 160, 12.0, amp=0.10, att=3.0, rel=4.0)

for t_, kind, s in EVENTS:
    if kind == "boom":
        boom(t_, amp=0.42 * s)
    hit(t_, amp=0.07 * s)
for t_ in (10.0, 25.0, 42.0, 52.0, 127.5, 153.0, 160.0):
    whoosh(t_, amp=0.05)

# master: fade in over 1 s, fade out over the last 3 s, peak at -1 dBFS
env = np.ones(N)
fi = int(1.0 * SR)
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
EVENTS_JS.write_text("window.EVENTS = " + json.dumps([[t, k, s] for t, k, s in EVENTS]) + ";\n", encoding="utf-8")
print(OUT.name, DUR, "s; events.js written;", "peak before normalising", round(float(peak), 3))
