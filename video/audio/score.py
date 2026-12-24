"""Make assets/music.wav and assets/sfx.wav, and level the voice. All sound is generated here."""
import json, pathlib
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve

here = pathlib.Path(__file__).parent
assets = here.parent / "assets"
T = json.loads((here / "timing.json").read_text())
SR, N = 48000, int(T["total"] * 48000)
rng = np.random.default_rng(7)
db = lambda x: 10 ** (x / 20)
hz = lambda m: 440 * 2 ** ((m - 69) / 12)

def filt(x, kind, f, order=2):
    return sosfilt(butter(order, f, kind, fs=SR, output="sos"), x, axis=0)

def add(buf, t, x, gain=1.0, pan=0.0):
    i = int(round(t * SR)); x = x[: max(0, N - i)]
    buf[i:i + len(x), 0] += x * gain * np.cos((pan + 1) * np.pi / 4) * 1.414
    buf[i:i + len(x), 1] += x * gain * np.sin((pan + 1) * np.pi / 4) * 1.414

def env(n, a, r):
    e = np.ones(n); a, r = int(a * SR), int(r * SR)
    e[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2; e[-r:] *= np.cos(np.linspace(0, np.pi / 2, r)) ** 2
    return e

def pad(m, d, bright=1.0):
    t = np.arange(int(d * SR)) / SR; x = 0
    for det in (-0.06, 0.05):
        f = hz(m + det)
        x = x + sum(np.sin(2 * np.pi * f * k * t + k * det * 40) * bright ** (k - 1) / k ** 1.7 for k in range(1, 7))
    return x * env(len(t), min(0.7, d / 3), min(0.9, d / 3))

def pluck(m, d=1.1):
    t = np.arange(int(d * SR)) / SR; f = hz(m)
    x = np.sin(2 * np.pi * f * t + 1.6 * np.exp(-t * 9) * np.sin(2 * np.pi * 2 * f * t)) * np.exp(-t * 4.2)
    x[:96] *= np.linspace(0, 1, 96); x[-480:] *= np.linspace(1, 0, 480)
    return x

def bass(m, d):
    t = np.arange(int(d * SR)) / SR; f = hz(m)
    return (np.sin(2 * np.pi * f * t) + 0.45 * np.sin(4 * np.pi * f * t) + 0.18 * np.sin(6 * np.pi * f * t)) * env(len(t), 0.012, d * 0.55)

def kick():
    t = np.arange(int(0.28 * SR)) / SR
    return np.sin(2 * np.pi * (48 * t + 60 / 28 * (1 - np.exp(-28 * t)))) * np.exp(-t * 13)

def noise(d, lo, hi):
    return filt(rng.standard_normal(int(d * SR)), "bandpass", [lo, hi])

def hat(d=0.05):
    x = noise(d, 6500, 14000); return x * np.exp(-np.arange(len(x)) / SR * 90)

# ---------------------------------------------------------------- music
dry, wet = np.zeros((N, 2)), np.zeros((N, 2))
BEAT, BAR = 0.625, 2.5
REVEAL, HOLD, RESUME, LAST = 20.2, 51.2, 58.7, 93.7
minor = [(38, [62, 65, 69]), (34, [62, 65, 70]), (31, [62, 67, 70]), (33, [61, 64, 69])]
major = [(41, [60, 65, 69, 72]), (36, [60, 64, 67, 72]), (38, [57, 62, 65, 69]), (34, [58, 62, 65, 70])]

for b in range(8):                                   # the problem: low, sparse, ticking
    t0 = 0.2 + b * BAR; root, ch = minor[b % 4]
    for m in ch: add(wet, t0, pad(m - 12, BAR + 0.5, 0.7), 0.055, (m % 3 - 1) * 0.4)
    for k in range(8):
        if t0 + k * BEAT / 2 < 19.5: add(dry, t0 + k * BEAT / 2, bass(root, 0.26), 0.20 if k % 4 == 0 else 0.11)
    if b >= 3:
        for k in range(4): add(dry, t0 + k * BEAT, hat(), 0.05, 0.3)

def bright(start, end, full):
    b = 0
    while start + b * BAR < end - 0.05:
        t0 = start + b * BAR; root, ch = major[b % 4]; left = end - t0
        for m in ch: add(wet, t0, pad(m, min(BAR + 0.4, left + 0.2), 0.75), 0.042, (m % 5 - 2) * 0.25)
        order = [0, 2, 1, 3, 2, 1, 3, 2]
        for k in range(8):
            t = t0 + k * BEAT / 2
            if t >= end: break
            add(wet, t, pluck(ch[order[(k + b) % 8] % len(ch)] + 12), 0.075 if k % 2 == 0 else 0.05, 0.5 * (-1) ** k)
            if k in (0, 3, 4, 6): add(dry, t, bass(root, 0.4), 0.17 if k in (0, 4) else 0.09)
            if full and k % 2 == 1: add(dry, t, hat(), 0.055, 0.35)
        for k in ((0, 2) if not full else (0, 1, 2, 3)):
            if t0 + k * BEAT < end: add(dry, t0 + k * BEAT, kick(), 0.24 if full else 0.18)
        b += 1

bright(REVEAL, HOLD, False)
t = np.arange(int((RESUME - HOLD) * SR)) / SR        # the hold: one thin note while a person decides
add(wet, HOLD, (np.sin(2 * np.pi * hz(69) * t) + 0.4 * np.sin(2 * np.pi * hz(57) * t)) * env(len(t), 0.8, 0.5), 0.028)
for k in range(5): add(dry, HOLD + 1.2 + k * 1.25, kick(), 0.10)
bright(RESUME, LAST, True)
for m in (41, 53, 60, 65, 67, 72, 77): add(wet, LAST, pad(m, T["total"] - LAST, 0.8), 0.05, (m % 5 - 2) * 0.25)
for i, m in enumerate((65, 69, 72, 77, 81)): add(wet, LAST + i * 0.1, pluck(m, 2.4), 0.08, i * 0.2 - 0.4)

ir_t = np.arange(int(1.9 * SR)) / SR
ir = filt(rng.standard_normal((len(ir_t), 2)), "lowpass", 5200) * np.exp(-ir_t * 3.4)[:, None]
ir /= np.sqrt((ir ** 2).sum(0))
rev = np.stack([fftconvolve(wet[:, c], ir[:, c])[:N] for c in (0, 1)], 1)
music = filt(dry + wet * 0.8 + rev * 0.35, "highpass", 38)

# ---------------------------------------------------------------- voice: one level for every line
duck = np.zeros(N)
for name, start in T["voice"].items():
    p = assets / "voice" / f"{name}.wav"; a, sr = sf.read(p)
    loud = np.sqrt(np.mean(a[np.abs(a) > 0.02] ** 2)); a = a * db(-16.5) / loud
    a = np.where(np.abs(a) > 0.7, np.sign(a) * (0.7 + 0.2 * np.tanh((np.abs(a) - 0.7) / 0.2)), a)
    sf.write(p, a, sr); duck[int((start - 0.12) * SR): int((start + len(a) / sr + 0.1) * SR)] = 1
k = int(0.22 * SR); duck = fftconvolve(duck, np.hanning(k) / np.hanning(k).sum(), "same").clip(0, 1)
music *= db(-23.5) / np.sqrt(np.mean(music ** 2))
music *= (db(0) * (1 - duck) + db(-7) * duck)[:, None]
music[-int(1.6 * SR):] *= np.linspace(1, 0, int(1.6 * SR))[:, None] ** 1.5
sf.write(assets / "music.wav", music, SR, subtype="PCM_16")

# ---------------------------------------------------------------- effects, each tied to something on screen
fx = np.zeros((N, 2))
def stamp(t, g=1.0):
    n = np.arange(int(0.32 * SR)) / SR
    add(fx, t, np.sin(2 * np.pi * (58 * n + 90 / 40 * (1 - np.exp(-40 * n)))) * np.exp(-n * 15), 0.55 * g)
    x = noise(0.12, 300, 3800); add(fx, t, x * np.exp(-np.arange(len(x)) / SR * 45), 0.5 * g)
def whoosh(t, d=0.45, g=1.0, a=0.0, b=0.0):
    n = int(d * SR); u = np.linspace(0, 1, n); raw = rng.standard_normal(n)
    x = filt(raw, "bandpass", [250, 1100]) * (1 - u) + filt(raw, "bandpass", [900, 4200]) * u
    x *= np.sin(np.pi * u ** 0.8) ** 2; i = int(t * SR); pan = np.linspace(a, b, n); x = x[: N - i]; pan = pan[: len(x)]
    fx[i:i + len(x), 0] += x * 0.26 * g * np.cos((pan + 1) * np.pi / 4); fx[i:i + len(x), 1] += x * 0.26 * g * np.sin((pan + 1) * np.pi / 4)
def tick(t, g=1.0, f=1900, pan=0.0):
    x = noise(0.03, f * 0.7, f * 1.9); add(fx, t, x * np.exp(-np.arange(len(x)) / SR * 190), 0.42 * g, pan)
def click(t):
    tick(t, 1.3, 2600); tick(t + 0.075, 0.8, 1900)
def thud(t, g=1.0, pan=0.0):
    n = np.arange(int(0.12 * SR)) / SR; add(fx, t, np.sin(2 * np.pi * 105 * n) * np.exp(-n * 34), 0.34 * g, pan); tick(t, 0.5 * g, 800, pan)

F = 1 / 30
H, D, R, M, P, C = 0, 8.4, 20.2, 28.4, 69.3, 87.0
whoosh(H, 0.5, 0.8); [tick(H + 1.95 + i * 0.06, 0.7, 1500 + 90 * (i % 3)) for i in range(9)]
stamp(H + 4.6 + F, 1.1); whoosh(H + 5.05, 0.5, 0.5); click(H + 6.88); whoosh(H + 7.98, 0.45, 1.1, 0.6, -0.8)
thud(D + 1.8, 1.3); [tick(D + 2.05 + i * 0.09, 0.6, 1200) for i in range(4)]
whoosh(D + 3.72, 0.4, 0.8, -0.3, 0.8); [whoosh(D + 4.1 + i * 0.47, 0.5, 0.28, -0.9, 0.9) for i in range(5)]
stamp(D + 5.66, 0.8); whoosh(D + 6.9, 0.4, 0.5); thud(D + 7.45, 1.0, 0.5)
[thud(D + 8.02 + i * 0.125, 0.42, 0.5 - (i % 6) * 0.2) for i in range(24)]
whoosh(R - 0.55, 1.2, 1.3); [tick(R + 2.8 + i * 0.2, 0.25, 1300) for i in range(8)]; stamp(R + 6.78, 0.8)
whoosh(M + 0.3, 0.45, 0.6, -0.7, 0); whoosh(M + 1.9, 0.6, 0.5); [tick(M + x, 0.7, 1500) for x in (3.58, 4.43, 5.39, 6.77)]
whoosh(M + 8.1, 0.75, 1.0, 0.8, -0.8); [(thud(M + x, 0.8), tick(M + x + 0.3, 0.7, 2200)) for x in (10.55, 12.2, 13.85)]
whoosh(M + 16.9, 0.4, 0.5, -0.9, -0.4); whoosh(M + 18.3, 0.6, 0.6, -0.6, 0); stamp(M + 18.88, 0.6); whoosh(M + 19.95, 0.75, 1.0, 0.8, -0.8)
stamp(M + 22.83, 1.25); whoosh(M + 23.6, 0.45, 0.5); [tick(M + x, 0.8, 1700) for x in (26.83, 27.57, 28.27)]; click(M + 29.27)
whoosh(M + 29.45, 0.75, 1.0, 0.8, -0.8); stamp(M + 30.46, 1.1); [tick(M + x, 0.8, 1400) for x in (31.0, 31.55)]; whoosh(M + 32.2, 0.4, 0.5, 0.8, 0.2)
[tick(M + 34.8 + i * 0.07, 0.6, 1200 + i * 60) for i in range(13)]; whoosh(M + 38.9, 1.1, 1.0, -0.5, 0.9)
whoosh(P, 0.5, 0.9, 0.8, -0.8); [tick(P + 1.75 + i * 0.045, 0.32, 1700 + (i % 4) * 120, i % 10 / 5 - 1) for i in range(30)]
stamp(P + 3.1, 0.8); thud(P + 6.25, 0.9, 0.5); whoosh(P + 7.75, 0.5, 0.8, 0.8, -0.8)
[thud(P + 8.65 + i * 0.077, 0.75, 0.3) for i in range(20)]; stamp(P + 10.25, 0.9); whoosh(P + 11.75, 0.5, 0.7)
[tick(P + 12.6 + i * 0.16, 0.5, 1100 + i * 80) for i in range(7)]; [tick(P + 14.08 + i * 0.18, 0.9, 700) for i in range(2)]; whoosh(P + 14.75, 0.55, 0.5)
whoosh(C, 0.55, 0.9); n = noise(0.75, 2500, 7500); add(fx, C + 0.6, n * (0.35 + 0.65 * np.abs(np.sin(np.linspace(0, 21, len(n))))) * env(len(n), 0.05, 0.1), 0.055, 0.0)
stamp(C + 1.59, 1.2); whoosh(C + 6.85, 0.75, 1.1)
fx *= 0.55
print("peaks", np.abs(music).max().round(3), np.abs(fx).max().round(3))
sf.write(assets / "sfx.wav", fx.clip(-0.95, 0.95), SR, subtype="PCM_16")
