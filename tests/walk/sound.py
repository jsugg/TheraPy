# ruff: noqa
# type: ignore
"""Compare recorded sound with what was said, window by window."""
import wave

import numpy as np


def load(path):
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1)
        return x, w.getframerate()


def resample(x, a, b):
    if a == b:
        return x
    n = round(len(x) * b / a)
    X = np.fft.rfft(x)
    m = n // 2 + 1
    Y = np.zeros(m, dtype=complex)
    k = min(m, len(X))
    Y[:k] = X[:k]
    return np.fft.irfft(Y, n) * n / len(x)


def lowpass(x, rate, cut=3400):
    X = np.fft.rfft(x)
    X[np.fft.rfftfreq(len(x), 1 / rate) > cut] = 0
    return np.fft.irfft(X, len(x))


def lag_of(ref, rec):
    n = 1 << int(np.ceil(np.log2(len(ref) + len(rec))))
    c = np.fft.irfft(np.fft.rfft(rec, n) * np.conj(np.fft.rfft(ref, n)), n)
    i = int(np.argmax(c))
    return i if i < n // 2 else i - n


def compare(ref, ref_rate, rec, rec_rate, rate=16000, win=0.2):
    """Where the reference is found in the recording: offset, coverage, jumps and bad windows."""
    ref, rec = resample(ref, ref_rate, rate), resample(rec, rec_rate, rate)
    raw = rec
    ref, rec = lowpass(ref, rate), lowpass(rec, rate)
    base = lag_of(ref, rec)
    size, reach = int(win * rate), int(0.06 * rate)
    loud = np.sqrt(np.mean(ref ** 2)) * 0.25
    lags, bad, checked, scores = [], [], 0, []
    for at in range(0, len(ref) - size, size):
        seg = ref[at:at + size]
        if np.sqrt(np.mean(seg ** 2)) < loud:
            continue
        checked += 1
        lo = at + base - reach
        if lo < 0 or at + base + size + reach > len(rec):
            bad.append((round(at / rate, 2), "outside the recording"))
            continue
        area = rec[lo:at + base + size + reach]
        corr = np.correlate(area, seg, "valid")
        energy = np.sqrt(np.convolve(area ** 2, np.ones(size), "valid") * np.sum(seg ** 2)) + 1e-9
        score = corr / energy
        best = int(np.argmax(score))
        lags.append((round(at / rate, 2), (best - reach) * 1000 / rate))
        scores.append(float(score[best]))
        if score[best] < 0.9:
            bad.append((round(at / rate, 2), f"match {score[best]:.2f}"))
    jumps = [(a[0], b[0], round(b[1] - a[1], 2)) for a, b in zip(lags, lags[1:]) if abs(b[1] - a[1]) > 2]
    zero = 0
    run = longest = 0
    rec = raw
    active = np.flatnonzero(np.abs(rec) > 200)
    if active.size:
        for v in rec[active[0]:active[-1]]:
            run = run + 1 if abs(v) < 1 else 0
            longest = max(longest, run)
        zero = longest * 1000 / rate
    return {"offset_s": round(base / rate, 3), "windows": checked, "worst": round(min(scores, default=0), 3), "bad": bad[:6], "jumps": jumps[:6],
            "recorded_s": round(len(rec) / rate, 2), "reference_s": round(len(ref) / rate, 2), "longest_dead_ms": round(zero, 1)}
