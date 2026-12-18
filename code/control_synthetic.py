#!/usr/bin/env python3
"""Control on simulated data with known offsets and a known clock drift.

Usage
-----
    python control_synthetic.py [output.txt]

No dataset is needed. The script simulates 32 participants, each with a 12-lead recording
before and after exercise and ten 30 s watch windows per recording (640 windows). About 7%
of the windows are made deliberately noisy. The watch clock runs 60 ppm fast, and the
watch signal passes through a causal low-pass filter that stands in for the vendor's
undocumented 512 to 128 Hz export filter. IBI matching (sync_pipeline.sync_recording) is
then run exactly as on the real data.

The default output is ../results/control_synthetic.txt (the text is also printed).
"""
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import signal

import sync_pipeline as sp

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT = os.path.join(HERE, "..", "results", "control_synthetic.txt")
DRIFT = 60e-6                                   # true relative clock drift (s/s)
CONV = 1.0 / 500 - 1.0 / 128                    # end-of-sample minus start-of-sample offsets

# P, Q, R, S, T waves of the reference lead: (time from R in s, amplitude in mV, width in s,
# whether the time scales with the square root of the RR interval)
REF_WAVES = [(-0.18, 0.10, 0.022, 0), (-0.022, -0.08, 0.007, 0), (0.0, 0.9, 0.009, 0),
             (0.024, -0.15, 0.009, 0), (0.26, 0.25, 0.045, 1)]
VENDOR_FILTER = signal.butter(4, 45, fs=512, output="sos")


def make_beats(rng, duration, cond, hr0, p):
    """Beat times with respiratory and low-frequency variability; heart rate recovers after exercise."""
    t, beats, ar = -3.0, [], 0.0
    scale = 0.35 if cond == "post" else 1.0
    while t < duration + 3:
        hr = hr0 + (p["dhr"] * np.exp(-max(t, 0) / p["tau"]) if cond == "post" else 0.0)
        ar = 0.7 * ar + p["sd"] * np.sqrt(1 - 0.49) * rng.standard_normal()
        rr = 60 / hr + scale * (p["a_rsa"] * np.sin(2 * np.pi * p["f_resp"] * t + p["ph1"]) +
                                p["a_lf"] * np.sin(2 * np.pi * p["f_lf"] * t + p["ph2"]) + ar)
        t += max(rr, 0.3)
        beats.append(t)
    return np.array(beats)


def synth(t, beats, waves):
    """An ECG as a sum of Gaussian waves around each beat."""
    x = np.zeros_like(t)
    rr = np.diff(beats, append=beats[-1] + 0.8)
    for b, r in zip(beats, rr):
        i0, i1 = np.searchsorted(t, b - 0.35), np.searchsorted(t, b + 0.6)
        if i1 <= i0:
            continue
        u = t[i0:i1] - b
        for dt, a, w, scaled in waves:
            c = dt * (np.sqrt(r) if scaled else 1.0)
            x[i0:i1] += a * np.exp(-0.5 * ((u - c) / w) ** 2)
    return x


def wander(rng, t, amp):
    """Baseline wander: three slow sinusoids."""
    return sum(amp * rng.uniform(0.3, 1) * np.sin(2 * np.pi * rng.uniform(0.15, 0.5) * t + rng.uniform(0, 6.28))
               for _ in range(3))


def build_world(seed=7):
    """64 simulated 12-lead recordings (lead I at 500 Hz) with their beat times."""
    rng = np.random.default_rng(seed)
    world = []
    for pid in range(32):
        hr0 = rng.uniform(58, 85)
        p = dict(dhr=rng.uniform(15, 35), tau=rng.uniform(120, 300), sd=rng.uniform(0.008, 0.02),
                 a_rsa=rng.uniform(0.02, 0.06), a_lf=rng.uniform(0.015, 0.04), f_resp=rng.uniform(0.2, 0.33),
                 f_lf=rng.uniform(0.08, 0.12), ph1=rng.uniform(0, 6.28), ph2=rng.uniform(0, 6.28))
        wscale = dict(R=rng.uniform(0.5, 1.0), Q=rng.uniform(0.3, 1.5), S=rng.uniform(0.3, 2.0), T=rng.uniform(0.6, 1.3))
        clock_gap = rng.uniform(-60, 60)                    # watch clock minus recorder clock (s)
        for cond in ("pre", "post"):
            duration = rng.uniform(504, 598)
            beats = make_beats(rng, duration, cond, hr0, p)
            t_ref = np.arange(int(duration * 500)) / 500
            ref = (synth(t_ref, beats, REF_WAVES) + wander(rng, t_ref, 0.05) + 0.01 * rng.standard_normal(len(t_ref))
                   + 0.02 * np.sin(2 * np.pi * 50 * t_ref))
            starts = rng.uniform(20, 40) + np.cumsum(np.r_[0, rng.uniform(42, 52, 9)])
            world.append(dict(pid=pid, cond=cond, beats=beats, tr=sp.rpeak_times(ref, 500), starts=starts,
                              wscale=wscale, clock_gap=clock_gap, clock_start=rng.uniform(0, 86400),
                              noisy=rng.random(10) < 0.07, wseed=int(rng.integers(1 << 31))))
    return world


def watch_window(rec, i, drift):
    """One 30 s watch window at 128 Hz, starting at reference time rec["starts"][i]."""
    rng = np.random.default_rng(rec["wseed"] + i)
    t0 = rec["starts"][i]
    k = np.arange(-2 * 512, 30 * 512)
    tt = t0 + k / 512 * (1 + drift)                          # the watch clock runs fast by `drift`
    ws, beats = rec["wscale"], rec["beats"]
    x = np.zeros_like(tt)
    rr = np.diff(beats, append=beats[-1] + 0.8)
    lo, hi = np.searchsorted(beats, [tt[0] - 1, tt[-1] + 1])
    for b, r in zip(beats[lo:hi], rr[lo:hi]):               # morphology varies from beat to beat
        q, s = ws["Q"] * rng.lognormal(0, 0.3), ws["S"] * rng.lognormal(0, 0.3)
        waves = [(-0.18, 0.10, 0.022, 0), (-0.022, -0.08 * q, 0.007, 0),
                 (0.0, 0.9 * ws["R"] * rng.normal(1, 0.08), 0.009 * rng.normal(1, 0.07), 0),
                 (0.024, -0.15 * s, 0.009, 0), (0.26, 0.25 * ws["T"], 0.045, 1)]
        i0, i1 = np.searchsorted(tt, b - 0.35), np.searchsorted(tt, b + 0.6)
        u = tt[i0:i1] - b
        for dt, a, w, scaled in waves:
            x[i0:i1] += a * np.exp(-0.5 * ((u - dt * (np.sqrt(r) if scaled else 1)) / w) ** 2)
    noisy = rec["noisy"][i]
    sd = rng.uniform(0.3, 0.6) if noisy else rng.uniform(0.03, 0.12)
    x = x + wander(rng, tt, 0.15) + sd * rng.standard_normal(len(tt))
    if noisy:                                                # electrode-motion steps that decay
        for _ in range(rng.integers(2, 6)):
            j = rng.integers(0, len(x))
            x[j:] += rng.normal(0, 1.0) * np.exp(-np.arange(len(x) - j) / 256)
    return signal.sosfilt(VENDOR_FILTER, x)[2 * 512::4], t0, bool(noisy)


def pooled_drift(rows, pairs, n_boot=4000, seed=3):
    """Pooled within-window slope (ppm) with a standard error from resampling participants."""
    T, O, G = [], [], []
    for _, r in rows.iterrows():
        tp, op = pairs[(r.rec, r.win)]
        if len(tp) < 5:
            continue
        T.append(tp - tp.mean())
        O.append(op - op.mean())
        G.append(np.full(len(tp), r.pid, dtype=object))
    T, O, G = map(np.concatenate, (T, O, G))
    groups = pd.unique(G)
    sxy = np.array([(T[G == g] * O[G == g]).sum() for g in groups])
    sxx = np.array([(T[G == g] ** 2).sum() for g in groups])
    rng = np.random.default_rng(seed)
    boot = [sxy[i].sum() / sxx[i].sum() for i in rng.integers(0, len(groups), (n_boot, len(groups)))]
    return 1e6 * sxy.sum() / sxx.sum(), 1e6 * np.std(boot)


def main(out_txt):
    buf = io.StringIO()

    def say(text=""):
        print(text, flush=True)
        buf.write(text + "\n")

    world = build_world()
    rows, pairs = [], {}
    for r_i, rec in enumerate(world):
        tws, meta = [], []
        for i in range(10):
            x, t0, noisy = watch_window(rec, i, DRIFT)
            tws.append(sp.rpeak_times(x, 128))
            # device clock stamps have 1 s resolution
            clock = np.floor(rec["clock_start"] + t0 + rec["clock_gap"]) - np.floor(rec["clock_start"])
            meta.append(dict(rec=r_i, win=i, pid=rec["pid"], cond=rec["cond"], noisy=noisy, t0_true=t0, clock_offset=clock))
        results, _ = sp.sync_recording(tws, rec["tr"], [m["clock_offset"] for m in meta])
        for m, (r, pr) in zip(meta, results):
            rows.append({**m, **r})
            pairs[(r_i, m["win"])] = pr
    S = pd.DataFrame(rows)
    ok = S.ok.astype(bool)

    # The filter lag shifts every offset by the same amount, so errors are taken about the median.
    err = 1e3 * (S.offset - (S.t0_true + CONV))
    median_err = err[ok].median()
    wrong = ok & ((err - median_err).abs() > 20)
    est, se = pooled_drift(S[ok], pairs)

    say("SIMULATED DATA WITH KNOWN OFFSETS (true drift %.0f ppm)" % (1e6 * DRIFT))
    say("  windows: %d (%d clean, %d deliberately noisy)" % (len(S), (~S.noisy).sum(), S.noisy.sum()))
    say("  synchronised by IBI matching: %d (clean %d of %d, noisy %d of %d)"
        % (ok.sum(), (ok & ~S.noisy).sum(), (~S.noisy).sum(), (ok & S.noisy).sum(), S.noisy.sum()))
    say("  wrong offsets among them (more than 20 ms from the common offset error): %d" % wrong.sum())
    say("  common offset error %.1f ms (the lag of the simulated export filter); SD about it %.2f ms"
        % (median_err, err[ok & ~wrong].std()))
    say("  recovered drift: %.1f +- %.1f ppm" % (est, se))
    say("  methods: %s" % S.method.value_counts().to_dict())

    os.makedirs(os.path.dirname(os.path.abspath(out_txt)), exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print("written:", os.path.abspath(out_txt))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUTPUT)
