"""When, between two beats, does a step in the offset occur? And is there a cut in either signal?

The second stage of synchronisation (sync_pipeline.fit_line_and_step) finds between which two
R-peaks the offset between the watch and the 12-lead recording changes. This module narrows the
time of that change with the rest of the waveform, and looks for a cut in each signal.

Time of the step
----------------
Four segments of each beat are timed against the reference lead: the S wave, the T wave, the
P wave, and the Q wave with the R upstroke. The lag of a segment is found by a least-squares fit
of the watch segment to the reference and its derivative. For the segments that lie between the
two beats of the step, the share of each that has shifted is its lag, less the median lag of the
same segment in the beats before the step, divided by the size of the step. A step at time tau
predicts, for each segment, the share of its lag weight that lies after tau. A candidate time is
accepted if every segment agrees with that prediction to within z standard errors, and the
interval is the hull of the accepted times.

z is calibrated within the window. Samples are deleted from the reference signal at known times
in the window's other beat intervals, which makes steps of the same size, and z is the value at
which a given share (68% or 95%) of those known times is accepted.

Cut in a signal
---------------
If samples had been removed from a stored signal, the signal would jump at that instant.
jump_statistic measures this (the first difference minus the mean of its two neighbours), and the
value between the two beats of a step is compared with the other beat intervals.

All times are in seconds. Sample i of a signal sampled at fs is stamped (i + 1) / fs.
"""
import warnings

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline

FS_WATCH, FS_REF = 128.0, 500.0
BAND_HZ = (0.7, 20.0)                 # band in which the watch and the reference are compared
SEGMENTS = ("S", "T", "P", "Q")       # S and T belong to the beat before the step, P and Q to the beat after it
MODEL_ERROR = 0.1                     # allowance, in shares of a segment, for what the model leaves out
IMPLAUSIBLE = 4.0                     # a segment whose share is this many standard errors outside 0 to 1 is not used
LEVELS = (0.68, 0.95)


def band(x, fs):
    """Zero-phase band-pass (3rd-order Butterworth) in BAND_HZ, along the first axis."""
    sos = signal.butter(3, BAND_HZ, btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(x, float), axis=0)


def reference_spline(ref, first=0):
    """The band-passed reference signal as a function of reference time.

    ``first`` is the index, in the whole recording, of the first sample of ``ref``."""
    y = band(ref, FS_REF)
    return CubicSpline((first + np.arange(len(y)) + 1) / FS_REF, y, extrapolate=False)


def segment_windows(t):
    """Start and end (watch time) of each segment for every beat at times t.

    S: 30 to 90 ms after the R-peak. T: from 120 ms after the R-peak to 0.40 * sqrt(beat interval)
    after it, and no later than 240 ms before the next R-peak. P: 220 to 90 ms before the R-peak
    (only if the preceding beat interval exceeds 0.52 s). Q: 80 to 15 ms before the R-peak."""
    t = np.asarray(t, float)
    rr = np.diff(t)
    rr = np.concatenate([rr, rr[-1:]])
    rr_before = np.concatenate([rr[:1], rr[:-1]])
    W = {s: np.full((len(t), 2), np.nan) for s in SEGMENTS}
    for i, ti in enumerate(t):
        end = min(0.40 * np.sqrt(min(rr[i], 1.2)), rr[i] - 0.24)
        if end > 0.20:
            W["T"][i] = (ti + 0.12, ti + end)
        W["S"][i] = (ti + 0.03, ti + 0.09)
        if rr_before[i] > 0.52:
            W["P"][i] = (ti - 0.22, ti - 0.09)
        W["Q"][i] = (ti - 0.08, ti - 0.015)
    return W


def _segment_fit(wf, ref, ts, a, b, line):
    """Lag of the watch samples in [a, b] against the reference, and the weight of each sample in that lag.

    watch = alpha * reference + beta * d(reference)/dt + gamma, lag = beta / alpha. The weights sum to
    one: a shift of only some of the samples moves the lag by the sum of their weights."""
    m = (ts >= a) & (ts <= b)
    if m.sum() < 6:
        return None
    x = ts[m] + line[0] + line[1] * ts[m]
    L, dL = ref(x), ref(x, 1)
    if np.any(~np.isfinite(L)):
        return None
    A = np.column_stack([L, np.ones(m.sum())])
    d_perp = dL - A @ np.linalg.lstsq(A, dL, rcond=None)[0]
    coef = np.linalg.lstsq(np.column_stack([L, dL, np.ones(m.sum())]), wf[m], rcond=None)[0]
    if coef[0] <= 0 or np.dot(d_perp, d_perp) <= 0:
        return None
    return coef[1] / coef[0], ts[m], d_perp * dL / np.dot(d_perp, d_perp)


def shifted_shares(wf, ref, t, k, line, step, step_se=0.0):
    """Evidence about the time of a step of size ``step`` between beats k-1 and k.

    wf: band-passed watch signal. ref: reference_spline of the reference signal. t: times of the
    paired watch beats. line: (intercept, slope) of the offset before the step.

    Returns the candidate times (boundaries between watch samples), and for each usable segment
    its shifted share f, the standard error of f, and F(tau) - f at every candidate time."""
    ts = (np.arange(len(wf)) + 1) / FS_WATCH
    W = segment_windows(t)
    index = np.arange(len(t))
    cand = ts[(ts >= t[k - 1] - 1 / FS_WATCH) & (ts <= t[k])] + 0.5 / FS_WATCH
    cand = cand[(cand > t[k - 1]) & (cand < t[k])]
    deviation, se_all, segments = [], [], {}
    for s in SEGMENTS:
        i = k - 1 if s in ("S", "T") else k
        lags = np.full(len(t), np.nan)
        this = None
        for j in range(len(t)):
            a, b = W[s][j]
            if not np.isfinite(a) or a < 0.6 or b > len(wf) / FS_WATCH - 0.2:
                continue
            r = _segment_fit(wf, ref, ts, a, b, line)
            if r is None:
                continue
            lags[j] = r[0]
            if j == i:
                this = r
        before = index < i
        after = (index > i) if i == k else (index >= k)
        n_before, n_after = np.isfinite(lags[before]).sum(), np.isfinite(lags[after]).sum()
        if this is None or n_before < 4:
            segments[s] = dict(f=np.nan, se=np.nan, used=False)
            continue
        usual = np.nanmedian(lags[before])
        d = lags[before] - usual
        if n_after >= 4:
            d = np.concatenate([d, lags[after] - np.nanmedian(lags[after])])
        sd = 1.4826 * np.nanmedian(np.abs(d))                       # robust scatter of this segment's lag from beat to beat
        f = (this[0] - usual) / step
        se = np.sqrt(sd ** 2 * (1 + 1.57 / n_before) + (f * step_se) ** 2) / abs(step)
        F = np.array([this[2][this[1] > tau].sum() for tau in cand])
        segments[s] = dict(f=float(f), se=float(se), used=True)
        deviation.append(F - f)
        se_all.append(se)
    return dict(cand=cand, deviation=np.array(deviation).reshape(len(se_all), len(cand)), se=np.array(se_all),
                segments=segments, r_before=float(t[k - 1]), r_after=float(t[k]))


def needed_z(ev, model_error=MODEL_ERROR):
    """Standard errors needed to accept each candidate time (the largest over the segments used)."""
    if len(ev["se"]) == 0:
        return np.zeros(len(ev["cand"]))
    se = np.sqrt(ev["se"] ** 2 + model_error ** 2)
    f = np.array([v["f"] for v in ev["segments"].values() if v["used"]])
    keep = (f > -IMPLAUSIBLE * se) & (f < 1 + IMPLAUSIBLE * se)
    if not keep.any():
        return np.zeros(len(ev["cand"]))
    return (np.abs(ev["deviation"][keep]) / se[keep, None]).max(axis=0)


def interval(ev, z, model_error=MODEL_ERROR):
    """Hull of the candidate times accepted at z standard errors: (from, to, any accepted).

    If no time is accepted, the whole beat interval is returned."""
    ok = needed_z(ev, model_error) <= z
    if not ok.any():
        return ev["r_before"], ev["r_after"], False
    return (max(ev["cand"][ok].min() - 0.5 / FS_WATCH, ev["r_before"]),
            min(ev["cand"][ok].max() + 0.5 / FS_WATCH, ev["r_after"]), True)


def with_step(x, index, n):
    """A copy of x with n samples removed at ``index`` (n > 0) or -n samples repeated there (n < 0)."""
    if n > 0:
        return np.delete(x, slice(index, index + n), axis=0)
    return np.insert(x, index, np.repeat(x[index:index + 1], -n, axis=0), axis=0)


def step_time_interval(watch, ref, t, k, line, step, step_se, seed=0, levels=LEVELS, per_interval=20, margin=6.0):
    """Interval for the time of a step, calibrated within the window.

    watch: the watch signal. ref: the reference signal at FS_REF (one lead, or a combination of
    leads). t: times of the paired watch beats. k: index of the first beat after the step.
    line: (intercept, slope) of the offset before the step. step, step_se: size of the step and its
    standard error.

    Only the part of the reference that the window covers, with ``margin`` seconds on each side,
    is used. Returns a dict with, for each level, the interval and the z used; the number of
    calibration steps; whether any time is accepted at the lowest level ("consistent"); and the
    segments."""
    rng = np.random.default_rng(seed)
    wf = band(watch, FS_WATCH)
    first = max(int((line[0] - margin) * FS_REF), 0)
    ref = np.asarray(ref, float)[first:int((line[0] + len(wf) / FS_WATCH + margin) * FS_REF)]
    ev = shifted_shares(wf, reference_spline(ref, first), t, k, line, step, step_se)
    n = int(np.clip(round(abs(step) / (1 / FS_REF)), 1, None)) * (1 if step < 0 else -1)   # samples to delete (or repeat)
    z_true, trials = [], []
    for ids, side_line in ((np.arange(0, k), line), (np.arange(k, len(t)), (line[0] + step, line[1]))):
        ts_side = t[ids]
        for j in range(4, len(ts_side) - 2):
            for _ in range(per_interval):
                tau = float(rng.uniform(ts_side[j - 1] + 0.004, ts_side[j] - 0.004))
                at = int(round((tau + side_line[0] + side_line[1] * tau) * FS_REF)) - first
                made = -n / FS_REF + rng.normal(0, step_se)
                e = shifted_shares(wf, reference_spline(with_step(ref, at, n), first), ts_side, j, side_line, made, step_se)
                z_true.append(needed_z(e)[int(np.argmin(np.abs(e["cand"] - tau)))])
                trials.append(e)
    z_true = np.array(z_true)
    out = dict(trials=len(z_true), segments=ev["segments"], r_before=ev["r_before"], r_after=ev["r_after"], n_samples=abs(n))
    if len(z_true) < 30:
        for level in levels:
            out[level] = dict(z=np.nan, lo=ev["r_before"], hi=ev["r_after"], typical_width=np.nan)
        out["consistent"] = False
        return out
    for level in levels:
        z = float(np.quantile(z_true, level))
        lo, hi, _ = interval(ev, z)
        typical = float(np.median([b - a for a, b, _ in (interval(e, z) for e in trials)]))
        out[level] = dict(z=z, lo=lo, hi=hi, typical_width=typical)
    out["consistent"] = bool(needed_z(ev).min() <= out[min(levels)]["z"])
    if not out["consistent"]:
        for level in levels:
            out[level].update(lo=ev["r_before"], hi=ev["r_after"])
    return out


def lead_combination(watch, leads, t, k, line, step):
    """Weights of the reference leads (columns of ``leads``) that best reproduce the watch signal.

    Fitted by least squares in the band BAND_HZ, outside the beat interval of the step."""
    wf = band(watch, FS_WATCH)
    ts = (np.arange(len(wf)) + 1) / FS_WATCH
    before = line[0] + line[1] * ts
    offset = np.where(ts < 0.5 * (t[k - 1] + t[k]), before, before + step)
    outside = ((ts < t[k - 1] + 0.10) | (ts > t[k] - 0.10)) & (ts > 1.0) & (ts < len(wf) / FS_WATCH - 0.2)
    A = CubicSpline((np.arange(len(leads)) + 1) / FS_REF, band(leads, FS_REF))(ts[outside] + offset[outside])
    weights = np.linalg.lstsq(A, wf[outside], rcond=None)[0]
    single = np.corrcoef(A[:, 0], wf[outside])[0, 1]
    combined = np.corrcoef(A @ weights, wf[outside])[0, 1]
    return weights, float(single), float(combined)


# ----------------------------------------------------------------------------------------------
# A cut in a signal
# ----------------------------------------------------------------------------------------------
def jump_statistic(X):
    """First difference minus the mean of its two neighbours, for each column of X.

    Element i belongs to the junction between samples i and i + 1. A cut of n samples where the
    signal has slope s per sample gives a value of about n * s at the junction."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    d = np.diff(X, axis=0)
    e = np.zeros_like(X)
    e[1:-2] = d[1:-1] - 0.5 * (d[:-2] + d[2:])
    return e


def reference_jump_z(leads, beats, guard=0.08):
    """Jump statistic of a multi-lead recording, summed over leads in units of each lead's robust SD.

    Samples within ``guard`` seconds of a beat are set to zero. Returns z for every sample and the
    scale of each lead."""
    e = jump_statistic(leads)
    qrs = np.zeros(len(e), bool)
    for x in beats:
        qrs[max(int((x - guard) * FS_REF), 0):int((x + guard) * FS_REF)] = True
    scale = 1.4826 * np.median(np.abs(e[~qrs] - np.median(e[~qrs], axis=0)), axis=0)
    z = ((e / scale) ** 2).sum(axis=1)
    z[qrs] = 0
    return z, scale


def interval_maxima(z, times, beats, guard, skip=None):
    """Largest z in each beat interval, leaving ``guard`` seconds at each beat; interval ``skip`` is left out."""
    out = []
    for m in range(1, len(beats)):
        if skip is not None and m == skip:
            continue
        sel = (times > beats[m - 1] + guard) & (times < beats[m] - guard) & np.isfinite(z)
        if sel.sum() > 10:
            out.append(z[sel].max())
    return np.array(out)


def beat_template(ts, values, beats, use):
    """Median of ``values`` at each time from the nearest beat, over the samples in ``use``; evaluated at every sample."""
    grid = np.arange(-0.70, 0.7001, 1 / 512.0)
    nearest = np.abs(ts[:, None] - beats[None, :]).argmin(axis=1)
    dt = ts - beats[nearest]
    rows = []
    for i in np.unique(nearest[use]):
        m = use & (nearest == i)
        if m.sum() >= 8:
            rows.append(np.interp(grid, dt[m], values[m], left=np.nan, right=np.nan))
    R = np.array(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(R, axis=0)
    med[np.isfinite(R).sum(axis=0) < 3] = np.nan
    return np.interp(dt, grid, med), dt


def watch_jump_z(watch, beats, exclude):
    """Jump statistic of the watch signal, less its usual value at that point of the beat, in robust SD.

    The usual value and the scale are taken outside the time span ``exclude``."""
    ts = (np.arange(len(watch)) + 1) / FS_WATCH
    e = jump_statistic(watch)[:, 0]
    use = (ts > 1.2) & (ts < len(watch) / FS_WATCH - 0.3) & ~((ts > exclude[0]) & (ts < exclude[1]))
    usual, dt = beat_template(ts, e, np.asarray(beats, float), use)
    ec = e - usual
    quiet = use & (np.abs(dt) > 0.05) & np.isfinite(ec)
    scale = 1.4826 * np.median(np.abs(ec[quiet] - np.median(ec[quiet])))
    z = np.abs(ec) / scale
    z[(ts <= 1.2) | (ts >= len(watch) / FS_WATCH - 0.3)] = np.nan       # the ends of the window are not searched
    return z, ts


def watch_with_added_samples(watch, tau, n, taps=257, cutoff=24.0):
    """The watch signal as it would be if n samples had been added to its stream at 512 Hz at time tau,
    before a low-pass at ``cutoff`` Hz and the reduction to 128 Hz. Returns that signal and the same
    processing without the added samples."""
    lowpass = signal.firwin(taps, cutoff, fs=512.0)
    up = signal.resample_poly(watch, 4, 1)
    p = int(round(tau * 512))
    added = np.insert(up, p, np.repeat(up[p], n))
    reduce = lambda x: np.convolve(x, lowpass, mode="same")[3::4][:len(watch)]
    return reduce(added), reduce(up)
