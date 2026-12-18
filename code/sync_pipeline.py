"""Synchronise short single-lead ECG windows with a long reference ECG by matching
sequences of inter-beat intervals (IBIs).

The method follows Goodwin et al. 2023 (Physiol. Meas. 44 085002,
https://doi.org/10.1088/1361-6579/ace49e): R-peak times -> vectors of consecutive IBIs ->
best Euclidean match in the reference -> offsets -> robust line fit.

Adaptations for 30 s smartwatch windows (not part of the paper):

* consensus over the IBI vectors of one window replaces the paper's density filter;
* vectors of 20 IBIs first (as in the paper), then 10 and 6, because one false or missed
  beat spoils every vector that spans it and a 30 s window holds only 30 to 50 beats;
* a candidate offset is accepted only if at least ``min_frac`` of the reference beats
  under the window pair with a window beat within 10 ms of one fitted line;
* the line is fitted to every paired beat in the window, not only vector start beats;
* offsets shifted by one or two beats are tested (``slip_check``);
* within a recording, offsets are checked against the device clock stamps
  (``sync_recording``);
* a window with no IBI solution can be located by gap-tolerant beat matching around a
  prediction from neighbouring windows (``refine_from_neighbours``).

Conventions
-----------
Beats are timed on the R-peak, the upward QRS deflection, in both signals. Passing
``polarity=-1`` to ``rpeak_times`` times the downward deflection instead.

Every value is stamped at the close of the interval it describes: sample k of a signal at
rate fs has time (k + 1) / fs, and a window's offset is the fitted line's value at the
window close (``offset_close``).

An offset is reference time minus window time, in seconds. Slopes are in s/s
(multiply by 1e6 for ppm).
"""
from fractions import Fraction

import neurokit2 as nk
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal
from sklearn.linear_model import RANSACRegressor

__all__ = [
    "rpeak_times", "ibi_match", "clusters", "pair_beats", "fit_line", "evaluate",
    "sync_window", "slip_check", "sync_recording", "convert_offset",
    "band_candidates", "band_score", "refine_from_neighbours",
]


# --------------------------------------------------------------------------------------
# Beat timing
# --------------------------------------------------------------------------------------

def _prep(x, fs):
    """Band-pass 0.5 to 40 Hz (4th-order Butterworth, zero phase) and a 50 Hz notch (Q = 30).

    This is the preprocessing used for the dataset's published alignment.
    """
    sos = signal.butter(4, [0.5, 40.0], btype="band", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, np.asarray(x, float))
    b, a = signal.iirnotch(50.0, 30.0, fs)
    return signal.filtfilt(b, a, y)


def lead_polarity(x, fs):
    """Return +1 if the larger QRS deflection of the filtered signal is upward, else -1."""
    y = _prep(x, fs)
    hi, lo = np.percentile(y, [99.7, 0.3])
    return -1 if -lo > hi else 1


def rpeak_times(x, fs, polarity=1, fs_work=None, edge=0.15, interp=True, stamp="end"):
    """Beat (R-peak) times of a signal, in seconds, refined to sub-sample precision.

    Parameters
    ----------
    x : array
        The raw signal.
    fs : float
        Its sampling rate in Hz.
    polarity : {1, -1}
        1 times the upward QRS deflection (the R-peak); -1 times the downward one.
    fs_work : float or None
        Rate the signal is resampled to before detection. None keeps its own rate.
    edge : float
        Beats closer than this to either end of the signal are dropped (s).
    interp : bool
        Refine each peak with a three-point parabola. False gives whole-sample times.
    stamp : {"end", "start"}
        "end" puts sample k at (k + 1) / fs, the close of its sampling interval.
        "start" puts it at k / fs.
    """
    x = np.asarray(x, float)
    shift = (1.0 / fs) if stamp == "end" else 0.0
    if fs_work is not None and fs != fs_work:
        ratio = Fraction(fs_work, fs).limit_denominator(1000)
        x = signal.resample_poly(x, ratio.numerator, ratio.denominator)
        fs = fs_work
    y = polarity * _prep(x, fs)
    try:
        _, info = nk.ecg_peaks(y, sampling_rate=fs, method="neurokit")
        peaks = np.asarray(info["ECG_R_Peaks"], int)
    except Exception:
        peaks = np.array([], int)

    half = int(0.04 * fs)                       # search 40 ms either side of the detection
    times = []
    for p in peaks:
        a, b = max(p - half, 1), min(p + half + 1, len(y) - 1)
        if b - a < 3:
            continue
        i = a + int(np.argmax(y[a:b]))
        if i <= 0 or i >= len(y) - 1:
            continue
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        d = 0.5 * (y[i - 1] - y[i + 1]) / den if (interp and den != 0) else 0.0
        times.append((i + float(np.clip(d, -1, 1))) / fs + shift)
    t = np.unique(np.round(times, 6))
    return t[(t > edge) & (t < len(y) / fs - edge)]


# --------------------------------------------------------------------------------------
# IBI matching
# --------------------------------------------------------------------------------------

def ibi_match(tw, tr, L=20, lo=None, hi=None):
    """Match every run of L consecutive IBIs in the window against the reference.

    Parameters
    ----------
    tw, tr : arrays
        Beat times in the window and in the reference (s).
    L : int
        Number of IBIs in a run.
    lo, hi : float or None
        If given, only offsets inside [lo, hi] seconds are considered.

    Returns
    -------
    offsets, distances, start_times : arrays
        For each window run with a match: the offset of its best-matching reference run,
        the Euclidean distance between the two runs, and the time of the run's first beat.
    """
    ibw, ibr = np.diff(tw), np.diff(tr)
    if len(ibw) < L or len(ibr) < L:
        return np.array([]), np.array([]), np.array([])
    W, R = sliding_window_view(ibw, L), sliding_window_view(ibr, L)
    d2 = (W ** 2).sum(1)[:, None] + (R ** 2).sum(1)[None, :] - 2.0 * W @ R.T
    if lo is not None:
        off = tr[None, :len(R)] - tw[:len(W), None]
        d2 = np.where((off >= lo) & (off <= hi), d2, np.inf)
    j = d2.argmin(1)
    best = d2[np.arange(len(W)), j]
    keep = np.isfinite(best)
    return (tr[j] - tw[:len(W)])[keep], np.sqrt(np.maximum(best[keep], 0)), tw[:len(W)][keep]


def clusters(offsets, tol=0.010, top=3):
    """Up to ``top`` candidate offsets: (median, count) of the densest groups within +-tol."""
    offsets = np.asarray(offsets, float)
    left = np.ones(len(offsets), bool)
    out = []
    while left.any() and len(out) < top:
        o = offsets[left]
        count = (np.abs(o[:, None] - o[None, :]) <= tol).sum(1)
        k = int(count.argmax())
        member = np.abs(offsets - o[k]) <= tol
        out.append((float(np.median(offsets[member & left])), int((member & left).sum())))
        left &= ~member
    return out


# --------------------------------------------------------------------------------------
# Pairing beats and fitting the line
# --------------------------------------------------------------------------------------

def pair_beats(tw, tr, off0, tol=0.05):
    """Pair each window beat with its nearest reference beat at offset ``off0``.

    Returns the window beat times and the per-beat offsets of pairs closer than ``tol``.
    """
    target = tw + off0
    i = np.clip(np.searchsorted(tr, target), 1, len(tr) - 1)
    near = np.where(np.abs(tr[i - 1] - target) <= np.abs(tr[i] - target), i - 1, i)
    keep = np.abs(tr[near] - target) <= tol
    return tw[keep], tr[near][keep] - tw[keep]


def fit_line(t, o, thr=0.010, seed=0):
    """Robust line through per-beat offsets: RANSAC (10 ms inlier band, as in the paper),
    then least squares on the inliers.

    Returns slope (s/s), intercept at t = 0 (s), number of inliers, residual SD (s),
    standard error of the slope, and the inlier mask.
    """
    bad = (np.nan, np.nan, 0, np.nan, np.nan, np.zeros(len(t), bool))
    if len(t) < 5:
        return bad
    ransac = RANSACRegressor(residual_threshold=thr, min_samples=2, random_state=seed, max_trials=200)
    ransac.fit(t.reshape(-1, 1), o)
    mask = ransac.inlier_mask_
    ti, oi = t[mask], o[mask]
    if len(ti) < 5:
        return bad
    A = np.c_[ti, np.ones_like(ti)]
    (slope, intercept), *_ = np.linalg.lstsq(A, oi, rcond=None)
    resid = oi - A @ [slope, intercept]
    sd = resid.std(ddof=2)
    slope_se = sd / np.sqrt(((ti - ti.mean()) ** 2).sum())
    return float(slope), float(intercept), int(mask.sum()), float(sd), float(slope_se), mask


def evaluate(tw, tr, off0, dur=30.0):
    """Pair beats at a candidate offset and fit the line.

    Returns a dict and the inlier pairs (window beat times, per-beat offsets). The dict
    holds ``offset`` (intercept at the window's time zero), ``offset_close`` (line value
    at the window close), ``slope``, ``slope_se``, ``n_pair``, ``n_inl`` (pairs within
    10 ms of the line), ``resid_sd``, ``n_ref`` (reference beats under the window) and
    ``recall`` (n_inl / n_ref).
    """
    tp, op = pair_beats(tw, tr, off0)
    slope, intercept, n_inl, sd, slope_se, mask = fit_line(tp, op)
    c = intercept if np.isfinite(intercept) else off0
    n_ref = int(((tr > c + 0.15) & (tr < c + dur - 0.15)).sum())
    fit = dict(offset=intercept, offset_close=intercept + slope * dur, slope=slope, slope_se=slope_se,
               n_pair=len(tp), n_inl=n_inl, resid_sd=sd, n_ref=n_ref,
               recall=(n_inl / n_ref if n_ref else 0.0))
    pairs = (tp[mask], op[mask]) if n_inl else (tp[:0], op[:0])
    return fit, pairs


# --------------------------------------------------------------------------------------
# One window, and all windows of one recording
# --------------------------------------------------------------------------------------

def sync_window(tw, tr, Ls=(20, 10, 6), min_agree=3, lo=None, hi=None, min_frac=0.6, max_slope=2e-3):
    """Locate one window in the reference by IBI matching.

    Parameters
    ----------
    tw, tr : arrays
        Beat times in the window and in the reference (s).
    Ls : tuple of int
        Run lengths to try, in order.
    min_agree : int
        Runs that must agree on the offset within 10 ms.
    lo, hi : float or None
        Optional band of admissible offsets (s).
    min_frac : float
        Share of reference beats under the window that must pair within 10 ms of the line.
    max_slope : float
        Largest admissible |slope| (s/s).

    Returns
    -------
    result : dict
        ``ok`` says whether an offset was accepted; the other keys are those of
        ``evaluate`` plus ``L`` (run length used), ``n_agree``, ``slope_vec`` (slope
        fitted to run start beats only, as in the paper) and ``slip_ratio``.
    pairs : tuple or None
        Inlier pairs of the accepted fit.
    """
    out = dict(n_beats=len(tw), L=0, n_vec=0, n_agree=0, offset=np.nan, offset_close=np.nan,
               slope=np.nan, slope_se=np.nan, n_pair=0, n_inl=0, resid_sd=np.nan, n_ref=0,
               recall=0.0, slope_vec=np.nan, slip_ratio=np.nan, ok=False)
    for L in Ls:
        off, _, t0 = ibi_match(tw, tr, L, lo, hi)
        if out["L"] == 0:
            out.update(L=L, n_vec=len(off))
        for c, n in clusters(off):
            if n < min_agree:
                break
            fit, pairs = evaluate(tw, tr, c)
            if np.isfinite(fit["offset"]) and fit["recall"] >= min_frac and abs(fit["slope"]) <= max_slope:
                out.update(fit, L=L, n_vec=len(off), n_agree=n, ok=True)
                member = np.abs(off - c) <= 0.010
                if member.sum() >= 5:
                    out["slope_vec"] = fit_line(t0[member], off[member])[0]
                return slip_check(out, pairs, tw, tr)
    return out, None


def slip_check(out, pairs, tw, tr):
    """Test offsets shifted by one or two beats either way, and move if one fits more tightly.

    ``slip_ratio`` is the best shifted residual SD divided by the accepted one; values
    above 1 mean no shift fits better.
    """
    under = tr[(tr > out["offset"]) & (tr < out["offset"] + 30)]
    rr = float(np.median(np.diff(under))) if out["n_ref"] > 3 else np.nan
    best = None
    if np.isfinite(rr):
        for k in (-2, -1, 1, 2):
            fit, p2 = evaluate(tw, tr, out["offset"] + k * rr)
            enough = np.isfinite(fit["offset"]) and fit["n_inl"] >= 0.5 * out["n_inl"]
            if enough and (best is None or fit["resid_sd"] < best[0]["resid_sd"]):
                best = (fit, p2)
    if best is not None:
        out["slip_ratio"] = best[0]["resid_sd"] / out["resid_sd"]
        if out["slip_ratio"] < 1 and best[0]["n_inl"] >= out["n_inl"]:
            previous_sd = out["resid_sd"]
            out.update(best[0])
            out["slip_ratio"] = previous_sd / out["resid_sd"]
            out["slipped"] = True
            return out, best[1]
    return out, pairs


def sync_recording(tws, tr, clock_offsets, tol_lat=10.0, **kw):
    """Locate all windows of one reference recording.

    Pass 1 matches each window with no clock information. Pass 2 uses the fact that the
    clock gap (fitted offset minus the offset implied by the device clocks) is roughly
    constant within a recording: a window with no solution, or whose gap is more than
    ``tol_lat`` seconds from the recording's median, is matched again inside
    median +- ``tol_lat`` with ``min_agree`` lowered to 2.

    Parameters
    ----------
    tws : list of arrays
        Beat times of each window (s).
    tr : array
        Beat times of the reference (s).
    clock_offsets : array
        Offset of each window implied by the two device clocks (s).

    Returns
    -------
    results : list of [result, pairs]
        As from ``sync_window``, with ``method`` added: ``ibi_L20``, ``ibi_L10``,
        ``ibi_L6`` (with ``_clockband`` when found in pass 2), ``unsolved`` or
        ``rejected_far_from_clock``.
    median_gap : float
        The recording's median clock gap after pass 1 (s).
    """
    results = []
    for tw in tws:
        r, pairs = sync_window(tw, tr, **kw)
        r["method"] = "ibi_L%d" % r["L"] if r["ok"] else "unsolved"
        results.append([r, pairs])

    clock = np.asarray(clock_offsets, float)
    gap = np.array([r["offset"] - c if r["ok"] else np.nan for (r, _), c in zip(results, clock)])
    median_gap = np.nan
    if np.isfinite(gap).sum() >= 3:
        median_gap = float(np.nanmedian(gap))
        for k, tw in enumerate(tws):
            r = results[k][0]
            if r["ok"] and abs(gap[k] - median_gap) <= tol_lat:
                continue
            was_ok = r["ok"]
            r2, pairs2 = sync_window(tw, tr, min_agree=2, lo=clock[k] + median_gap - tol_lat,
                                     hi=clock[k] + median_gap + tol_lat, **kw)
            if r2["ok"]:
                r2["method"] = "ibi_L%d_clockband" % r2["L"]
                results[k] = [r2, pairs2]
            else:
                r["method"] = "rejected_far_from_clock" if was_ok else "unsolved"
                r["ok"] = False
    return results, median_gap


def convert_offset(offset, fs_ref=500.0, fs_win=128.0, to="end"):
    """Write the same sample-to-sample alignment in the other time-stamp convention.

    Going from start-of-sample to end-of-sample stamps adds 1 / fs_ref - 1 / fs_win
    (-5.8125 ms for 500 Hz and 128 Hz).
    """
    d = 1.0 / fs_ref - 1.0 / fs_win
    return offset + d if to == "end" else offset - d


# --------------------------------------------------------------------------------------
# Gap-tolerant beat matching around a prediction from neighbouring windows
# --------------------------------------------------------------------------------------

def band_candidates(tw, tr, off_pred, band=1.5, tol=0.010, k=2):
    """Best constant-offset alignments inside off_pred +- band.

    A window beat is paired when a reference beat lies within ``tol`` of where it lands
    at that offset. Every window beat is compared with every reference beat in the band,
    so no run of consecutive clean beats is needed.

    Returns up to ``k`` candidates, best first, as (beats paired, offset). A candidate
    closer than 50 ms to a better one is skipped.
    """
    i0 = np.searchsorted(tr, tw + off_pred - band - tol)
    i1 = np.searchsorted(tr, tw + off_pred + band + tol)
    parts = [tr[a:b] - t for t, a, b in zip(tw, i0, i1) if b > a]
    if not parts:
        return []
    deltas = np.sort(np.concatenate(parts))
    count = np.searchsorted(deltas, deltas + 2 * tol, side="right") - np.arange(len(deltas))
    out = []
    for j in np.argsort(-count, kind="stable"):
        c = float(np.median(deltas[j:j + count[j]]))
        if all(abs(c - o) > 0.05 for _, o in out):
            out.append((int(count[j]), c))
        if len(out) == k:
            break
    return out


def band_score(tw, tr, off_pred, band=1.5, tol=0.010):
    """Best constant-offset alignment inside off_pred +- band, as (beats paired, offset)."""
    c = band_candidates(tw, tr, off_pred, band, tol, 1)
    return c[0] if c else (0, np.nan)


def refine_from_neighbours(tw, tr, off_pred, band=1.5, step=3.7, reach=400.0, margin=1.5, tol=0.005):
    """Locate a window that has no IBI solution, starting from a predicted offset.

    ``off_pred`` is the window's offset predicted from the clock gap of the nearest
    synchronised windows in the same recording. The best constant-offset alignment inside
    off_pred +- ``band`` (see ``band_candidates``) is compared with

    (a) the same search in decoy bands elsewhere in the recording, every ``step`` seconds
        out to ``reach`` seconds either side (bands within 8 s of the prediction are
        skipped), and
    (b) the next-best alignment inside the band, which is usually one beat away.

    ``tol`` is the coincidence tolerance. 5 ms separates the true alignment from a
    one-beat shift far better than 10 ms when the heart rate is steady. With tol = 5 ms
    and margin = 1.5, the rule accepted 9,166 of 9,630 degraded copies of solved
    after-exercise windows (25 to 55% of true beats kept, 10 to 55% of detections false),
    and none of the accepted offsets was wrong (see checks.py).

    Returns a dict with ``status``:

    * ``"neighbour_refined"``: more beats than every decoy band and at least ``margin``
      times the next-best alignment;
    * ``"within_one_beat"``: more beats than every decoy band only;
    * ``"not_synchronised"``: otherwise;

    and ``score``, ``next_best``, ``best_decoy``, ``n_decoys``, ``fit`` and ``pairs``
    (the last two as from ``evaluate`` at the best alignment).
    """
    out = dict(status="not_synchronised", score=0, next_best=0, best_decoy=0, n_decoys=0, fit=None, pairs=None)
    cands = band_candidates(tw, tr, off_pred, band, tol, k=2)
    if not cands:
        return out
    score, c = cands[0]
    next_best = cands[1][0] if len(cands) > 1 else 0

    decoys = []
    for shift in np.arange(-reach, reach + 0.1, step):
        o = off_pred + shift
        if abs(shift) < 8 or o - band < 5 or o + band + 30 > tr[-1] - 5:
            continue
        decoys.append(band_score(tw, tr, o, band, tol)[0])

    fit, pairs = evaluate(tw, tr, c)
    out.update(score=score, next_best=next_best, best_decoy=int(max(decoys)) if decoys else 0,
               n_decoys=len(decoys), fit=fit, pairs=pairs)
    if decoys and np.isfinite(fit["offset"]) and score > max(decoys):
        out["status"] = "neighbour_refined" if score >= margin * next_best else "within_one_beat"
    return out
