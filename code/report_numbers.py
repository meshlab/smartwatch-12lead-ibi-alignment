#!/usr/bin/env python3
"""Print the numbers quoted in the Results section of the report, computed from the dataset.

The numbers from the controls and robustness checks are printed by checks.py and
control_synthetic.py.

Usage
-----
    python report_numbers.py <dataset_dir> [output.txt]

The default output is ../results/report_numbers.txt (the text is also printed).
Takes about one minute.
"""
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import sync_pipeline as sp
from run_alignment import (CONV, FS_REF, FS_WATCH, REFERENCE_LEAD, WINDOW_S, align_dataset, read_signal,
                           watch_beat_weight)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT = os.path.join(HERE, "..", "results", "report_numbers.txt")
OVERLAY_WINDOW = "P11_watch_05_post_exercise"      # the window drawn in Figure 4
OVERLAY_SPAN = (8.0, 14.0)                         # seconds of the window that are drawn


def pooled_drift(table, pairs, n_boot=4000, seed=3, weight=watch_beat_weight):
    """Pooled within-window slope of per-beat offsets (ppm).

    Each window's paired beats are centred in time and in offset, and one least-squares
    slope is fitted to all of them. Beats are weighted by ``weight`` (a function of their
    time in the window; None for equal weights). The standard error comes from resampling
    participants.

    Returns the estimate, its standard error, the number of beats, and the slope of each
    participant.
    """
    T, O, G, Wt = [], [], [], []
    for w, p in zip(table.watch_record, table.participant):
        tp, op = pairs[w]
        if tp is not None and len(tp) >= 5:
            wt = np.ones(len(tp)) if weight is None else np.asarray(weight(tp), float)
            T.append(tp - (wt * tp).sum() / wt.sum())
            O.append(op - (wt * op).sum() / wt.sum())
            Wt.append(wt)
            G.append(np.full(len(tp), p, dtype=object))
    T, O, G, Wt = map(np.concatenate, (T, O, G, Wt))
    groups = pd.unique(G)
    sxy = np.array([(Wt[G == g] * T[G == g] * O[G == g]).sum() for g in groups])
    sxx = np.array([(Wt[G == g] * T[G == g] ** 2).sum() for g in groups])
    rng = np.random.default_rng(seed)
    boot = [sxy[i].sum() / sxx[i].sum() for i in rng.integers(0, len(groups), (n_boot, len(groups)))]
    return 1e6 * sxy.sum() / sxx.sum(), 1e6 * np.std(boot), len(T), pd.Series(1e6 * sxy / sxx, index=groups)


# Edges (s) of the bins for the mean per-beat offset by time in the window: the first second is
# kept apart from the rest because watch beats there are timed less well.
TIME_BINS = np.array([0.3, 1.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0])


def binned_offsets(table, pairs, edges=TIME_BINS, n_boot=4000, seed=5, weight=watch_beat_weight):
    """Mean per-beat offset (ms) by time in the window, pooled over windows.

    Each window's per-beat offsets are centred on their weighted mean. Beats are then averaged,
    with equal weights, within each time bin. The 95% interval of each bin comes from resampling
    participants, so it allows for beats of one window and one participant being alike.

    Returns a table with one row per bin (from_s, to_s, beats, mean_ms, sd_ms, lo_ms, hi_ms) and
    the weighted mean time of a beat (s), which is where the pooled drift line crosses zero.
    """
    nb = len(edges) - 1
    groups = list(pd.unique(table.participant))
    S, N = np.zeros((len(groups), nb)), np.zeros((len(groups), nb))
    Q = np.zeros(nb)
    tw_sum = w_sum = 0.0
    for w, p in zip(table.watch_record, table.participant):
        tp, op = pairs[w]
        if tp is None or len(tp) < 5:
            continue
        wt = np.ones(len(tp)) if weight is None else np.asarray(weight(tp), float)
        o = 1e3 * (op - (wt * op).sum() / wt.sum())
        tw_sum, w_sum = tw_sum + (wt * tp).sum(), w_sum + wt.sum()
        idx = np.digitize(tp, edges) - 1
        ok = (idx >= 0) & (idx < nb)
        g = groups.index(p)
        np.add.at(S[g], idx[ok], o[ok])
        np.add.at(N[g], idx[ok], 1)
        np.add.at(Q, idx[ok], o[ok] ** 2)
    n, mean = N.sum(0), S.sum(0) / N.sum(0)
    rng = np.random.default_rng(seed)
    boot = np.array([S[i].sum(0) / N[i].sum(0) for i in rng.integers(0, len(groups), (n_boot, len(groups)))])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    out = pd.DataFrame({"from_s": edges[:-1], "to_s": edges[1:], "beats": n.astype(int), "mean_ms": mean,
                        "sd_ms": np.sqrt(Q / n - mean ** 2), "lo_ms": lo, "hi_ms": hi})
    return out, tw_sum / w_sum


def refinement_shift(table, details):
    """How far the parabolic refinement moves each watch beat: refined time minus the time of
    the largest sample (ms), for the paired beats of the windows without a step. The largest
    sample is the sample nearest the refined time."""
    shift = []
    for r in table.itertuples():
        if isinstance(getattr(r, "step_kind", None), str):
            continue
        tp, _ = details["pairs"][r.watch_record]
        if tp is None:
            continue
        whole = (np.round((tp - 1.0 / FS_WATCH) * FS_WATCH) + 1.0) / FS_WATCH
        shift.append(1e3 * (tp - whole))
    return np.concatenate(shift)


def rejected_detections(dataset_dir, table):
    """Detections rejected because the largest sample within 40 ms of the detection is not a
    local maximum (see sync_pipeline.rpeak_times). Returns, for the watch windows and for
    lead I of the 12-lead recordings: detections, rejected detections, records with a
    rejected detection, records."""
    out = {}
    records = (("watch", table[["participant", "watch_record"]].values, FS_WATCH, None),
               ("12-lead", table.drop_duplicates("reference_record")[["participant", "reference_record"]].values,
                FS_REF, REFERENCE_LEAD))
    for name, recs, fs, lead in records:
        total = rejected = touched = 0
        for participant, record in recs:
            x = read_signal(dataset_dir, participant, record, lead)
            n_all, n_kept = len(sp.rpeak_times(x, fs, reject=False)), len(sp.rpeak_times(x, fs))
            total += n_all
            rejected += n_all - n_kept
            touched += n_all > n_kept
        out[name] = (total, rejected, touched, len(recs))
    return out


def overlay_distances(table, details, window=OVERLAY_WINDOW, span=OVERLAY_SPAN):
    """Median distance (ms) from each watch beat in ``span`` to the nearest 12-lead beat,
    at the published offset and at the IBI offset."""
    row = table.set_index("watch_record").loc[window]
    fit = details["fits"][window]
    tw, tr = details["beats_watch"][window], details["beats_ref"][row.reference_record]
    sel = tw[(tw > span[0]) & (tw < span[1])]
    out = {}
    for name, x in (("published", tr - (row.published_offset_s + CONV)),
                    ("ibi", (tr - fit["offset"]) / (1 + fit["slope"]))):
        out[name] = 1e3 * float(np.median([np.abs(x - b).min() for b in sel]))
    return len(sel), out


def main(dataset_dir, out_txt):
    table, details = align_dataset(dataset_dir)
    buf = io.StringIO()

    def say(text=""):
        print(text)
        buf.write(text + "\n")

    pd.set_option("display.width", 200)
    ibi = table.sync_status == "ibi_matching"
    reliable = table.published_alignment_reliable

    say("WINDOWS")
    say("  total %d; synchronised by IBI matching %d; by the gap-tolerant fallback %d; not synchronised %d"
        % (len(table), ibi.sum(), (table.sync_status == "neighbour_refined").sum(),
           (~table.sync_status.isin(["ibi_matching", "neighbour_refined"])).sum()))
    say("  IBI run length used: " + ", ".join("%d IBIs: %d" % (int(k), v) for k, v in
                                               table.ibi_run_length[ibi].value_counts().sort_index(ascending=False).items()))
    say("  published flags: reliable %d, unreliable %d (of which clock-based %d)"
        % (reliable.sum(), (~reliable).sum(), ((~reliable) & (table.published_align_method == "clock_median_latency")).sum()))

    say("\nAGREEMENT ON WINDOWS FLAGGED RELIABLE (IBI offset minus published offset)")
    d = table.ibi_minus_published_ms[reliable & ibi]
    say("  windows %d of %d; mean %.2f ms, median %.2f ms, SD %.2f ms, largest %.2f ms"
        % (len(d), reliable.sum(), d.mean(), d.median(), d.std(), d.abs().max()))
    for k in (1, 2, 4, 6, 7):
        say("  within %d ms: %d (%.1f%%)" % (k, (d.abs() <= k).sum(), 100 * (d.abs() <= k).mean()))
    say("  absolute difference: median %.2f ms; 90%% of windows within %.2f ms, 95%% within %.2f ms, 99%% within %.2f ms"
        % tuple(np.percentile(d.abs(), [50, 90, 95, 99])))
    stepped = table.first_stage_offset_s.notna()
    S = table[stepped & reliable & ibi]
    say("  second stage: %d of these windows have a step in the sample timeline and two offsets. The published offset is "
        "compared with the offset of the part that holds more of the paired beats: the part after the step in %d, the part "
        "before it in %d (%s)" % (len(S), (S.compared_part == "after").sum(), (S.compared_part == "before").sum(),
                                  ", ".join(S.watch_record[S.compared_part == "before"])))
    longer = np.where(S.step_time_s < WINDOW_S / 2, "after", "before")
    say("    the part with more paired beats is also the longer part of the window in %d of %d; paired beats before / after "
        "the step: %s" % ((longer == S.compared_part).sum(), len(S),
                          ", ".join("%d / %d" % (a, b) for a, b in zip(S.beats_before_step, S.beats_after_step))))
    alternatives = (("the offset of the part after the step", table.ibi_offset_s),
                    ("the offset of the part before the step", table.ibi_offset_before_step_s),
                    ("the single first-stage offset", table.first_stage_offset_s))
    for name, column in alternatives:
        d1 = d.copy()
        d1[S.index] = 1e3 * (column - table.published_offset_s)[S.index]
        say("    with %s in those windows instead: mean %.2f ms, SD %.2f ms, largest %.2f ms, within 1 ms %d, within 2 ms %d"
            % (name, d1.mean(), d1.std(), d1.abs().max(), (d1.abs() <= 1).sum(), (d1.abs() <= 2).sum()))
    q = table.residual_sd_ms[ibi]
    say("  scatter of paired beats about the fitted line: median %.2f ms (interquartile range %.2f to %.2f)"
        % (q.median(), q.quantile(0.25), q.quantile(0.75)))

    say("\nWINDOWS FLAGGED UNRELIABLE")
    U = table[~reliable].copy()
    U["outcome"] = np.where(U.sync_status != "ibi_matching", "no IBI solution",
                            np.where(U.ibi_minus_published_ms.abs() <= 10, "within 10 ms", "differ"))
    say(pd.crosstab(U.published_align_method, U.outcome, margins=True).to_string())
    differ = U[U.outcome == "differ"].copy()
    paired_pub, under_pub = [], []
    for _, u in differ.iterrows():
        fit, _ = sp.evaluate(details["beats_watch"][u.watch_record], details["beats_ref"][u.reference_record],
                             u.published_offset_s + CONV, weight=watch_beat_weight)
        paired_pub.append(fit["n_inl"])
        under_pub.append(fit["n_ref"])
    differ["difference_s"] = differ.ibi_offset_s - differ.published_offset_s
    differ["paired_at_ibi"] = differ.beats_paired.astype(int).astype(str) + " of " + differ.beats_12lead.astype(int).astype(str)
    differ["paired_at_published"] = ["%d of %d" % (a, b) for a, b in zip(paired_pub, under_pub)]
    say("\n  windows where the two offsets differ by more than 10 ms (line-fit counts):")
    cols = ["watch_record", "published_align_method", "published_offset_s", "ibi_offset_s", "difference_s",
            "paired_at_ibi", "paired_at_published"]
    say(differ.sort_values(["published_align_method", "watch_record"])[cols].round(3).to_string(index=False))
    say("  more beats pair at the IBI offset in %d of %d"
        % ((differ.beats_paired.values > np.array(paired_pub)).sum(), len(differ)))
    for method, g in differ.groupby(differ.published_align_method.str.startswith("xcorr")):
        say("  %s: %d windows, |difference| %.2f to %.2f s"
            % ("signal-derived" if method else "clock-based", len(g), g.difference_s.abs().min(), g.difference_s.abs().max()))

    say("\nWINDOWS WITHOUT AN IBI SOLUTION (constant-offset counts at 5 ms)")
    F = table[~ibi].copy()
    F["difference_s"] = F.ibi_offset_s - F.published_offset_s
    say(F[["watch_record", "sync_status", "published_align_method", "published_offset_s", "ibi_offset_s", "difference_s",
           "beats_12lead", "neighbour_score", "neighbour_next_best", "neighbour_best_decoy", "residual_sd_ms"]]
        .round(3).to_string(index=False))

    say("\nSIGNAL-DERIVED PUBLISHED OFFSETS THAT DIFFER, IN BEAT INTERVALS")
    say("  difference (IBI or fallback offset minus published offset) divided by the median 12-lead beat interval under the window")
    signal_derived = table[~reliable & table.published_align_method.str.startswith("xcorr")
                           & ((table.ibi_offset_s - table.published_offset_s).abs() > 0.010)]
    for _, u in signal_derived.sort_values("watch_record").iterrows():
        tr = details["beats_ref"][u.reference_record]
        start = details["fits"][u.watch_record]["offset"]
        interval = float(np.median(np.diff(tr[(tr > start) & (tr < start + 30.0)])))
        difference = u.ibi_offset_s - u.published_offset_s
        say("  %-27s %-18s %+.3f s = %+.2f intervals of %.3f s"
            % (u.watch_record, u.sync_status, difference, difference / interval, interval))

    say("\nTWO COUNTS OF PAIRED BEATS (IBI-synchronised windows)")
    gap = []
    for _, r in table[ibi].iterrows():
        fit = details["fits"][r.watch_record]
        constant, _ = sp.band_score(details["beats_watch"][r.watch_record], details["beats_ref"][r.reference_record],
                                    fit["offset"] + 15.0 * fit["slope"], band=0.02, tol=0.005)
        gap.append(constant - r.beats_paired)
    gap = np.array(gap)
    say("  constant-offset count (watch beats within 5 ms of a 12-lead beat, at the best constant offset within 20 ms of the "
        "fitted line) minus line-fit count (12-lead beats with a watch beat within 10 ms of the line):")
    say("  equal in %d, within one beat in %d of %d windows (%.1f%%), range %+d to %+d"
        % ((gap == 0).sum(), (np.abs(gap) <= 1).sum(), len(gap), 100.0 * (np.abs(gap) <= 1).mean(), gap.min(), gap.max()))

    say("\nDRIFT WITHIN A WINDOW (IBI-synchronised windows; standard errors from resampling participants)")
    T = table[ibi]
    pairs = details["pairs_second_stage"]                    # steps in the sample timeline taken out
    est, se, n, by_participant = pooled_drift(T, pairs)
    say("  all: %.1f +- %.1f ppm over %d paired beats; %.2f ms over 30 s" % (est, se, n, est * 30e-3))
    e1, s1, _, _ = pooled_drift(T, details["pairs"])
    say("  before the second stage, with the steps left in the per-beat offsets: %.1f +- %.1f ppm" % (e1, s1))
    lowest = by_participant.idxmin()
    e2, s2, _, _ = pooled_drift(T[T.participant != lowest], pairs)
    say("  most negative participant %s: %.1f ppm; without that participant: %.1f +- %.1f ppm"
        % (lowest, by_participant.min(), e2, s2))
    for cond in ("pre_exercise", "post_exercise"):
        e, s, _, _ = pooled_drift(T[T.condition == cond], pairs)
        say("  %s: %.1f +- %.1f ppm" % (cond, e, s))
    say("  median across participants %.1f ppm; negative in %d of %d"
        % (by_participant.median(), (by_participant < 0).sum(), len(by_participant)))
    for t0 in (1, 2, 4):
        late = {w: (pairs[w][0][pairs[w][0] >= t0], pairs[w][1][pairs[w][0] >= t0]) for w in T.watch_record}
        e, s_, _, _ = pooled_drift(T, late)
        say("  leaving out watch beats in the first %d s of each window: %.1f +- %.1f ppm" % (t0, e, s_))
    e, s_, _, _ = pooled_drift(T, pairs, weight=None)
    say("  with equal weights for all beats: %.1f +- %.1f ppm" % (e, s_))

    say("\nPARABOLIC REFINEMENT OF THE WATCH R-PEAK (IBI-synchronised windows without a step)")
    shift = refinement_shift(T, details)
    say("  refined time minus the time of the largest sample: SD %.2f ms, range %.2f to %.2f ms over %d beats; one sample is %.2f ms"
        % (shift.std(), shift.min(), shift.max(), len(shift), 1e3 / FS_WATCH))
    say("  the scatter of paired beats with and without the refinement is in checks.txt (scatter check)")

    say("\nDETECTIONS REJECTED BECAUSE THE LARGEST SAMPLE WITHIN 40 MS IS NOT A LOCAL MAXIMUM")
    for name, (total, rejected, touched, n) in rejected_detections(dataset_dir, table).items():
        say("  %s: %d of %d detections (%.2f%%), in %d of %d %s"
            % (name, rejected, total, 100.0 * rejected / total, touched, n, "windows" if name == "watch" else "recordings"))

    say("\nMEAN PER-BEAT OFFSET BY TIME IN THE WINDOW (ms, about each window's weighted mean; steps in the sample")
    say("timeline taken out; 95% interval from resampling participants)")
    bins, _ = binned_offsets(T, pairs)
    say("  time in window (s)   beats    mean      SD    95% interval")
    for r in bins.itertuples():
        say("  %5.1f to %4.1f        %6d  %+6.3f  %6.3f   %+.3f to %+.3f" % (r.from_s, r.to_s, r.beats, r.mean_ms, r.sd_ms, r.lo_ms, r.hi_ms))

    say("\nCLOCK GAP (position of the window's first sample minus the offset implied by the device clocks)")
    gm = T.groupby("reference_record").clock_gap_s.median()
    say("  by recording: median %.2f s, lowest %.2f s, highest %.2f s; above 10 s in %d of %d recordings"
        % (gm.median(), gm.min(), gm.max(), (gm.abs() > 10).sum(), len(gm)))
    S = T.sort_values(["reference_record", "clock_offset_s"]).copy()
    S["step"] = S.groupby("reference_record").clock_gap_s.diff()
    say("  changes between consecutive windows: SD %.2f s once changes above 1 s are set aside" % S.step[S.step.abs() <= 1].std())
    for _, r in S[S.step.abs() > 2].iterrows():
        say("  step of %+.2f s arriving at %s" % (r.step, r.watch_record))

    say("\nFIGURE 4 (%s, %g to %g s of the window)" % (OVERLAY_WINDOW, *OVERLAY_SPAN))
    n_beats, dist = overlay_distances(table, details)
    say("  %d watch beats; median distance to the nearest 12-lead beat: %.1f ms at the published offset, %.1f ms at the IBI offset"
        % (n_beats, dist["published"], dist["ibi"]))

    say("\nASSUMPTION ABOUT THE ACQUISITION OF SAMPLES (change in every offset, 12-lead time minus watch time)")
    half_watch, half_ref = 0.5e3 / FS_WATCH, 0.5e3 / FS_REF
    say("  a sample that is the mean of the signal over the preceding sample period is timed half a period late: "
        "%.2f ms for the watch, %.2f ms for the 12-lead recorder" % (half_watch, half_ref))
    for watch_mean, ref_mean in ((False, False), (True, False), (False, True), (True, True)):
        say("  watch %-14s 12-lead %-14s %+.1f ms"
            % ("mean," if watch_mean else "instantaneous,", "mean:" if ref_mean else "instantaneous:",
               watch_mean * half_watch - ref_mean * half_ref))

    os.makedirs(os.path.dirname(os.path.abspath(out_txt)), exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print("\nwritten:", os.path.abspath(out_txt))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT)
