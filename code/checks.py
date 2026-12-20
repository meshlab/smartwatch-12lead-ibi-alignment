#!/usr/bin/env python3
"""Controls and robustness checks quoted in the report.

Usage
-----
    python checks.py <dataset_dir> [output.txt] [--only name,name,...]

Checks (names for --only):

    dataset        the dataset's files against its published SHA-256 checksums, the number and
                   length of its records, and how the watch labelled the windows that needed
                   the fallback
    mismatched     every window matched against another participant's recording, where no
                   true match exists: how many does IBI matching falsely accept?
    degraded       the gap-tolerant fallback on degraded copies of windows whose offset is
                   known from IBI matching
    leave_one_out  each IBI-synchronised window recovered from its neighbours by the fallback
    leads          12-lead beats taken from lead II and V5 instead of lead I
    fiducial       the downward QRS deflection timed instead of the R-peak, in recordings
                   where it is the larger deflection in lead I
    steps          steps in the per-beat offsets within a window (a line against a line
                   with one step), how often they occur, the drift estimate with and without
                   those windows, and the distribution of the drift rate across windows
    step_times     when each step occurs between its two R-peaks: a 68% and a 95% interval from
                   the timing of four segments of the beat against lead I, calibrated within the
                   window; also written to ../results/step_times.csv
    step_origin    a search for a cut in the 12-lead signal and in the watch signal at each step,
                   with the share of cuts made at known times that the search finds
    clock_rate     rate of the 12-lead timeline against the watch's clock stamps across the
                   windows of a recording
    interruptions  changes of the clock gap of 2 s or more between windows, and transients
                   and flat stretches in the 12-lead signal
    window_start   timing error of a watch beat against its time in the window, and the
                   weights that follow from it
    subsample      timing error of a beat against the position of its R-peak within the
                   sample period, for the watch and for the 12-lead signal
    weights        the whole alignment repeated with equal weights for all watch beats
    scatter        scatter of the paired beats about the fit, on one definition, by group of
                   windows, and with whole-sample watch times
    beat_differences  R-peak time differences that remain after alignment with the published
                   offsets and with the IBI offsets, and the 2 ms grid of the published offsets
    correlation    the offset that maximises the correlation of the watch signal with lead I,
                   against the offset given by the R-peaks
    reliability_rule  the published rule that the R-peak offset must lie within 4 ms of the
                   unrefined correlation lag, examined with a reproduction of that lag

The default output is ../results/checks.txt (the text is also printed).
All checks together take about eighteen minutes.
"""
import io
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import wfdb
from scipy import stats

import step_location as sl
import sync_pipeline as sp
from run_alignment import (CONV, FS_REF, FS_WATCH, REFERENCE_LEAD, WINDOW_S, align_dataset, read_signal,
                           watch_beat_weight)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT = os.path.join(HERE, "..", "results", "checks.txt")
ALL = ("dataset", "mismatched", "degraded", "leave_one_out", "leads", "fiducial", "steps", "step_times", "step_origin",
       "clock_rate", "interruptions", "window_start", "subsample", "weights", "scatter", "beat_differences", "correlation",
       "reliability_rule")


def check_dataset(dataset_dir, table, say):
    """The dataset's files against its published checksums, the number and length of its records,
    and how the watch labelled the windows that needed the fallback."""
    import hashlib
    listed = os.path.join(dataset_dir, "SHA256SUMS.txt")
    if os.path.exists(listed):
        n = present = matches = 0
        with open(listed, encoding="utf-8") as f:
            for line in f:
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                digest, name = parts[0], parts[1].strip().lstrip("*")
                n += 1
                file_path = os.path.join(dataset_dir, *name.split("/"))
                if not os.path.exists(file_path):
                    continue
                present += 1
                h = hashlib.sha256()
                with open(file_path, "rb") as g:
                    for block in iter(lambda: g.read(1 << 20), b""):
                        h.update(block)
                matches += h.hexdigest() == digest.lower()
        say("  files listed in SHA256SUMS.txt: %d; present %d; SHA-256 checksum matches %d" % (n, present, matches))
    else:
        say("  SHA256SUMS.txt is not in the dataset folder, so the checksums were not checked")
    recordings = table.drop_duplicates("reference_record")
    seconds = np.array([recording_seconds(dataset_dir, r.participant, r.reference_record) for r in recordings.itertuples()])
    say("  participants %d; watch windows %d; 12-lead recordings %d, %.0f to %.0f s long (median %.0f s)"
        % (table.participant.nunique(), len(table), len(recordings), seconds.min(), seconds.max(), np.median(seconds)))
    labels = pd.read_csv(os.path.join(dataset_dir, "watch_windows.csv")).set_index("watch_record").device_rhythm_classification
    status = table.set_index("watch_record").sync_status
    poor = labels.index[labels == "INCONCLUSIVE_POOR_SIGNAL"]
    say("  windows that the watch labelled INCONCLUSIVE_POOR_SIGNAL: %d; synchronised by IBI matching %d, by the fallback %d"
        % (len(poor), (status.loc[poor] == "ibi_matching").sum(), (status.loc[poor] == "neighbour_refined").sum()))
    fallback = table[table.sync_status == "neighbour_refined"]
    say("  windows located by the fallback: %d; recorded after exercise %d; labelled INCONCLUSIVE_POOR_SIGNAL by the watch %d"
        % (len(fallback), (fallback.condition == "post_exercise").sum(),
           (labels.loc[fallback.watch_record] == "INCONCLUSIVE_POOR_SIGNAL").sum()))
    for r in fallback.itertuples():
        say("    %s: %s" % (r.watch_record, labels.loc[r.watch_record]))


def window_centre_offset(fit):
    """Offset of the fitted line at the middle of the window (end-of-sample convention)."""
    return fit["offset"] + 15.0 * fit["slope"]


def predict_from_neighbours(table, watch_record):
    """Offset of a window predicted from the clock gap of the nearest IBI-synchronised
    windows before and after it in the same recording, leaving the window itself out."""
    row = table.set_index("watch_record").loc[watch_record]
    g = table[(table.reference_record == row.reference_record) & (table.sync_status == "ibi_matching")
              & (table.watch_record != watch_record)]
    before = g[g.clock_offset_s < row.clock_offset_s].sort_values("clock_offset_s")
    after = g[g.clock_offset_s > row.clock_offset_s].sort_values("clock_offset_s")
    gaps = ([before.clock_gap_s.iloc[-1]] if len(before) else []) + ([after.clock_gap_s.iloc[0]] if len(after) else [])
    return row.clock_offset_s + float(np.mean(gaps)) + CONV if gaps else None


# --------------------------------------------------------------------------------------

def check_mismatched(table, details, say):
    """IBI matching of every window against the same-condition recording of the next participant."""
    participants = sorted(table.participant.unique())
    nxt = {p: participants[(i + 1) % len(participants)] for i, p in enumerate(participants)}
    accepted = []
    for ref, g in table.groupby("reference_record", sort=True):
        other = nxt[ref[:3]] + ref[3:]
        results, _ = sp.sync_recording([details["beats_watch"][w] for w in g.watch_record],
                                       details["beats_ref"][other], g.clock_offset_s.values, weight=watch_beat_weight)
        accepted += [(w, r["method"]) for (r, _), w in zip(results, g.watch_record) if r["ok"]]
    say("  falsely accepted: %d of %d" % (len(accepted), len(table)))
    for w, method in accepted:
        say("    %s (%s)" % (w, method))


def degrade(tw_true, keep_frac, false_frac, jitter, rng):
    """A degraded copy of a window's true beats: beats are dropped in bursts (mean run of
    three kept beats) until ``keep_frac`` remain, each kept beat is jittered, and uniformly
    placed false detections are added until they make up ``false_frac`` of the total."""
    n = len(tw_true)
    p_stay_on = 1 - 1 / 3.0
    p_stay_off = 1 - (1 - p_stay_on) * keep_frac / max(1e-9, 1 - keep_frac)
    p_stay_off = min(max(p_stay_off, 0), 0.98)
    on = np.zeros(n, bool)
    state = rng.random() < keep_frac
    for i in range(n):
        on[i] = state
        state = (rng.random() < p_stay_on) if state else not (rng.random() < p_stay_off)
    kept = tw_true[on] + jitter * rng.standard_normal(on.sum())
    n_false = int(round(false_frac / max(1e-9, 1 - false_frac) * len(kept)))
    return np.sort(np.concatenate([kept, rng.uniform(0.2, 29.8, n_false)]))


def check_degraded(table, details, say, n_copies=30, seed=2026):
    """The fallback on degraded copies of IBI-synchronised after-exercise windows.

    Each copy keeps 25 to 55% of the true beats (jitter SD 2.3 ms), has 10 to 55% false
    detections, and starts from a prediction up to 1 s from the true offset.
    """
    rng = np.random.default_rng(seed)
    T = table.sort_values(["reference_record", "clock_offset_s"])
    T = T[(T.sync_status == "ibi_matching") & (T.condition == "post_exercise")]
    rows = []
    for _, r in T.iterrows():
        tw0, tr = details["beats_watch"][r.watch_record], details["beats_ref"][r.reference_record]
        c_true = window_centre_offset(details["fits"][r.watch_record])
        j = np.clip(np.searchsorted(tr, tw0 + c_true), 1, len(tr) - 1)
        near = np.where(np.abs(tr[j - 1] - tw0 - c_true) <= np.abs(tr[j] - tw0 - c_true), j - 1, j)
        tw_true = tw0[np.abs(tr[near] - tw0 - c_true) <= 0.015]
        for _ in range(n_copies):
            tw = degrade(tw_true, rng.uniform(0.25, 0.55), rng.uniform(0.10, 0.55), 0.0023, rng)
            off_pred = c_true + rng.uniform(-1.0, 1.0)
            cands = sp.band_candidates(tw, tr, off_pred, tol=0.005, k=2)
            out = sp.refine_from_neighbours(tw, tr, off_pred, weight=watch_beat_weight)
            best = cands[0][0] if cands else 0
            nxt = cands[1][0] if len(cands) > 1 else 0
            rows.append(dict(correct=bool(cands and abs(cands[0][1] - c_true) < 0.03),
                             margin_ok=best >= 1.5 * max(nxt, 1), status=out["status"]))
    C = pd.DataFrame(rows)
    say("  copies: %d, from %d windows" % (len(C), len(T)))
    say("  top alignment is the true one: %d (%.2f%%)" % (C.correct.sum(), 100 * C.correct.mean()))
    full = C.status == "neighbour_refined"
    say("  accepted by the full rule (decoy bands and 1.5 margin): %d (%.1f%%); wrong among them: %d"
        % (full.sum(), 100 * full.mean(), (full & ~C.correct).sum()))
    say("  passing the 1.5 margin alone: %d (%.1f%%); wrong among them: %d"
        % (C.margin_ok.sum(), 100 * C.margin_ok.mean(), (C.margin_ok & ~C.correct).sum()))


def check_leave_one_out(table, details, say):
    """Each IBI-synchronised window recovered by the fallback from its neighbours."""
    rows = []
    for _, r in table[table.sync_status == "ibi_matching"].iterrows():
        off_pred = predict_from_neighbours(table, r.watch_record)
        if off_pred is None:
            continue
        tw, tr = details["beats_watch"][r.watch_record], details["beats_ref"][r.reference_record]
        c_true = window_centre_offset(details["fits"][r.watch_record])
        cands = sp.band_candidates(tw, tr, off_pred, tol=0.005, k=1)
        out = sp.refine_from_neighbours(tw, tr, off_pred, weight=watch_beat_weight)
        rows.append(dict(watch_record=r.watch_record, reference_record=r.reference_record,
                         prediction_error_s=off_pred - c_true, status=out["status"],
                         hit=bool(cands and abs(cands[0][1] - c_true) < 0.03),
                         score=out["score"], next_best=out["next_best"], best_decoy=out["best_decoy"]))
    L = pd.DataFrame(rows)
    accepted = L.status == "neighbour_refined"
    say("  windows: %d" % len(L))
    say("  top alignment is the IBI offset: %d" % L.hit.sum())
    say("  accepted: %d; wrong among them: %d" % (accepted.sum(), (accepted & ~L.hit).sum()))
    say("  correct but not accepted: %d" % (L.hit & ~accepted).sum())
    miss = L[~L.hit]
    say("  misses (prediction error in s, status, beats paired at the selected offset, and the most paired in any "
        "decoy band; not_synchronised means that the decoy test was not passed):")
    for _, m in miss.iterrows():
        say("    %s  %+.2f  %s  paired %d, best decoy %d"
            % (m.watch_record, m.prediction_error_s, m.status, m.score, m.best_decoy))
    rest = L[~L.reference_record.isin(miss.reference_record)]
    say("  prediction error in the recordings without misses: SD %.2f s, largest %.2f s"
        % (rest.prediction_error_s.std(), rest.prediction_error_s.abs().max()))


def check_leads(dataset_dir, table, say, leads=("II", "V5")):
    """The alignment repeated with the 12-lead beats taken from another lead."""
    base = table.set_index("watch_record")
    base_ibi = base.sync_status == "ibi_matching"
    for lead in leads:
        other, _ = align_dataset(dataset_dir, reference_lead=lead)
        other = other.set_index("watch_record").loc[base.index]
        ibi = other.sync_status == "ibi_matching"
        both = ibi & base_ibi
        shift = 1e3 * (other.ibi_offset_s - base.ibi_offset_s)[both]
        by_rec = shift.groupby(base.reference_record[both]).median()
        say("  lead %s: IBI-synchronised %d (same windows as lead %s: %s); offset shift median %+.1f ms; "
            "per-recording median shift %+.1f to %+.1f ms"
            % (lead, ibi.sum(), REFERENCE_LEAD, bool((ibi == base_ibi).all()), shift.median(), by_rec.min(), by_rec.max()))


def check_fiducial(dataset_dir, table, say):
    """The downward QRS deflection timed in recordings where it is the larger one in lead I."""
    polarity = {}
    for ref, g in table.groupby("reference_record", sort=True):
        polarity[ref] = sp.lead_polarity(read_signal(dataset_dir, g.participant.iloc[0], ref, REFERENCE_LEAD), FS_REF)
    down = [r for r, p in polarity.items() if p == -1]
    say("  recordings with the larger deflection downward in lead %s: %d, from %d participants"
        % (REFERENCE_LEAD, len(down), len({r[:3] for r in down})))
    other, _ = align_dataset(dataset_dir, polarity=polarity)
    base = table.set_index("watch_record")
    other = other.set_index("watch_record").loc[base.index]
    sel = base.reference_record.isin(down)
    b_ibi, o_ibi = base.sync_status == "ibi_matching", other.sync_status == "ibi_matching"
    say("  windows in those recordings: %d; IBI-synchronised with R-peak timing %d, with downward timing %d"
        % (sel.sum(), (sel & b_ibi).sum(), (sel & o_ibi).sum()))
    both = sel & b_ibi & o_ibi
    shift = 1e3 * (other.ibi_offset_s - base.ibi_offset_s)[both]
    say("  offset with downward timing minus offset with R-peak timing: median %+.2f ms (|median| %.1f ms), over %d windows"
        % (shift.median(), abs(shift.median()), both.sum()))
    rel = both & base.published_alignment_reliable
    for name, t in (("R-peak", base), ("downward", other)):
        d = t.ibi_minus_published_ms[rel]
        say("  %s timing, difference from published offset on %d reliable windows: median %+.2f ms, SD %.2f ms"
            % (name, rel.sum(), d.median(), d.std()))
    for w in base.index[sel & (base.sync_status == "neighbour_refined")]:
        say("  %s, located by the fallback: watch beats paired %d with R-peak timing and %d with downward timing (%s); "
            "offset with downward timing minus offset with R-peak timing %+.1f ms"
            % (w, base.neighbour_score[w], other.neighbour_score[w], other.sync_status[w],
               1e3 * (other.ibi_offset_s[w] - base.ibi_offset_s[w])))


# --------------------------------------------------------------------------------------
# Steps in the per-beat offsets within a window

def per_beat_offsets(details, watch_record, reference_record):
    """Per-beat offsets of one window: watch beat times (s) and the offset of each beat's
    nearest 12-lead beat (12-lead time minus watch time, in ms about the window median).
    Beats more than 25 ms from the window's fitted line are left out."""
    return sp.per_beat_offsets(details["beats_watch"][watch_record], details["beats_ref"][reference_record],
                               details["fits"][watch_record])


def fit_line_and_step(t, o, min_side=6):
    """sync_pipeline.fit_line_and_step with the watch beats weighted by their time in the window."""
    return sp.fit_line_and_step(t, o, min_side, weight=watch_beat_weight)


def find_steps(table, details, n_null=1500, seed=11, min_beats=16):
    """Fit a line and a line with one step to the per-beat offsets of every IBI-synchronised
    window, and flag the windows where the step wins.

    The threshold on ``bic_gain`` is its 99.9th percentile over ``n_null`` simulated windows
    that have the beat times of a real window and white noise in place of the offsets.

    Returns a DataFrame (one row per window, with ``is_step``), the per-beat offsets of each
    window, and the threshold.
    """
    T = table[table.sync_status == "ibi_matching"]
    rows, offsets = [], {}
    for _, r in T.iterrows():
        t, o = per_beat_offsets(details, r.watch_record, r.reference_record)
        if len(t) < min_beats:
            continue
        offsets[r.watch_record] = (t, o)
        m = fit_line_and_step(t, o)
        m.update(watch_record=r.watch_record, reference_record=r.reference_record, participant=r.participant,
                 condition=r.condition, drift_se_ppm=r.drift_se_ppm)
        rows.append(m)
    M = pd.DataFrame(rows)
    threshold = sp.step_test_threshold([offsets[w][0] for w in M.watch_record], n_null, seed, weight=watch_beat_weight)
    M["is_step"] = M.bic_gain > threshold
    return M, offsets, threshold


def step_detection(M, offsets, threshold, sizes=(1.0, 1.5, 2.0, 3.0, 4.0, 6.0), n_trials=400, seed=5, among=None):
    """Share of injected steps that the step test finds, by step size (ms).

    Each trial takes a window without a step at random and lowers its per-beat offsets by
    the step size from a random beat onwards (at least six beats from either end).
    ``among`` limits the windows drawn from to the given watch records."""
    rng = np.random.default_rng(seed)
    free = M[~M.is_step & (M.watch_record.isin(among) if among is not None else True)].watch_record.values
    found = {}
    for size in sizes:
        hits = 0
        for _ in range(n_trials):
            t, o = offsets[free[rng.integers(len(free))]]
            k = rng.integers(6, len(t) - 5)
            hits += fit_line_and_step(t, o - size * (np.arange(len(t)) >= k))["bic_gain"] > threshold
        found[size] = hits / n_trials
    return found


def drift_distribution(M, core_limit=100.0):
    """Summary of the drift rate within a window (``slope_line``, ppm) across windows.

    ``core`` marks the windows without a step whose rate is within +-core_limit; ``mean`` is
    their precision-weighted mean. ``modes`` are the local maxima of a kernel density
    estimate of the core rates (scipy's default bandwidth), highest first, and
    ``main_modes`` those at least a tenth as high as the highest."""
    d, se = M.slope_line.values, M.slope_line_se.values
    core = ~M.is_step.values & (np.abs(d) <= core_limit)
    w = 1.0 / se[core] ** 2
    mean = float((w * d[core]).sum() / w.sum())
    grid = np.linspace(-core_limit, core_limit, 801)
    dens = stats.gaussian_kde(d[core])(grid)
    peak = np.where((dens[1:-1] > dens[:-2]) & (dens[1:-1] >= dens[2:]))[0] + 1
    peak = peak[np.argsort(-dens[peak])]
    modes, main_modes = grid[peak], grid[peak[dens[peak] >= 0.1 * dens[peak[0]]]]
    by_participant = []
    for _, g in M[core].groupby("participant"):
        wp = 1.0 / g.slope_line_se.values ** 2
        by_participant.append((wp * g.slope_line.values).sum() / wp.sum())
    return dict(core=core, mean=mean, modes=modes, main_modes=main_modes, by_participant=np.array(by_participant),
                within_2se=int((np.abs(d - mean) <= 2 * se).sum()), z_sd=float(((d[core] - mean) / se[core]).std()))


def recording_seconds(dataset_dir, participant, record):
    """Length of a 12-lead recording in seconds, from its header."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wfdb.rdheader(os.path.join(dataset_dir, participant, record)).sig_len / FS_REF


_change_across, _nearest_difference = sp.change_across, sp.nearest_difference


def check_steps(dataset_dir, table, details, say):
    """Steps in the per-beat offsets within a window, and what they do to the drift estimate."""
    from report_numbers import pooled_drift
    M, offsets, threshold = find_steps(table, details)
    S = M[M.is_step].sort_values("bic_gain", ascending=False)
    say("  windows tested: %d; BIC gain of the step model that 99.9%% of step-free simulated windows stay below: %.1f"
        % (len(M), threshold))
    say("  windows with a step: %d (expected by chance: %.1f); before exercise %d, after exercise %d; participants %d"
        % (len(S), 0.001 * len(M), (S.condition == "pre_exercise").sum(), (S.condition == "post_exercise").sum(),
           S.participant.nunique()))
    say("  published flags of the step windows: reliable %d of %d"
        % (table.set_index("watch_record").loc[S.watch_record].published_alignment_reliable.sum(), len(S)))
    flag = table.set_index("watch_record").published_alignment_reliable
    unreliable = M[~flag.loc[M.watch_record].values]
    say("  windows flagged unreliable: %d, of which tested %d; with a step %d; their largest BIC gain %.1f"
        % ((~flag).sum(), len(unreliable), unreliable.is_step.sum(), unreliable.bic_gain.max()))
    say("  if steps were as common among them as among the %d tested windows flagged reliable, expected: %.1f"
        % (len(M) - len(unreliable), len(unreliable) * (M.is_step.sum() - unreliable.is_step.sum()) / (len(M) - len(unreliable))))
    found_u = step_detection(M, offsets, threshold, sizes=(2.0, 4.0, 6.0), among=set(unreliable.watch_record))
    say("  share of injected steps that the test finds in the windows flagged unreliable: "
        + ", ".join("%.0f ms %.0f%%" % (size, 100 * share) for size, share in found_u.items()))
    say("  scatter of paired beats about the line, median: windows flagged unreliable %.2f ms, flagged reliable %.2f ms"
        % (unreliable.sd_line.median(), M[flag.loc[M.watch_record].values].sd_line.median()))
    say("  step = change in 12-lead time minus watch time; timing-point changes are across the step, within one device")
    say("  'at' is the time of the step in the window and 'in rec' its time in the 12-lead recording (s)")
    say("  %-27s %14s %7s %8s %9s %12s %16s %17s %17s"
        % ("window", "step (ms)", "at (s)", "in rec", "samples", "line (ppm)", "with step (ppm)", "lead II-I (ms)", "watch down-R (ms)"))
    waveform = []                                            # steps that come with a change in the watch waveform
    for _, r in S.iterrows():
        row = table.set_index("watch_record").loc[r.watch_record]
        c0 = details["fits"][r.watch_record]["offset"]
        tr1 = details["beats_ref"][r.reference_record]
        tr1 = tr1[(tr1 > c0) & (tr1 < c0 + 30)]
        tr2 = sp.rpeak_times(read_signal(dataset_dir, row.participant, r.reference_record, "II"), FS_REF)
        lead, lead_se = _change_across(tr1, _nearest_difference(tr1, tr2), c0 + r.step_t)
        tw1 = details["beats_watch"][r.watch_record]
        tw2 = sp.rpeak_times(read_signal(dataset_dir, row.participant, r.watch_record), 128.0, polarity=-1)
        watch, watch_se = _change_across(tw1, _nearest_difference(tw1, tw2), r.step_t)
        if abs(watch) > 3 * watch_se:
            waveform.append(r.watch_record)
        first = row.first_stage_offset_s if pd.notna(row.first_stage_offset_s) else row.ibi_offset_s
        say("  %-27s %+6.2f +- %.2f %7.1f %8.1f %+9.2f %+12.0f %+9.0f +- %-3.0f %+8.2f +- %.2f %+8.2f +- %.2f"
            % (r.watch_record, r.step_ms, r.step_se, r.step_t, first + r.step_t, r.step_ms / (1e3 / FS_REF), r.slope_line,
               r.slope_step, r.slope_step_se, lead, lead_se, watch, watch_se))
    in_samples = S[~S.watch_record.isin(waveform)]
    say("  sizes of the %d steps in the sample timeline against whole numbers of a unit (distance to the nearest whole "
        "number; chi-square = sum of squared distances over squared standard errors):" % len(in_samples))
    for name, unit in (("12-lead sample, 2 ms", 1e3 / FS_REF), ("internal sample of the watch, 1/512 s", 1e3 / 512.0)):
        distance = in_samples.step_ms - np.round(in_samples.step_ms / unit) * unit
        say("    %-38s root mean square %.2f ms, largest %.2f ms, chi-square %.1f for %d steps, within 2 standard errors %d"
            % (name + ":", np.sqrt((distance ** 2).mean()), distance.abs().max(), ((distance / in_samples.step_se) ** 2).sum(),
               len(in_samples), (distance.abs() <= 2 * in_samples.step_se).sum()))
    limit = 60.0
    determined = M[M.slope_line_se < limit].sort_values("slope_line")
    leading = int(np.argmin(determined.is_step.values)) if not determined.is_step.all() else len(determined)
    say("  line-fit slopes of the step windows: %d of %d between %.0f and %.0f ppm; among the %d windows whose slope has a "
        "standard error below %.0f ppm, the %d most negative slopes all belong to step windows (%.0f to %.0f ppm), and the "
        "next is %.0f ppm"
        % ((S.slope_line <= determined.slope_line.iloc[leading - 1]).sum(), len(S), determined.slope_line.iloc[leading - 1],
           S.slope_line.min(), len(determined), limit, leading, determined.slope_line.iloc[0],
           determined.slope_line.iloc[leading - 1], determined.slope_line.iloc[leading]))
    say("  slope on either side of the step, in its standard errors: largest %.2f over the %d step windows"
        % ((S.slope_step / S.slope_step_se).abs().max(), len(S)))
    by_window = table.set_index("watch_record")
    over = np.array([(r.line[0] + r.line[1] * 30.0) - (r.coef[0] + r.coef[1] * 30.0 + r.coef[2]) for _, r in S.iterrows()])
    in_table = by_window.loc[S.watch_record]
    diff = (1e3 * (in_table.first_stage_offset_s.fillna(in_table.ibi_offset_s) - in_table.published_offset_s)).abs()
    say("  in the step windows, at the window close the line fit lies %.1f to %.1f ms from the step fit (largest |difference| %.1f ms); "
        "the single first-stage offset differs from the published offset by %.1f to %.1f ms"
        % (over.min(), over.max(), np.abs(over).max(), diff.min(), diff.max()))
    steep = M[M.slope_line.abs() > 100]
    say("  line-fit slope beyond +-100 ppm: %d windows, of which %d have a step; the others have a median slope "
        "standard error of %.0f ppm (all windows: %.0f ppm)"
        % (len(steep), steep.is_step.sum(), steep.slope_line_se[~steep.is_step].median(), M.slope_line_se.median()))
    T = table[table.sync_status == "ibi_matching"]
    for name, tab in (("all IBI-synchronised windows", T), ("without the step windows", T[~T.watch_record.isin(S.watch_record)])):
        est, se, n, _ = pooled_drift(tab, details["pairs"])
        say("  pooled drift, %s: %.1f +- %.1f ppm (%d beats)" % (name, est, se, n))

    # second stage: one offset for each part of a window with a step in the sample timeline
    timeline = S[~S.watch_record.isin(waveform)]
    say("  second stage, the %d windows with a step in the sample timeline: offset of each part (dataset definition, s), "
        "published offset minus each (ms), scatter of paired beats about one line and about the step fit (ms), "
        "12-lead samples to insert, what is left of the step after that (ms), paired beats before and after the step, "
        "and the part whose offset is compared with the published offset (the one with more paired beats)" % len(timeline))
    say("  %-27s %10s %10s %11s %10s %8s %8s %8s %6s %9s %9s" % ("window", "before", "after", "pub-before", "pub-after",
                                                              "sd line", "sd step", "samples", "left", "beats", "compared"))
    stats2 = []
    for _, r in timeline.iterrows():
        row = by_window.loc[r.watch_record]
        t, o = offsets[r.watch_record]
        after_step = np.arange(len(t)) >= r.k
        resid_line = o - (r.line[0] + r.line[1] * t)
        resid_step = o - (r.coef[0] + r.coef[1] * t + r.coef[2] * after_step)
        fit = details["fits"][r.watch_record]
        tp, op = sp.pair_beats(details["beats_watch"][r.watch_record], details["beats_ref"][r.reference_record],
                               window_centre_offset(fit), tol=0.05)
        keep = np.abs(op - (fit["offset"] + fit["slope"] * tp)) <= 0.025
        first_stage = 1e3 * (op[keep] - (fit["offset"] + fit["slope"] * tp[keep]))
        n_samples = int(np.round(-r.step_ms / (1e3 / FS_REF)))
        stats2.append(dict(pub_before=1e3 * (row.published_offset_s - row.ibi_offset_before_step_s),
                           pub_after=1e3 * (row.published_offset_s - row.ibi_offset_s),
                           sd_line=r.sd_line, sd_step=r.sd_step, n=len(t), n_after=int(after_step.sum()),
                           within_first=int((np.abs(first_stage) <= 2).sum()), within_step=int((np.abs(resid_step) <= 2).sum()),
                           max_line=np.abs(resid_line).max(), samples=n_samples, left=r.step_ms + n_samples * 1e3 / FS_REF))
        z = stats2[-1]
        z["compared"] = row.compared_part
        z["pub_compared"] = z["pub_after"] if row.compared_part == "after" else z["pub_before"]
        say("  %-27s %10.4f %10.4f %+11.2f %+10.2f %8.2f %8.2f %8d %+6.2f %9s %9s"
            % (r.watch_record, row.ibi_offset_before_step_s, row.ibi_offset_s, z["pub_before"], z["pub_after"],
               z["sd_line"], z["sd_step"], z["samples"], z["left"],
               "%d / %d" % (row.beats_before_step, row.beats_after_step), row.compared_part))
    Z = pd.DataFrame(stats2)
    say("  scatter of paired beats: about one line median %.2f ms (%.2f to %.2f); about the step fit median %.2f ms "
        "(%.2f to %.2f); windows without a step, about their line: median %.2f ms"
        % (Z.sd_line.median(), Z.sd_line.min(), Z.sd_line.max(), Z.sd_step.median(), Z.sd_step.min(), Z.sd_step.max(),
           M[~M.is_step].sd_line.median()))
    say("  beats within 2 ms of the fit: %d of %d at the first-stage offset, %d with the two offsets; largest distance of a "
        "beat from one line: %.1f to %.1f ms" % (Z.within_first.sum(), Z.n.sum(), Z.within_step.sum(), Z.max_line.min(), Z.max_line.max()))
    more_after = Z.n_after > Z.n - Z.n_after
    unequal = Z.n_after != Z.n - Z.n_after
    say("  published offset minus the before-step offset: %.1f to %.1f ms; minus the after-step offset: %.1f to %.1f ms; "
        "nearer to the part with more paired beats in %d of the %d windows whose parts hold different numbers; the "
        "parts hold the same number in %d (%s), where the part after the step is compared"
        % (Z.pub_before.min(), Z.pub_before.max(), Z.pub_after.min(), Z.pub_after.max(),
           (((Z.pub_after.abs() < Z.pub_before.abs()) == more_after) & unequal).sum(), unequal.sum(),
           (~unequal).sum(), ", ".join(timeline.watch_record[(~unequal).to_numpy()]) or "none"))
    say("  published offset minus the offset of the part with more paired beats (after the step in %d windows, before it in "
        "%d): %.1f to %.1f ms" % ((Z.compared == "after").sum(), (Z.compared == "before").sum(),
                                  Z.pub_compared.min(), Z.pub_compared.max()))
    say("  12-lead samples to insert at the step: %s; left of the step after that: %.2f to %.2f ms"
        % (", ".join(str(v) for v in Z.samples), Z.left.min(), Z.left.max()))
    corrected = dict(details["pairs"])
    for _, r in timeline.iterrows():
        tp, op = details["pairs"][r.watch_record]
        corrected[r.watch_record] = (tp, op - 1e-3 * r.step_ms * (tp > r.step_t))
    est, se, n, _ = pooled_drift(T, corrected)
    say("  pooled drift with those steps taken out of the per-beat offsets: %.1f +- %.1f ppm (%d beats)" % (est, se, n))

    # how often steps occur
    say("  steps with a change of more than 3 standard errors in the watch's own timing point (put down to the watch "
        "waveform, not counted below): %s" % (", ".join(waveform) if waveform else "none"))
    searchable = float(sum(t[-6] - t[5] for t, _o in offsets.values()))
    n = len(timeline)
    lo, hi = stats.chi2.ppf(0.025, 2 * n) / 2, stats.chi2.ppf(0.975, 2 * n + 2) / 2
    say("  time in which the test can place a step (six beats clear of each end of a window): %.0f s in %d windows"
        % (searchable, len(M)))
    say("  steps in the sample timeline: %d, one per %.0f min of that time (95%% interval one per %.0f to %.0f min); "
        "recordings with a step %d of %d, with two or more %d"
        % (n, searchable / n / 60, searchable / hi / 60, searchable / lo / 60, timeline.reference_record.nunique(),
           M.reference_record.nunique(), (timeline.reference_record.value_counts() > 1).sum()))
    say("  net size of those steps: %.1f ms, %.1f ppm of that time"
        % (timeline.step_ms.sum(), 1e3 * timeline.step_ms.sum() / searchable))
    found = step_detection(M, offsets, threshold)
    say("  share of injected steps that the test finds, by size: "
        + ", ".join("%.1f ms %.0f%%" % (size, 100 * share) for size, share in found.items()))
    recordings = table.drop_duplicates("reference_record")
    total = sum(recording_seconds(dataset_dir, r.participant, r.reference_record) for _, r in recordings.iterrows())
    say("  12-lead recording time: %.0f s, of which the test can place a step in %.0f%%; at the same rate throughout, "
        "steps in all: %.0f (95%% interval %.0f to %.0f)"
        % (total, 100 * searchable / total, n * total / searchable, lo * total / searchable, hi * total / searchable))

    # distribution of the drift rate across windows
    D = drift_distribution(M)
    d, se = M.slope_line, M.slope_line_se
    say("  drift rate within a window (slope of a line through that window's per-beat offsets), %d windows: "
        "median %.1f ppm, interquartile range %.1f to %.1f, 5th to 95th percentile %.0f to %.0f, range %.0f to %.0f"
        % (len(M), d.median(), d.quantile(0.25), d.quantile(0.75), d.quantile(0.05), d.quantile(0.95), d.min(), d.max()))
    say("  standard error of that rate: median %.1f ppm, interquartile range %.1f to %.1f"
        % (se.median(), se.quantile(0.25), se.quantile(0.75)))
    say("  windows without a step and within +-100 ppm: %d; precision-weighted mean %.1f ppm" % (D["core"].sum(), D["mean"]))
    say("  a kernel density estimate of their rates has %d mode%s at least a tenth as high as its peak, the highest "
        "at %.0f ppm, and %d smaller bump%s in the tails"
        % (len(D["main_modes"]), "" if len(D["main_modes"]) == 1 else "s", D["modes"][0],
           len(D["modes"]) - len(D["main_modes"]), "" if len(D["modes"]) - len(D["main_modes"]) == 1 else "s"))
    say("  windows within two standard errors of that mean: %d of %d; SD of (rate - mean) / standard error in the "
        "%d windows: %.2f" % (D["within_2se"], len(M), D["core"].sum(), D["z_sd"]))
    bp = D["by_participant"]
    say("  precision-weighted mean by participant (%d participants): %.1f to %.1f ppm, median %.1f, SD %.1f"
        % (len(bp), bp.min(), bp.max(), np.median(bp), bp.std(ddof=1)))


# --------------------------------------------------------------------------------------
# Rate across the windows of a recording, from the clock stamps

def clock_rate(table, n_boot=4000, seed=7, step_range=2.0):
    """Rate of the 12-lead timeline against the watch's clock stamps, across windows.

    Each watch window is a separate recording, so successive windows are tied to each other
    only by their clock stamps (1 s resolution). Within a recording the clock gap (offset
    minus clock-stamp offset) is regressed on the offset, with one common rate and one
    intercept per recording. Recordings whose clock gap spans ``step_range`` seconds or
    more (a clock step) are left out. The standard error is a bootstrap over recordings.
    """
    T = table[table.sync_status == "ibi_matching"]
    spread = T.groupby("reference_record").clock_gap_s.agg(np.ptp)
    stepped = list(spread.index[spread >= step_range])
    T = T[~T.reference_record.isin(stepped)]
    x = (T.ibi_offset_s - T.groupby("reference_record").ibi_offset_s.transform("mean")).values
    y = (T.clock_gap_s - T.groupby("reference_record").clock_gap_s.transform("mean")).values
    rate = (x * y).sum() / (x * x).sum()
    rng = np.random.default_rng(seed)
    refs = T.reference_record.unique()
    rows = {r: np.where(T.reference_record.values == r)[0] for r in refs}
    boot = []
    for _ in range(n_boot):
        pick = np.concatenate([rows[r] for r in rng.choice(refs, len(refs))])
        boot.append((x[pick] * y[pick]).sum() / (x[pick] ** 2).sum())
    # the same windows with a known rate and a stamp error uniform over one second
    sim = []
    for _ in range(300):
        u = rng.uniform(0, 1, len(x))
        u = u - pd.Series(u).groupby(T.reference_record.values).transform("mean").values
        sim.append((x * u).sum() / (x * x).sum())
    by_condition = {}
    for cond in ("pre_exercise", "post_exercise"):
        m = (T.condition == cond).values
        by_condition[cond] = 1e6 * (x[m] * y[m]).sum() / (x[m] ** 2).sum()
    return dict(rate=1e6 * rate, se=1e6 * np.std(boot), interval=1e6 * np.percentile(boot, [2.5, 97.5]),
                recordings=len(refs), windows=len(T), stepped=stepped, spread=spread.drop(stepped),
                span=T.groupby("reference_record").ibi_offset_s.agg(np.ptp), residual_sd=float((y - rate * x).std()),
                stamp_only_sd=1e6 * np.std(sim), by_condition=by_condition)


def check_clock_rate(table, say):
    """Rate across the windows of a recording, which rests on the 1 s clock stamps."""
    R = clock_rate(table)
    say("  recordings left out because the clock gap spans 2 s or more (a clock step): %s" % ", ".join(R["stepped"]))
    say("  recordings used: %d (%d windows); time from first to last window: median %.0f s (%.0f to %.0f)"
        % (R["recordings"], R["windows"], R["span"].median(), R["span"].min(), R["span"].max()))
    say("  spread of the clock gap within a recording: median %.2f s, largest %.2f s; more than 1 s in %d recordings"
        % (R["spread"].median(), R["spread"].max(), (R["spread"] > 1).sum()))
    say("  rate of the 12-lead timeline against the watch's clock stamps: %+.0f +- %.0f ppm (95%% interval %.0f to %.0f); "
        "before exercise %+.0f, after exercise %+.0f"
        % (R["rate"], R["se"], R["interval"][0], R["interval"][1], R["by_condition"]["pre_exercise"],
           R["by_condition"]["post_exercise"]))
    say("  SD about that rate: %.2f s (a stamp error uniform over 1 s gives 0.29 s); SD of the rate estimate from such "
        "a stamp error alone: %.0f ppm" % (R["residual_sd"], R["stamp_only_sd"]))


# --------------------------------------------------------------------------------------
# Timing error of a watch beat against its time in the window

def start_noise_model(t, fast, fast_tau, slow, slow_tau):
    """Relative SD of a beat's timing error at time t (s) into the window."""
    return np.sqrt(1 + fast * np.exp(-t / fast_tau) + slow * np.exp(-t / slow_tau))


def cut_control(dataset_dir, table, details, fs=128.0):
    """Beat times of 12-lead segments processed alone, against the whole recording.

    Lead I of each 12-lead recording is resampled to ``fs``. A 30 s segment is cut at the
    position of each IBI-synchronised window and its beats are timed exactly as a watch
    window's are. Returns, for every beat of a cut that has a beat of the whole recording
    within 50 ms, its time in the cut (s) and the difference between the two times (ms).
    """
    from scipy import signal
    t_in, diff = [], []
    T = table[table.sync_status == "ibi_matching"]
    for ref, g in T.groupby("reference_record", sort=True):
        x = signal.resample_poly(read_signal(dataset_dir, g.participant.iloc[0], ref, REFERENCE_LEAD), 32, 125)
        whole = sp.rpeak_times(x, fs)
        for w in g.watch_record:
            start = int(round(details["fits"][w]["offset"] * fs))
            if start < 0 or start + int(WINDOW_S * fs) > len(x):
                continue
            cut = sp.rpeak_times(x[start:start + int(WINDOW_S * fs)], fs) + start / fs
            d = _nearest_difference(cut, whole)
            ok = np.abs(d) < 50
            t_in.append(cut[ok] - start / fs)
            diff.append(-d[ok])
    return np.concatenate(t_in), np.concatenate(diff)


def common_warp(t, res, who, edges, say, n_boot=4000, seed=13):
    """Is the mean timing error at the start of a window the same from window to window, so that
    one curve could correct it?

    ``t`` is the time of each paired beat in its window (s), ``res`` its residual about the
    window's fit (ms) and ``who`` its participant. The mean residual in each time bin is the
    common curve. Its interval comes from resampling participants. The curve is then fitted
    without each participant in turn and subtracted from that participant's beats, to see how
    much of the error a common curve removes. Nothing is corrected in the results.
    """
    people = sorted(set(who))
    group = np.array([people.index(p) for p in who])
    nb = len(edges) - 1
    idx = np.digitize(t, edges) - 1
    ok = (idx >= 0) & (idx < nb)
    total, count = np.zeros((len(people), nb)), np.zeros((len(people), nb))
    np.add.at(total, (group[ok], idx[ok]), res[ok])
    np.add.at(count, (group[ok], idx[ok]), 1)
    rng = np.random.default_rng(seed)
    boot = np.array([total[i].sum(0) / count[i].sum(0) for i in rng.integers(0, len(people), (n_boot, len(people)))])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    say("  common curve: mean residual by time in the window, with a 95% interval from resampling participants")
    for k in range(nb):
        if edges[k + 1] <= 1.5 or edges[k] >= 28:
            say("    %5.2f to %5.2f s: %+.2f ms (%+.2f to %+.2f)"
                % (edges[k], edges[k + 1], total[:, k].sum() / count[:, k].sum(), lo[k], hi[k]))
    first = t < 0.6
    by_person = pd.Series(res[first]).groupby(who[first]).mean()
    say("  mean residual in the first 0.6 s by participant: negative in %d of %d; median %.2f ms, range %.2f to %.2f ms"
        % ((by_person < 0).sum(), len(by_person), by_person.median(), by_person.min(), by_person.max()))
    corrected = res.copy()
    for g in range(len(people)):
        rest = np.arange(len(people)) != g
        curve = total[rest].sum(0) / np.maximum(count[rest].sum(0), 1)
        m = ok & (group == g)
        corrected[m] = res[m] - curve[idx[m]]
    say("  root mean square of the residual before and after subtracting the common curve, fitted without the "
        "participant being corrected:")
    for a, b in ((0.3, 0.5), (0.5, 0.8), (0.8, 3.0), (3.0, 28.0), (28.0, 29.85)):
        m = ok & (t >= a) & (t < b)
        say("    %5.2f to %5.2f s: %5d beats, %.2f ms before, %.2f ms after"
            % (a, b, m.sum(), np.sqrt((res[m] ** 2).mean()), np.sqrt((corrected[m] ** 2).mean())))
    last = (t >= 29.7) & (t < 29.86)
    if last.sum() > 20:
        g_last = pd.Series(res[last]).groupby(who[last])
        means = np.array([np.concatenate([g_last.get_group(p).values for p in rng.choice(list(g_last.groups), len(g_last.groups))]).mean()
                          for _ in range(2000)])
        say("  last 0.16 s of the window (29.70 to 29.86 s): %d beats, mean %+.2f ms (%+.2f to %+.2f)"
            % (last.sum(), res[last].mean(), *np.percentile(means, [2.5, 97.5])))


START_EDGES = (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2, 3, 4, 6, 8, 15, 22, 28, 29, 29.85)


def start_residuals(table, details, weight=watch_beat_weight):
    """Residual of every paired beat about its window's fit (a line, or a line with a step in a
    window with a step in the sample timeline), for the windows synchronised by IBI matching.

    ``weight`` is the weight used in the fit; None fits with equal weights. Returns the time of
    each beat in its window (s), its residual (ms), the residual scaled by the window's robust
    SD at 8 to 22 s, its participant, and the number of windows.
    """
    t_all, res_all, z_all, who_all = [], [], [], []
    for r in table[table.sync_status == "ibi_matching"].itertuples():
        t, o = per_beat_offsets(details, r.watch_record, r.reference_record)
        if len(t) < 16:
            continue
        m = sp.fit_line_and_step(t, o, 6, weight=weight)
        step = details["steps"].get(r.watch_record)
        if step is not None and step["kind"] == "timeline":
            res = o - (m["coef"][0] + m["coef"][1] * t + m["coef"][2] * (np.arange(len(t)) >= m["k"]))
        else:
            res = o - (m["line"][0] + m["line"][1] * t)
        mid = (t > 8) & (t < 22)
        if mid.sum() < 5:
            continue
        scale = 1.4826 * np.median(np.abs(res[mid] - np.median(res[mid])))
        keep = np.abs(res) <= 10
        t_all.append(t[keep])
        res_all.append(res[keep])
        z_all.append(res[keep] / scale)
        who_all.append(np.full(keep.sum(), r.participant, dtype=object))
    t, res, z, who = map(np.concatenate, (t_all, res_all, z_all, who_all))
    return t, res, z, who, len(t_all)


def start_variance(t, z, edges=START_EDGES):
    """Relative SD of the scaled residual in each bin of time in the window, and the two-term
    model of the relative variance fitted to the bins before 15 s (start_noise_model).

    Returns the mean time, relative SD and number of beats of each bin, and the four fitted
    constants.
    """
    from scipy import optimize
    v_ref = (z[(t > 8) & (t < 22)] ** 2).mean()
    mids, rel, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (t >= lo) & (t < hi)
        mids.append(t[k].mean())
        rel.append(np.sqrt((z[k] ** 2).mean() / v_ref))
        counts.append(k.sum())
    mids, rel, counts = map(np.array, (mids, rel, counts))
    first = mids < 15
    p, _ = optimize.curve_fit(start_noise_model, mids[first], rel[first], p0=[30, 0.2, 1, 3],
                              sigma=1 / np.sqrt(counts[first]), bounds=([0, 0.02, 0, 0.5], [1e5, 1, 20, 30]))
    return mids, rel, counts, p


def check_window_start(dataset_dir, table, details, say):
    """How the timing error of a watch beat depends on how far into the window it falls,
    and the weights that follow from it (run_alignment.watch_beat_weight)."""
    import run_alignment as ra
    t, res, z, who, n_windows = start_residuals(table, details)
    say("  paired beats within 10 ms of their window's fit: %d in %d windows. Relative SD is the root mean square of a "
        "beat's residual, scaled by its window's robust SD at 8 to 22 s, relative to beats at 8 to 22 s" % (len(t), n_windows))
    say("  %-16s %6s %10s %12s %8s" % ("time in window", "beats", "mean (ms)", "relative SD", "weight"))
    edges = list(START_EDGES)
    mids, rel, counts, p = start_variance(t, z)
    for lo, hi, mid, rel_sd in zip(edges[:-1], edges[1:], mids, rel):
        k = (t >= lo) & (t < hi)
        say("  %5.2f to %5.2f s %6d %+10.2f %12.2f %8.2f"
            % (lo, hi, k.sum(), res[k].mean(), rel_sd, float(watch_beat_weight(mid))))
    say("  relative variance fitted to the bins before 15 s: 1 + %.0f exp(-t / %.2f s) + %.2f exp(-t / %.1f s); the weights "
        "use 1 + %.0f exp(-t / %.2f s) + %.1f exp(-t / %.1f s)"
        % (p[0], p[1], p[2], p[3], ra.START_FAST, ra.START_FAST_TAU, ra.START_SLOW, ra.START_SLOW_TAU))
    say("  weight of a beat at 0.35, 0.9, 4 and 10 s into the window: "
        + ", ".join("%.2f" % float(watch_beat_weight(v)) for v in (0.35, 0.9, 4.0, 10.0)))
    by_window = table.set_index("watch_record")
    firsts = [details["beats_watch"][w].min() for w in by_window.index[by_window.sync_status == "ibi_matching"]]
    say("  earliest watch beat in any window: %.2f s; windows with a watch beat in the first second: %d of %d"
        % (min(firsts), sum(f < 1 for f in firsts), len(firsts)))
    common_warp(t, res, who, np.array(edges), say)
    tc, dc = cut_control(dataset_dir, table, details)
    edge = np.minimum(tc, WINDOW_S - tc)
    say("  control: 12-lead lead I at 128 Hz, cut to 30 s at each window's position and processed alone; beat time minus "
        "the time from processing the whole recording, by distance from the nearer end of the cut (%d beats):" % len(tc))
    for lo, hi in ((0.15, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 15.0)):
        k = (edge >= lo) & (edge < hi)
        say("    %.2f to %.2f s: %5d beats, SD %.3f ms, largest %.2f ms" % (lo, hi, k.sum(), dc[k].std(), np.abs(dc[k]).max()))


# --------------------------------------------------------------------------------------
# Changes of several seconds, and interruptions of the 12-lead signal

def _runs(mask, min_len):
    """(start, end) index pairs of the runs of True in mask that are at least min_len long."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    a, b = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(i, j) for i, j in zip(a, b) if j - i >= min_len]


def check_interruptions(dataset_dir, table, details, say, leads=("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")):
    """Changes of the clock gap of 2 s or more between consecutive windows, and interruptions
    of the 12-lead signal: a transient (two or more leads further than 5 mV from their
    median) or a flat stretch (six or more of the eight leads unchanged for 0.4 s)."""
    say("  changes of the clock gap of 2 s or more between consecutive windows of a recording:")
    for ref, g in table.groupby("reference_record", sort=True):
        g = g.sort_values("ibi_offset_s")
        change = np.diff(g.clock_gap_s.values)
        for j in np.where(np.abs(change) >= 2)[0]:
            a, b = g.iloc[j], g.iloc[j + 1]
            tr = details["beats_ref"][ref]
            rr = np.diff(tr)
            rel = rr / pd.Series(rr).rolling(11, center=True, min_periods=5).median().values
            m = (tr[1:] > a.ibi_offset_s + WINDOW_S) & (tr[1:] < b.ibi_offset_s)
            say("    %s: %+.2f s between %s and %s; 12-lead beat intervals between the two windows: %d, "
                "%.2f to %.2f times the local median"
                % (ref, change[j], a.watch_record, b.watch_record, m.sum(), rel[m].min(), rel[m].max()))
    say("  spread of the clock gap in the recordings without such a change: largest %.2f s"
        % max(np.ptp(g.clock_gap_s) for _, g in table.groupby("reference_record")
              if np.abs(np.diff(g.sort_values("ibi_offset_s").clock_gap_s)).max() < 2))
    say("  interruptions of the 12-lead signal (start and end in s; position; longest stretch without a beat; change of the "
        "clock gap from the last window that starts before it to the first that starts after it; change of the offset "
        "across it inside a window):")
    for ref, g in table.groupby("reference_record", sort=True):
        g = g.sort_values("ibi_offset_s")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rec = wfdb.rdrecord(os.path.join(dataset_dir, g.participant.iloc[0], ref))
        X = rec.p_signal[:, [rec.sig_name.index(lead) for lead in leads]]
        t = (np.arange(len(X)) + 1) / FS_REF
        marks = [(t[a], t[b - 1], "transient") for a, b in _runs((np.abs(X - np.median(X, axis=0)) > 5.0).sum(1) >= 2, 1)]
        marks += [(t[a], t[b - 1], "flat") for a, b in _runs((np.diff(X, axis=0) == 0).sum(1) >= 6, int(0.4 * FS_REF))]
        groups = []
        for a, b, kind in sorted(marks):                       # marks closer than 5 s are one interruption
            if groups and a - groups[-1][1] < 5:
                groups[-1][1] = max(groups[-1][1], b)
                groups[-1][2].add(kind)
            else:
                groups.append([a, b, {kind}])
        tr = details["beats_ref"][ref]
        for a, b, kinds in groups:
            inside = g[(g.ibi_offset_s < b) & (g.ibi_offset_s + WINDOW_S > a)]
            before, after = g[g.ibi_offset_s <= a], g[g.ibi_offset_s >= b]
            where = ("inside " + inside.watch_record.iloc[0] if len(inside)
                     else "before the first window" if not len(before) else "between windows")
            i = np.searchsorted(tr, a)
            pause = tr[min(np.searchsorted(tr, b), len(tr) - 1)] - tr[max(i - 1, 0)]
            gap = "%+.2f s" % (after.clock_gap_s.iloc[0] - before.clock_gap_s.iloc[-1]) if len(before) and len(after) else "n/a"
            across = "n/a"
            if len(inside) and details["fits"][inside.watch_record.iloc[0]] is not None:
                w = inside.watch_record.iloc[0]
                fit = details["fits"][w]
                tp, op = sp.pair_beats(details["beats_watch"][w], tr, window_centre_offset(fit), tol=0.05)
                o = 1e3 * (op - np.median(op))
                pre, post = o[tp < a - fit["offset"]], o[tp > b - fit["offset"]]
                if len(pre) >= 3 and len(post) >= 3:
                    pre, post = pre[np.abs(pre - np.median(pre)) < 15], post[np.abs(post - np.median(post)) < 15]
                    across = "%+.2f +- %.2f ms" % (post.mean() - pre.mean(),
                                                    np.sqrt(post.var(ddof=1) / len(post) + pre.var(ddof=1) / len(pre)))
            seg = X[(t >= a) & (t <= b)]
            size = "; largest excursion %.0f mV" % np.abs(seg - np.median(X, axis=0)).max() if "transient" in kinds else ""
            say("    %s: %.2f to %.2f s (%s)%s; %s; %.1f s without a beat; clock gap %s; offset across it %s"
                % (ref, a, b, " and ".join(sorted(kinds)), size, where, pause, gap, across))


def check_subsample(table, details, say, after_s=2.0, n_bins=10, n_boot=4000, seed=9):
    """Does the timing of a beat depend on where its R-peak falls within the sample period?

    A three-point parabola recovers the peak of a parabola exactly, wherever the peak falls
    between samples. A real R-peak is not a parabola, so some error that depends on that
    position is expected. For every paired beat from ``after_s`` seconds on, in windows without
    a step, the residual of its offset (12-lead minus watch) about the window's line is set
    against the position of the refined peak, in samples from the largest sample, in the watch
    signal and in the 12-lead signal. Intervals come from resampling participants.
    """
    rows = []
    for r in table[(table.sync_status == "ibi_matching") & table.step_kind.isna()].itertuples():
        tp, op = details["pairs"][r.watch_record]
        m = tp >= after_s
        if m.sum() < 8:
            continue
        tp, op = tp[m], op[m]
        res = 1e3 * (op - np.polyval(np.polyfit(tp, op, 1), tp))
        xw = (tp - 1.0 / FS_WATCH) * FS_WATCH
        xr = (tp + op - 1.0 / FS_REF) * FS_REF
        rows += [(r.participant, a, b, c) for a, b, c in zip(xw - np.round(xw), xr - np.round(xr), res)]
    S = pd.DataFrame(rows, columns=["participant", "watch", "ref", "res"])
    group = pd.factorize(S.participant, sort=True)[0]
    n_groups = group.max() + 1
    members = [np.flatnonzero(group == k) for k in range(n_groups)]
    rng = np.random.default_rng(seed)
    edges = np.linspace(-0.5, 0.5, n_bins + 1)
    say("  paired beats: %d, from %d windows without a step, from %.0f s into the window on; SD of the residual %.2f ms"
        % (len(S), table[(table.sync_status == "ibi_matching") & table.step_kind.isna()].shape[0], after_s, S.res.std()))
    for col, label, fs in (("watch", "watch signal", FS_WATCH), ("ref", "12-lead signal", FS_REF)):
        idx = np.clip(np.digitize(S[col].values, edges) - 1, 0, n_bins - 1)
        total, count = np.zeros((n_groups, n_bins)), np.zeros((n_groups, n_bins))
        np.add.at(total, (group, idx), S.res.values)
        np.add.at(count, (group, idx), 1)
        boot = np.array([total[i].sum(0) / count[i].sum(0) for i in rng.integers(0, n_groups, (n_boot, n_groups))])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        say("  %s (one sample is %.2f ms): mean residual (12-lead minus watch, ms) by position of the refined peak"
            % (label, 1e3 / fs))
        say("    position (samples from the largest sample)   beats    mean    95% interval")
        for k in range(n_bins):
            say("    %+.1f to %+.1f                               %6d  %+.3f   %+.3f to %+.3f"
                % (edges[k], edges[k + 1], count[:, k].sum(), total[:, k].sum() / count[:, k].sum(), lo[k], hi[k]))
        X = np.vstack([np.sin(2 * np.pi * S[col].values), np.cos(2 * np.pi * S[col].values), np.ones(len(S))]).T

        def amplitude(sel):
            b = np.linalg.lstsq(X[sel], S.res.values[sel], rcond=None)[0]
            return float(np.hypot(b[0], b[1]))

        resampled = [amplitude(np.concatenate([members[k] for k in rng.integers(0, n_groups, n_groups)]))
                     for _ in range(1000)]
        say("    amplitude of a sinusoid with a period of one sample: %.3f ms (95%% of resamples %.3f to %.3f); "
            "whole-sample times would be out by up to %.2f ms"
            % (amplitude(np.arange(len(S))), *np.percentile(resampled, [2.5, 97.5]), 0.5e3 / fs))


def check_weights(dataset_dir, table, details, say):
    """The whole alignment repeated with equal weights for all watch beats, compared with the
    weighted alignment that the results use."""
    from report_numbers import pooled_drift
    plain, plain_details = align_dataset(dataset_dir, weight=None)
    a, b = table.set_index("watch_record"), plain.set_index("watch_record").loc[table.watch_record]
    say("  windows with the same status under both: %d of %d; IBI-synchronised %d weighted, %d with equal weights; "
        "by the fallback %d and %d"
        % ((a.sync_status == b.sync_status).sum(), len(a), (a.sync_status == "ibi_matching").sum(),
           (b.sync_status == "ibi_matching").sum(), (a.sync_status == "neighbour_refined").sum(),
           (b.sync_status == "neighbour_refined").sum()))
    say("  windows with a step: %d weighted (%d in the sample timeline), %d with equal weights (%d)"
        % (a.step_kind.notna().sum(), (a.step_kind == "timeline").sum(), b.step_kind.notna().sum(),
           (b.step_kind == "timeline").sum()))
    only_weighted = sorted(a.index[a.step_kind.notna() & b.step_kind.isna()])
    only_plain = sorted(a.index[a.step_kind.isna() & b.step_kind.notna()])
    say("  step found only with weights: %s; only with equal weights: %s"
        % (", ".join(only_weighted) or "none", ", ".join(only_plain) or "none"))
    both = (a.sync_status == "ibi_matching") & (b.sync_status == "ibi_matching") & a.step_kind.isna() & b.step_kind.isna()
    d = 1e3 * (a.ibi_offset_s - b.ibi_offset_s)[both]
    say("  offset, weighted minus equal weights, in the %d IBI-synchronised windows without a step under either: "
        "mean %+.3f ms, SD %.3f ms, largest %.2f ms (%s)" % (both.sum(), d.mean(), d.std(), d.abs().max(), d.abs().idxmax()))
    rel = both & a.published_alignment_reliable
    say("  SD of the difference from the published offset on the %d of those flagged reliable: %.3f ms weighted, %.3f ms with "
        "equal weights" % (rel.sum(), a.ibi_minus_published_ms[rel].std(), b.ibi_minus_published_ms[rel].std()))
    ibi_a, ibi_b = table[table.sync_status == "ibi_matching"], plain[plain.sync_status == "ibi_matching"]
    e1, s1, _, _ = pooled_drift(ibi_a, details["pairs_second_stage"])
    e0, s0, _, _ = pooled_drift(ibi_b, plain_details["pairs_second_stage"], weight=None)
    say("  pooled drift after the second stage: %.1f +- %.1f ppm weighted, %.1f +- %.1f ppm with equal weights" % (e1, s1, e0, s0))
    import run_alignment as ra
    t0, _, z0, _, n0 = start_residuals(plain, plain_details, weight=None)
    p0 = start_variance(t0, z0)[3]
    say("  the weights were fitted in two rounds. First round, relative variance of a beat's timing error fitted to the "
        "residuals of the equal-weight fits (%d beats in %d windows): 1 + %.0f exp(-t / %.2f s) + %.2f exp(-t / %.1f s). "
        "Second round, fitted to the residuals of the weighted fits: see the window_start check. The weights use "
        "1 + %.0f exp(-t / %.2f s) + %.1f exp(-t / %.1f s)"
        % (len(t0), n0, p0[0], p0[1], p0[2], p0[3], ra.START_FAST, ra.START_FAST_TAU, ra.START_SLOW, ra.START_SLOW_TAU))


def check_scatter(table, details, say):
    """Scatter of the paired beats about the fit, on one definition, for each group of windows.

    The scatter of a window is the SD of its per-beat offsets about a weighted line, or about a
    line with one step, over the paired beats within 25 ms of the window's fitted line. The fit
    is weighted by the time of the watch beat in the window, so the SD is that of a beat of
    weight 1, a beat in the settled part of the window. A group is summarised by the median
    over its windows. The same windows are also fitted with whole-sample watch times, the time
    of the largest sample in place of the refined R-peak time.
    """
    rows = []
    for r in table[table.sync_status == "ibi_matching"].itertuples():
        t, o = per_beat_offsets(details, r.watch_record, r.reference_record)
        if len(t) < 16:
            continue
        m = fit_line_and_step(t, o)
        whole = (np.round((t - 1.0 / FS_WATCH) * FS_WATCH) + 1.0) / FS_WATCH
        m_whole = fit_line_and_step(t, o + 1e3 * (t - whole))
        rows.append(dict(reliable=bool(r.published_alignment_reliable), step=r.step_kind if isinstance(r.step_kind, str) else "",
                         line=m["sd_line"], with_step=m["sd_step"], whole=m_whole["sd_line"]))
    S = pd.DataFrame(rows)
    plain = S[S.step == ""]

    def line(label, v):
        say("  %-58s %4d windows, median %.2f ms (interquartile range %.2f to %.2f, range %.2f to %.2f)"
            % (label, len(v), v.median(), v.quantile(0.25), v.quantile(0.75), v.min(), v.max()))

    say("  scatter = SD of a window's per-beat offsets about its weighted fit, for a beat of weight 1; beats within 25 ms "
        "of the fitted line; windows synchronised by IBI matching with 16 or more such beats: %d" % len(S))
    line("flagged reliable, without a step", plain.line[plain.reliable])
    line("flagged unreliable, without a step", plain.line[~plain.reliable])
    line("all without a step", plain.line)
    timeline = S[S.step == "timeline"]
    line("step in the sample timeline, one offset (a line)", timeline.line)
    line("step in the sample timeline, two offsets (line with a step)", timeline.with_step)
    line("all without a step, with whole-sample watch times", plain.whole)
    fb = table[table.sync_status == "neighbour_refined"].residual_sd_ms
    say("  located by the fallback (SD about the accepted fit, beats within 10 ms of it): %d windows, %.2f to %.2f ms"
        % (len(fb), fb.min(), fb.max()))


EIGHT_LEADS = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
STEP_TIMES_CSV = os.path.join(HERE, "..", "results", "step_times.csv")


def read_leads(dataset_dir, participant, record, leads=EIGHT_LEADS):
    """The named leads of a 12-lead recording, one column each (mV)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = wfdb.rdrecord(os.path.join(dataset_dir, participant, record))
    return rec.p_signal[:, [rec.sig_name.index(lead) for lead in leads]]


def offset_steps(table, details):
    """The windows with a step in the timing offset (step_kind ``timeline``), largest step first:
    the paired beats, the first beat after the step, the offset line before the step (s) and the
    size of the step with its standard error (s)."""
    out = []
    for r in table[table.step_kind == "timeline"].itertuples():
        model = details["steps"][r.watch_record]
        t, _, median = sp.per_beat_offsets(details["beats_watch"][r.watch_record], details["beats_ref"][r.reference_record],
                                           details["fits"][r.watch_record], WINDOW_S, absolute=True)
        coef = model["coef"]
        out.append(dict(row=r, t=t, k=int(model["k"]), line=(median + coef[0] / 1e3, coef[1] / 1e3),
                        step=model["step_ms"] / 1e3, step_se=model["step_se"] / 1e3))
    return sorted(out, key=lambda s: s["step"])


def check_step_times(dataset_dir, table, details, say, out_csv=STEP_TIMES_CSV):
    """When each step occurs between its two R-peaks: a 68% and a 95% interval from the timing of
    four segments of the beat against lead I, calibrated within the window (step_location.py),
    and the same with the watch matched to a combination of eight leads."""
    S = offset_steps(table, details)
    say("  steps in the timing offset: %d. Each lies between two R-peaks; the intervals below narrow that with the S wave, "
        "T wave, P wave and Q wave of the watch signal timed against lead I" % len(S))
    say("  f = share of the segment that has shifted, with its standard error; z = standard errors at which 95% of the "
        "steps made at known times in the same window are accepted; times in s in the watch window")
    say("  %-27s %6s %8s %8s %6s | %8s %8s %6s | %8s %8s %6s | %5s %6s %5s  %s"
        % ("window", "step", "R before", "R after", "RR ms", "95% from", "to", "ms", "68% from", "to", "ms", "z95", "trials", "fits", "f of S, T, P, Q"))
    rows = []
    for i, s in enumerate(S):
        r = s["row"]
        watch = read_signal(dataset_dir, r.participant, r.watch_record)
        leads = read_leads(dataset_dir, r.participant, r.reference_record)
        one = sl.step_time_interval(watch, leads[:, 0], s["t"], s["k"], s["line"], s["step"], s["step_se"], seed=100 + i)
        weights, corr_one, corr_eight = sl.lead_combination(watch, leads, s["t"], s["k"], s["line"], s["step"])
        eight = sl.step_time_interval(watch, leads @ weights, s["t"], s["k"], s["line"], s["step"], s["step_se"], seed=200 + i)
        rr = one["r_after"] - one["r_before"]
        segs = "  ".join("%s %s" % (name, "%+.2f +- %.2f" % (v["f"], np.hypot(v["se"], sl.MODEL_ERROR)) if v["used"] else "-")
                         for name, v in one["segments"].items())
        say("  %-27s %6.1f %8.3f %8.3f %6.0f | %8.3f %8.3f %6.0f | %8.3f %8.3f %6.0f | %5.2f %6d %5s  %s"
            % (r.watch_record, 1e3 * s["step"], one["r_before"], one["r_after"], 1e3 * rr, one[0.95]["lo"], one[0.95]["hi"],
               1e3 * (one[0.95]["hi"] - one[0.95]["lo"]), one[0.68]["lo"], one[0.68]["hi"], 1e3 * (one[0.68]["hi"] - one[0.68]["lo"]),
               one[0.95]["z"], one["trials"], "yes" if one["consistent"] else "no", segs))
        rows.append(dict(watch_record=r.watch_record, step_ms=1e3 * s["step"], samples=one["n_samples"], r_before_s=one["r_before"], r_after_s=one["r_after"],
                         lo95_s=one[0.95]["lo"], hi95_s=one[0.95]["hi"], lo68_s=one[0.68]["lo"], hi68_s=one[0.68]["hi"],
                         segments_consistent=one["consistent"], z95=one[0.95]["z"], z68=one[0.68]["z"], calibration_steps=one["trials"],
                         typical_width95_s=one[0.95]["typical_width"],
                         eight_lo95_s=eight[0.95]["lo"], eight_hi95_s=eight[0.95]["hi"], eight_lo68_s=eight[0.68]["lo"], eight_hi68_s=eight[0.68]["hi"],
                         eight_segments_consistent=eight["consistent"], correlation_lead_I=corr_one, correlation_eight_leads=corr_eight))
    T = pd.DataFrame(rows)
    rr = T.r_after_s - T.r_before_s
    w95, w68 = T.hi95_s - T.lo95_s, T.hi68_s - T.lo68_s
    e95, e68 = T.eight_hi95_s - T.eight_lo95_s, T.eight_hi68_s - T.eight_lo68_s
    say("  95%% interval: narrower than 200 ms in %d of %d steps, narrower than 90%% of the beat interval in %d; "
        "68%% interval: narrower than half the beat interval in %d" % ((w95 < 0.2).sum(), len(T), (w95 < 0.9 * rr).sum(), (w68 < 0.5 * rr).sum()))
    say("  steps whose segments accept no time between the two R-peaks at the 68%% level (the whole beat interval is given): %d (%s)"
        % ((~T.segments_consistent).sum(), ", ".join(T.watch_record[~T.segments_consistent]) or "none"))
    narrowed = T[w95 < 0.9 * rr]
    say("  width of the 95%% interval in the steps that are narrowed: %s"
        % "; ".join("%s %.0f ms (68%%: %.0f ms)" % (a, 1e3 * b, 1e3 * c) for a, b, c in zip(narrowed.watch_record, w95[narrowed.index], w68[narrowed.index])))
    say("  the other steps are known to within their beat interval: %.0f to %.0f ms" % (1e3 * rr[w95 >= 0.9 * rr].min(), 1e3 * rr[w95 >= 0.9 * rr].max()))
    say("  widths of the calibration steps' 95%% intervals in the same windows, median: %.0f to %.0f ms"
        % (1e3 * T.typical_width95_s.min(), 1e3 * T.typical_width95_s.max()))
    say("  with the watch matched to a combination of eight leads (correlation with the watch %.2f to %.2f, against %.2f to %.2f for lead I):"
        % (T.correlation_eight_leads.min(), T.correlation_eight_leads.max(), T.correlation_lead_I.min(), T.correlation_lead_I.max()))
    for a, b, c, d, e in zip(T.watch_record, w95, e95, w68, e68):
        if min(b, c) < 0.9 * rr[T.watch_record == a].iloc[0] or min(d, e) < 0.5 * rr[T.watch_record == a].iloc[0]:
            say("    %-27s 95%%: %4.0f ms (lead I %4.0f ms)   68%%: %4.0f ms (lead I %4.0f ms)" % (a, 1e3 * c, 1e3 * b, 1e3 * e, 1e3 * d))
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    T.round(6).to_csv(out_csv, index=False)
    say("  written: results/%s" % os.path.basename(out_csv))


def check_step_origin(dataset_dir, table, details, say, sizes=(1, 2, 3, 5), n_trials=60, seed=17):
    """Is there a cut in either signal at a step? The jump statistic between the two beats of each
    step against the other beat intervals, for the 12-lead signal (eight leads) and for the watch
    signal, with the share of cuts made at known times that the same test finds."""
    S = offset_steps(table, details)
    rng = np.random.default_rng(seed)
    say("  12-lead signal: largest jump statistic (summed over eight leads) between the two beats of each step, and the "
        "share of the recording's other beat intervals with a smaller largest value")
    hits = {n: [0, 0, 0] for n in sizes}
    pct = []
    for s in S:
        r = s["row"]
        leads = read_leads(dataset_dir, r.participant, r.reference_record)
        beats = details["beats_ref"][r.reference_record]
        times = (np.arange(len(leads)) + 1) / FS_REF
        z, scale = sl.reference_jump_z(leads, beats)
        after = s["t"][s["k"]] + s["line"][0] + s["line"][1] * s["t"][s["k"]] + s["step"]
        m = int(np.argmin(np.abs(beats - after)))
        null = sl.interval_maxima(z, times, beats, 0.08, skip=m)
        here = (times > beats[m - 1] + 0.08) & (times < beats[m] - 0.08)
        pct.append(100 * (null < z[here].max()).mean())
        say("    %-27s %2d samples   jump %6.1f   %5.1f%% of %d intervals smaller" % (r.watch_record, round(-s["step"] * FS_REF), z[here].max(), pct[-1], len(null)))
        p90, p99 = np.percentile(null, [90, 99])
        for n in sizes:
            for _ in range(n_trials):
                j = int(rng.integers(2, len(beats) - 1))
                lo, hi = int((beats[j - 1] + 0.08) * FS_REF) + 45, int((beats[j] - 0.08) * FS_REF) - 45
                if j == m or hi <= lo:
                    continue
                at = int(rng.integers(lo, hi))
                cut = sl.with_step(leads[at - 40:at + 40 + n], 40, n)
                zj = ((sl.jump_statistic(cut) / scale) ** 2).sum(axis=1)[36:43].max()
                hits[n][0] += 1; hits[n][1] += zj > p90; hits[n][2] += zj > p99
    say("  steps above the 90th percentile of their recording: %d of %d (largest %.1f%%)" % (sum(p > 90 for p in pct), len(pct), max(pct)))
    say("  cuts of 1, 2, 3 and 5 samples made at random times in the same recordings (%d of each size): above the recording's "
        "90th percentile %s; above its 99th percentile %s"
        % (hits[sizes[0]][0], ", ".join("%.0f%%" % (100 * hits[n][1] / hits[n][0]) for n in sizes),
           ", ".join("%.0f%%" % (100 * hits[n][2] / hits[n][0]) for n in sizes)))
    say("  watch signal: largest jump statistic between the two beats of each step against the window's other beat intervals, and "
        "the share of simulated additions of the same number of samples (at 512 Hz, before a 24 Hz low-pass and the "
        "reduction to 128 Hz) whose jump exceeds the window's 90th percentile")
    wp, power = [], []
    for s in S:
        r = s["row"]
        watch = read_signal(dataset_dir, r.participant, r.watch_record)
        t, k = s["t"], s["k"]
        z, ts = sl.watch_jump_z(watch, t, (t[k - 1], t[k]))
        null = sl.interval_maxima(z, ts, t, 0.05, skip=k)
        here = (ts > t[k - 1] + 0.05) & (ts < t[k] - 0.05) & np.isfinite(z)
        wp.append(100 * (null < z[here].max()).mean())
        n = int(round(-s["step"] * FS_REF))
        found = made = 0
        for _ in range(n_trials):
            m = int(rng.integers(3, len(t) - 2))
            if m == k:
                continue
            tau = float(rng.uniform(t[m - 1] + 0.06, t[m] - 0.06))
            added, plain = sl.watch_with_added_samples(watch, tau, n)
            z2, _ = sl.watch_jump_z(added, t + (t > tau) * n / 512.0, (t[k - 1], t[k]))
            zb, _ = sl.watch_jump_z(plain, t, (t[k - 1], t[k]))
            near = (np.abs(ts - tau) < 0.04) & np.isfinite(z2)
            if near.any():
                made += 1
                found += z2[near].max() > np.percentile(sl.interval_maxima(zb, ts, t, 0.05, skip=k), 90)
        power.append(100 * found / max(made, 1))
        say("    %-27s %5.1f%% of %d intervals smaller   simulated additions found: %3.0f%% of %d" % (r.watch_record, wp[-1], len(null), power[-1], made))
    say("  steps above the 90th percentile of their window: %d of %d (largest %.1f%%); simulated additions found: %.0f%% to %.0f%%"
        % (sum(p > 90 for p in wp), len(wp), max(wp), min(power), max(power)))


BEAT_DIFFERENCE_FORMS = (
    ("published", "published offset"),
    ("ibi", "one IBI offset per window"),
    ("ibi_other_half", "one IBI offset, from the other half of the window's beats"),
    ("ibi_reported", "IBI as reported (line; two offsets at a step)"),
    ("ibi_grid", "one IBI offset, rounded to one 12-lead sample (2 ms)"))


def _nearest(tr, pred):
    """Index of the 12-lead beat nearest each predicted time."""
    j = np.clip(np.searchsorted(tr, pred), 1, len(tr) - 1)
    return np.where(np.abs(tr[j - 1] - pred) < np.abs(tr[j] - pred), j - 1, j)


def beat_differences(table, details, tol=0.050, weight=watch_beat_weight):
    """R-peak time differences that remain after a window is aligned, one row per watch beat.

    A difference is the 12-lead R-peak time minus the watch R-peak time minus the offset of the
    window (ms), with both R-peak times refined as in the rest of the analysis. A watch beat is
    paired with the nearest 12-lead beat within ``tol`` seconds at the offset in question. The
    columns differ in the offset that is used:

        published        the published offset of the window
        ibi              one IBI offset per window: the weighted mean of the window's per-beat
                         offsets (weights by time in the window), over the beats within 10 ms
                         of their median
        ibi_other_half   the same, calculated from the even-numbered beats for an odd-numbered
                         beat and from the odd-numbered beats for an even-numbered one
        ibi_reported     the alignment as reported: the fitted line, and a line with a step in
                         the windows with a jump in the timing offset
        ibi_grid         ``ibi`` rounded to the nearest 12-lead sample in the dataset's
                         definition of the offset, the grid on which nearly all of the
                         published offsets lie
    """
    rows = []
    for r in table.itertuples():
        tw = np.asarray(details["beats_watch"][r.watch_record])
        tr = np.asarray(details["beats_ref"][r.reference_record])
        fit = details["fits"][r.watch_record]
        jump = isinstance(r.step_kind, str) and r.step_kind == "timeline"
        line = fit["offset"] + fit["slope"] * tw
        j = _nearest(tr, tw + line)
        o = tr[j] - tw
        paired = np.abs(o - line) < tol
        published = r.published_offset_s + CONV
        o_pub = tr[_nearest(tr, tw + published)] - tw
        paired_pub = np.abs(o_pub - published) < tol
        w = weight(tw) if weight is not None else np.ones(len(tw))
        inlier = paired & (np.abs(o - np.median(o[paired])) < 0.010) if paired.any() else paired
        one = np.sum(w[inlier] * o[inlier]) / np.sum(w[inlier]) if inlier.sum() >= 4 else np.nan
        other = np.full(len(tw), np.nan)
        index = np.arange(len(tw))
        for parity in (0, 1):
            use = inlier & (index % 2 == parity)
            if use.sum() >= 3:
                other[index % 2 != parity] = np.sum(w[use] * o[use]) / np.sum(w[use])
        if jump:
            model = details["steps"][r.watch_record]
            t, _, median = sp.per_beat_offsets(tw, tr, fit, WINDOW_S, absolute=True)
            coef = model["coef"]
            line = (median + coef[0] / 1e3 + coef[1] / 1e3 * tw
                    + np.where(tw >= t[int(model["k"])] - 1e-9, model["step_ms"] / 1e3, 0.0))
        grid = np.round((one - CONV) * FS_REF) / FS_REF + CONV
        for i in range(len(tw)):
            rows.append((r.watch_record, bool(r.published_alignment_reliable), jump, tw[i],
                         1e3 * (o_pub[i] - published) if paired_pub[i] else np.nan,
                         1e3 * (o[i] - one) if paired[i] else np.nan,
                         1e3 * (o[i] - other[i]) if paired[i] else np.nan,
                         1e3 * (o[i] - line[i]) if paired[i] else np.nan,
                         1e3 * (o[i] - grid) if paired[i] else np.nan))
    return pd.DataFrame(rows, columns=["watch_record", "reliable", "jump", "t"] + [c for c, _ in BEAT_DIFFERENCE_FORMS])


def check_beat_differences(table, details, say, far=10.0):
    """R-peak time differences after alignment with the published offsets and with the IBI offsets,
    in the windows flagged reliable, and the 2 ms grid on which nearly all published offsets lie."""
    D = beat_differences(table, details)
    R = D[D.reliable]

    def line(label, v):
        v = v.dropna()
        u = v[v.abs() <= far]
        q = np.percentile(u, [2.5, 25, 75, 97.5])
        say("  %-58s beats %5d, beyond %g ms %3d; within 1 ms %.1f%%, within 2 ms %.1f%%; interquartile range %+.2f to %+.2f "
            "(%.2f ms wide); central 95%% %+.2f to %+.2f; robust SD %.2f, SD %.2f, mean %+.2f"
            % (label, len(v), far, (v.abs() > far).sum(), 100 * (v.abs() <= 1).mean(), 100 * (v.abs() <= 2).mean(), q[1], q[2],
               q[2] - q[1], q[0], q[3], 1.4826 * np.median(np.abs(u - u.median())), u.std(ddof=1), u.mean()))

    say("  difference = 12-lead R-peak time minus watch R-peak time minus the offset of the window (ms), both times refined "
        "with a parabola; a watch beat is paired with the nearest 12-lead beat within 50 ms")
    say("  robust SD = 1.4826 times the median absolute deviation; SD and mean over the beats within %g ms" % far)
    say("  windows flagged reliable: %d" % R.watch_record.nunique())
    for col, label in BEAT_DIFFERENCE_FORMS:
        line(label, R[col])
    late = R[R.t > 1.0]
    say("  the same without the watch beats in the first second of a window:")
    for col, label in BEAT_DIFFERENCE_FORMS[:2]:
        line("  " + label, late[col])
    ok = R[(R.published.abs() <= far) & (R.ibi.abs() <= far)]
    rms = ok.groupby("watch_record")[["published", "ibi", "ibi_other_half"]].agg(lambda v: np.sqrt(np.mean(v.dropna() ** 2)))
    say("  per window, root mean square of the differences (ms), median (interquartile range) over %d windows:" % len(rms))
    for col, label in BEAT_DIFFERENCE_FORMS[:3]:
        say("    %-58s %.2f (%.2f to %.2f)" % (label, rms[col].median(), rms[col].quantile(0.25), rms[col].quantile(0.75)))
    say("    the published offset gives the smaller value than one IBI offset in %d of %d windows, and than the IBI offset "
        "from the other half of the beats in %d" % ((rms.published < rms.ibi).sum(), len(rms), (rms.published < rms.ibi_other_half).sum()))
    mean = ok.groupby("watch_record")[["published", "ibi_other_half"]].mean()
    say("  per window, mean difference: SD %.2f ms at the published offset (central 95%% %+.2f to %+.2f); SD %.2f ms at the IBI "
        "offset from the other half of the beats (central 95%% %+.2f to %+.2f)"
        % (mean.published.std(ddof=1), *np.percentile(mean.published, [2.5, 97.5]), mean.ibi_other_half.std(ddof=1),
           *np.percentile(mean.ibi_other_half.dropna(), [2.5, 97.5])))
    J = R[R.jump]
    say("  the %d windows with a jump in the timing offset (%d paired beats), SD of the differences within %g ms: published "
        "offset %.2f ms; one IBI offset %.2f ms; IBI as reported, two offsets %.2f ms"
        % (J.watch_record.nunique(), J.ibi.notna().sum(), far, *[J.loc[J[c].abs() <= far, c].std(ddof=1)
                                                               for c in ("published", "ibi", "ibi_reported")]))

    say("  grid of the published offsets (the dataset gives offset_s in whole milliseconds):")
    k = table.published_offset_s * FS_REF
    on_grid = np.abs(k - np.round(k)) < 1e-6
    whole_ms = np.abs(table.published_offset_s * 1e3 - np.round(table.published_offset_s * 1e3)) < 1e-6
    say("    published offsets that are a whole number of milliseconds: %d of %d" % (whole_ms.sum(), len(table)))
    say("    published offsets that are a whole number of 12-lead samples (%g ms): %d of %d; the others by method: %s"
        % (1e3 / FS_REF, on_grid.sum(), len(table), ", ".join("%s %d" % kv for kv in table.published_align_method[~on_grid].value_counts().items())))
    P = table[table.published_alignment_reliable & table.step_kind.isna() & (table.sync_status == "ibi_matching")]
    apart = np.round(P.ibi_offset_s * FS_REF) - np.round(P.published_offset_s * FS_REF)
    say("    windows flagged reliable, without a step: %d; the IBI offset rounds to the published sample in %d (%.1f%%), "
        "and to within one sample of it in %d (%.1f%%)"
        % (len(P), (apart == 0).sum(), 100 * (apart == 0).mean(), (apart.abs() <= 1).sum(), 100 * (apart.abs() <= 1).mean()))
    say("    SD of a value rounded to a grid of %g ms, from the rounding alone: %.2f ms" % (1e3 / FS_REF, 1e3 / FS_REF / np.sqrt(12)))


def correlation_lags(dataset_dir, table, details, reach=0.040, grid=0.001, skip_start=1.5, skip_end=0.3):
    """For every window, the offset that maximises the correlation of the two waveforms, as a
    difference from the offset given by the R-peaks.

    Both signals are filtered as for beat timing (0.5 to 40 Hz and a 50 Hz notch). The watch
    signal is kept at 128 Hz and lead I is read at the matching times with a cubic spline, placed
    by the fitted line of the window plus a lag. The lag runs from -reach to +reach in steps of
    ``grid`` seconds, and the maximum of the Pearson correlation is refined with a parabola. The
    first ``skip_start`` and the last ``skip_end`` seconds of the window are left out.
    """
    from scipy.interpolate import CubicSpline
    lags = np.arange(-reach, reach + grid / 2, grid)
    rows, current, spline = [], None, None
    for r in table.itertuples():
        if r.reference_record != current:
            ref = sp._prep(read_signal(dataset_dir, r.participant, r.reference_record, REFERENCE_LEAD), FS_REF)
            spline = CubicSpline((np.arange(len(ref)) + 1) / FS_REF, ref, extrapolate=False)
            current = r.reference_record
        fit = details["fits"][r.watch_record]
        w = sp._prep(read_signal(dataset_dir, r.participant, r.watch_record), FS_WATCH)
        ts = (np.arange(len(w)) + 1) / FS_WATCH
        use = (ts > skip_start) & (ts < ts[-1] - skip_end)
        base = ts[use] + fit["offset"] + fit["slope"] * ts[use]
        cc = np.full(len(lags), np.nan)
        for i, lag in enumerate(lags):
            y = spline(base + lag)
            ok = np.isfinite(y)
            if ok.sum() > 1000:
                cc[i] = np.corrcoef(w[use][ok], y[ok])[0, 1]
        lag_ms = peak = np.nan
        if np.isfinite(cc).all():
            j = int(np.argmax(cc))
            peak = cc[j]
            if 0 < j < len(cc) - 1:
                a, b, c = cc[j - 1], cc[j], cc[j + 1]
                shift = 0.5 * (a - c) / (a - 2 * b + c)
                lag_ms, peak = 1e3 * (lags[j] + shift * grid), b - 0.25 * (a - c) * shift
        rows.append(dict(watch_record=r.watch_record, participant=r.participant, reference_record=r.reference_record,
                         reliable=bool(r.published_alignment_reliable), step=isinstance(r.step_kind, str), lag_ms=lag_ms,
                         peak=peak, ibi_minus_published_ms=r.ibi_minus_published_ms))
    return pd.DataFrame(rows)


def check_correlation(dataset_dir, table, details, say):
    """The offset that maximises the correlation of the watch signal with lead I, against the
    offset given by the R-peaks."""
    X = correlation_lags(dataset_dir, table, details)
    say("  lag = offset that maximises the correlation of the watch signal with lead I, minus the offset of the fitted line "
        "through the R-peaks (ms); searched within 40 ms; both signals at 0.5 to 40 Hz with a 50 Hz notch; watch at 128 Hz")
    for label, sel in (("flagged reliable, without a step", X.reliable & ~X.step), ("flagged unreliable, without a step", ~X.reliable & ~X.step)):
        v = X.lag_ms[sel]
        none = v.isna().sum()
        v = v.dropna()
        q = np.percentile(v, [2.5, 25, 75, 97.5])
        say("  %-36s windows %d (no maximum within 40 ms: %d); mean %+.2f, median %+.2f, SD %.2f; interquartile range %+.2f "
            "to %+.2f; central 95%% %+.2f to %+.2f; beyond 2 ms %d, beyond 4 ms %d"
            % (label, len(v), none, v.mean(), v.median(), v.std(ddof=1), q[1], q[2], q[0], q[3], (v.abs() > 2).sum(), (v.abs() > 4).sum()))
    G = X[X.reliable & ~X.step].dropna(subset=["lag_ms"])
    by_rec = G.groupby("reference_record").lag_ms
    med, sd = by_rec.median(), by_rec.std(ddof=1)
    say("  by 12-lead recording (%d, windows flagged reliable without a step): median lag %+.2f to %+.2f ms, SD of the medians "
        "%.2f ms; SD of the lag within a recording: median %.2f ms (range %.2f to %.2f)"
        % (len(med), med.min(), med.max(), med.std(ddof=1), sd.median(), sd.min(), sd.max()))
    by_part = G.groupby("participant").lag_ms.median()
    say("  by participant (%d): median lag %+.2f to %+.2f ms; below -1 ms in %d, below -2 ms in %d"
        % (len(by_part), by_part.min(), by_part.max(), (by_part < -1).sum(), (by_part < -2).sum()))
    pre = G[G.reference_record.str.contains("pre_exercise")].groupby("participant").lag_ms.median()
    post = G[G.reference_record.str.contains("post_exercise")].groupby("participant").lag_ms.median()
    both = pd.concat([pre, post], axis=1, keys=["pre", "post"]).dropna()
    say("  median lag before and after exercise, by participant (%d): correlation %.2f; after minus before, mean %+.2f ms, SD %.2f ms"
        % (len(both), np.corrcoef(both.pre, both.post)[0, 1], (both.post - both.pre).mean(), (both.post - both.pre).std(ddof=1)))
    for label, sel in (("flagged reliable", X.reliable & ~X.step), ("flagged unreliable", ~X.reliable & ~X.step)):
        p = X.peak[sel].dropna()
        say("  correlation at the maximum, windows %s: median %.2f (5th to 95th percentile %.2f to %.2f)"
            % (label, p.median(), p.quantile(0.05), p.quantile(0.95)))
    say("  correlation between the lag and the published offset minus the IBI offset, windows flagged reliable without a step: %.2f"
        % np.corrcoef(G.lag_ms, -G.ibi_minus_published_ms)[0, 1])


def published_correlation_lags(dataset_dir, table, reach_s=6.0):
    """The unrefined cross-correlation lag of the published alignment, reproduced for every window
    whose published offset is derived from the signals.

    As the dataset describes its procedure: the watch window is upsampled from 128 to 500 Hz
    (polyphase, 125/32), both signals are filtered at 0.5 to 40 Hz with a 50 Hz notch, and the lag
    is the position, in whole 12-lead samples, at which the Pearson correlation of the window
    with lead I is greatest. The search here covers ``reach_s`` seconds either side of the
    published offset.
    """
    from scipy import signal

    def sliding_pearson(ref, w):
        n = len(w)
        wz = (w - w.mean()) / w.std()
        num = signal.correlate(ref, wz, mode="valid")
        c1 = np.concatenate([[0.0], np.cumsum(ref)])
        c2 = np.concatenate([[0.0], np.cumsum(ref ** 2)])
        mean = (c1[n:] - c1[:-n]) / n
        sd = np.sqrt(np.maximum((c2[n:] - c2[:-n]) / n - mean ** 2, 1e-30))
        return num / (n * sd)

    reach = int(round(reach_s * FS_REF))
    rows, current, ref = [], None, None
    for r in table[table.published_align_method != "clock_median_latency"].itertuples():
        if r.reference_record != current:
            ref = sp._prep(read_signal(dataset_dir, r.participant, r.reference_record, REFERENCE_LEAD), FS_REF)
            current = r.reference_record
        w = sp._prep(signal.resample_poly(read_signal(dataset_dir, r.participant, r.watch_record), 125, 32), FS_REF)
        centre = int(round(r.published_offset_s * FS_REF))
        lo, hi = max(0, centre - reach), min(len(ref) - len(w), centre + reach)
        cc = sliding_pearson(ref[lo:hi + len(w)], w)
        k = lo + int(np.argmax(cc))
        rows.append(dict(watch_record=r.watch_record, reference_record=r.reference_record,
                         reliable=bool(r.published_alignment_reliable), method=r.published_align_method,
                         post=r.condition == "post_exercise", lag_s=k / FS_REF, peak=float(cc.max()),
                         published_minus_lag_ms=1e3 * (r.published_offset_s - k / FS_REF),
                         ibi_minus_lag_ms=1e3 * (r.ibi_offset_s - k / FS_REF),
                         ibi_minus_published_ms=r.ibi_minus_published_ms,
                         latency_s=r.published_offset_s - r.clock_offset_s))
    return pd.DataFrame(rows)


def check_reliability_rule(dataset_dir, table, say, limit=4.0, confirmed_within=10.0):
    """The published rule that a window is reliable only if its R-peak offset is within 4 ms of the
    unrefined correlation lag, examined with a reproduction of that lag."""
    X = published_correlation_lags(dataset_dir, table)
    X["d"] = np.round(X.published_minus_lag_ms).astype(int)
    say("  lag = unrefined cross-correlation lag of the published procedure, reproduced: watch upsampled to 500 Hz, both signals "
        "at 0.5 to 40 Hz with a 50 Hz notch, greatest Pearson correlation within 6 s of the published offset, in whole 12-lead samples")
    say("  windows with a signal-derived published offset: %d (reliable %d, unreliable %d); the other %d are clock-based"
        % (len(X), X.reliable.sum(), (~X.reliable).sum(), len(table) - len(X)))
    plain = X[X.method == "xcorr"]
    say("  windows whose published offset is the unrefined lag itself (align_method xcorr): %d; published offset minus reproduced "
        "lag: %s ms" % (len(plain), ", ".join("%+d" % v for v in plain.d)))
    R = X[X.reliable]
    say("  windows flagged reliable: published offset minus reproduced lag (ms): %s; beyond %g ms: %d"
        % (", ".join("%+d: %d" % kv for kv in R.d.value_counts().sort_index().items()), limit, (R.d.abs() > limit).sum()))
    say("  windows flagged reliable: IBI offset minus reproduced lag: median %+.2f ms (range %+.2f to %+.2f); beyond %g ms: %d"
        % (R.ibi_minus_lag_ms.median(), R.ibi_minus_lag_ms.min(), R.ibi_minus_lag_ms.max(), limit, (R.ibi_minus_lag_ms.abs() > limit).sum()))
    med = R.groupby("reference_record").ibi_minus_lag_ms.median()
    at_limit = R.d.abs() == int(limit)
    rec_med = R.reference_record.map(med)
    say("  windows flagged reliable whose published offset is exactly %g ms from the lag: %d" % (limit, at_limit.sum()))
    for label, sel in (("below 0.5 ms", rec_med < 0.5), ("0.5 to 1.5 ms", (rec_med >= 0.5) & (rec_med < 1.5)),
                       ("1.5 to 2.5 ms", (rec_med >= 1.5) & (rec_med < 2.5)), ("above 2.5 ms", rec_med >= 2.5)):
        say("    recordings whose median IBI offset minus lag is %-14s %2d recordings, %3d windows, %2d at the limit (%.1f%%)"
            % (label + ":", R.reference_record[sel].nunique(), sel.sum(), (at_limit & sel).sum(), 100 * (at_limit & sel).sum() / max(sel.sum(), 1)))
    U = X[~X.reliable].copy()
    U["confirmed"] = U.ibi_minus_published_ms.abs() <= confirmed_within
    C, F = U[U.confirmed], U[~U.confirmed]
    say("  windows flagged unreliable with a signal-derived published offset: %d; published offset within %g ms of the IBI or "
        "fallback offset (confirmed): %d; differing: %d" % (len(U), confirmed_within, len(C), len(F)))
    say("  confirmed: published offset minus reproduced lag (ms): %s" % ", ".join("%+d: %d" % kv for kv in C.d.value_counts().sort_index().items()))
    over = C[C.d.abs() > limit]
    say("  confirmed: published offset more than %g ms from the lag: %d of %d (%s); IBI offset more than %g ms from the lag: %d"
        % (limit, len(over), len(C), ", ".join("%s %+d ms, recording median %+.2f ms" % (w, d, med.get(rr, np.nan))
                                               for w, d, rr in zip(over.watch_record, over.d, over.reference_record)),
           limit, (C.ibi_minus_lag_ms.abs() > limit).sum()))
    lat = X.latency_s - X.groupby("reference_record").latency_s.transform("median")
    say("  confirmed: latency (published offset minus clock offset) furthest from the median of its recording: %.2f s"
        % lat[C.index].abs().max())
    say("  confirmed: correlation at the lag, median %.2f (range %.2f to %.2f); windows flagged reliable, median %.2f; recorded "
        "after exercise %d of %d" % (C.peak.median(), C.peak.min(), C.peak.max(), R.peak.median(), C.post.sum(), len(C)))
    say("  confirmed: median IBI offset minus lag of their recordings, median %.2f ms; of the recordings of all reliable windows, "
        "median %.2f ms" % (C.reference_record.map(med).median(), rec_med.median()))
    say("  differing: reproduced lag more than 50 ms from the IBI or fallback offset in %d of %d; within %g ms of the published "
        "offset in %d" % ((F.ibi_minus_lag_ms.abs() > 50).sum(), len(F), limit, (F.d.abs() <= limit).sum()))


def main(dataset_dir, out_txt, only):
    buf = io.StringIO()

    def say(text=""):
        print(text, flush=True)
        buf.write(text + "\n")

    table, details = align_dataset(dataset_dir)
    titles = dict(
        dataset="DATASET",
        mismatched="MISMATCHED RECORDINGS (no true match exists)",
        degraded="GAP-TOLERANT FALLBACK ON DEGRADED COPIES",
        leave_one_out="GAP-TOLERANT FALLBACK, LEAVE-ONE-OUT",
        leads="REFERENCE LEAD",
        fiducial="TIMING POINT",
        steps="STEPS WITHIN A WINDOW",
        step_times="TIME OF EACH STEP BETWEEN ITS TWO R-PEAKS",
        step_origin="SEARCH FOR A CUT IN EITHER SIGNAL AT EACH STEP",
        clock_rate="RATE ACROSS WINDOWS, FROM THE CLOCK STAMPS",
        interruptions="CHANGES OF SEVERAL SECONDS AND INTERRUPTIONS OF THE 12-LEAD SIGNAL",
        window_start="TIMING ERROR OF A WATCH BEAT AGAINST ITS TIME IN THE WINDOW",
        subsample="TIMING ERROR OF A BEAT AGAINST THE POSITION OF ITS R-PEAK WITHIN THE SAMPLE PERIOD",
        weights="EFFECT OF WEIGHTING WATCH BEATS BY THEIR TIME IN THE WINDOW",
        scatter="SCATTER OF THE PAIRED BEATS ABOUT THE FIT",
        beat_differences="R-PEAK TIME DIFFERENCES AFTER ALIGNMENT, PUBLISHED AND IBI OFFSETS",
        correlation="OFFSET THAT MAXIMISES THE CORRELATION OF THE WAVEFORMS",
        reliability_rule="PUBLISHED RELIABILITY RULE (R-peak offset within 4 ms of the correlation lag)")
    for name in only:
        t0 = time.time()
        say(titles[name])
        if name == "dataset":
            check_dataset(dataset_dir, table, say)
        elif name == "mismatched":
            check_mismatched(table, details, say)
        elif name == "degraded":
            check_degraded(table, details, say)
        elif name == "leave_one_out":
            check_leave_one_out(table, details, say)
        elif name == "leads":
            check_leads(dataset_dir, table, say)
        elif name == "fiducial":
            check_fiducial(dataset_dir, table, say)
        elif name == "steps":
            check_steps(dataset_dir, table, details, say)
        elif name == "step_times":
            check_step_times(dataset_dir, table, details, say)
        elif name == "step_origin":
            check_step_origin(dataset_dir, table, details, say)
        elif name == "clock_rate":
            check_clock_rate(table, say)
        elif name == "interruptions":
            check_interruptions(dataset_dir, table, details, say)
        elif name == "window_start":
            check_window_start(dataset_dir, table, details, say)
        elif name == "subsample":
            check_subsample(table, details, say)
        elif name == "weights":
            check_weights(dataset_dir, table, details, say)
        elif name == "scatter":
            check_scatter(table, details, say)
        elif name == "beat_differences":
            check_beat_differences(table, details, say)
        elif name == "correlation":
            check_correlation(dataset_dir, table, details, say)
        elif name == "reliability_rule":
            check_reliability_rule(dataset_dir, table, say)
        print("  (%.0f s)" % (time.time() - t0), flush=True)
        say()

    os.makedirs(os.path.dirname(os.path.abspath(out_txt)), exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print("written:", os.path.abspath(out_txt))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    only = ALL
    if "--only" in args:
        i = args.index("--only")
        only = tuple(args[i + 1].split(","))
        del args[i:i + 2]
        unknown = [n for n in only if n not in ALL]
        if unknown:
            sys.exit("unknown check: %s (choose from %s)" % (", ".join(unknown), ", ".join(ALL)))
    if not args:
        sys.exit(__doc__)
    main(args[0], args[1] if len(args) > 1 else DEFAULT_OUTPUT, only)
