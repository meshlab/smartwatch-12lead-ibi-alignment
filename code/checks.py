#!/usr/bin/env python3
"""Controls and robustness checks quoted in the report.

Usage
-----
    python checks.py <dataset_dir> [output.txt] [--only name,name,...]

Checks (names for --only):

    mismatched     every window matched against another participant's recording, where no
                   true match exists: how many does IBI matching falsely accept?
    degraded       the gap-tolerant fallback on degraded copies of windows whose offset is
                   known from IBI matching
    leave_one_out  each IBI-synchronised window recovered from its neighbours by the fallback
    leads          12-lead beats taken from lead II and V5 instead of lead I
    fiducial       the downward QRS deflection timed instead of the R-peak, in recordings
                   where it is the larger deflection in lead I

The default output is ../results/checks.txt (the text is also printed).
All checks together take about eight minutes.
"""
import io
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import sync_pipeline as sp
from run_alignment import CONV, FS_REF, REFERENCE_LEAD, align_dataset, read_signal

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT = os.path.join(HERE, "..", "results", "checks.txt")
ALL = ("mismatched", "degraded", "leave_one_out", "leads", "fiducial")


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
                                       details["beats_ref"][other], g.clock_offset_s.values)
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
            out = sp.refine_from_neighbours(tw, tr, off_pred)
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
        out = sp.refine_from_neighbours(tw, tr, off_pred)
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
    say("  misses (prediction error in s, status):")
    for _, m in miss.iterrows():
        say("    %s  %+.2f  %s" % (m.watch_record, m.prediction_error_s, m.status))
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


def main(dataset_dir, out_txt, only):
    buf = io.StringIO()

    def say(text=""):
        print(text, flush=True)
        buf.write(text + "\n")

    table, details = align_dataset(dataset_dir)
    titles = dict(
        mismatched="MISMATCHED RECORDINGS (no true match exists)",
        degraded="GAP-TOLERANT FALLBACK ON DEGRADED COPIES",
        leave_one_out="GAP-TOLERANT FALLBACK, LEAVE-ONE-OUT",
        leads="REFERENCE LEAD",
        fiducial="TIMING POINT")
    for name in only:
        t0 = time.time()
        say(titles[name])
        if name == "mismatched":
            check_mismatched(table, details, say)
        elif name == "degraded":
            check_degraded(table, details, say)
        elif name == "leave_one_out":
            check_leave_one_out(table, details, say)
        elif name == "leads":
            check_leads(dataset_dir, table, say)
        elif name == "fiducial":
            check_fiducial(dataset_dir, table, say)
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
