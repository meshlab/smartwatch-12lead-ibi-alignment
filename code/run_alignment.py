#!/usr/bin/env python3
"""Synchronise every smartwatch window of the PhysioNet dataset "Simultaneous smartwatch and
12-lead electrocardiograms from healthy adults at rest before and after exercise" (v1.0.0)
with its 12-lead recording, and compare with the published alignment.csv.

Usage
-----
    python run_alignment.py <dataset_dir> [output.csv]

<dataset_dir> is the folder that holds records.csv, alignment.csv and P01 ... P32.
The default output is ../results/ibi_vs_published_alignment.csv.

Each window is located by inter-beat-interval (IBI) matching (sync_pipeline.sync_recording).
Watch beats near the start of a window are timed less well, so beats are weighted by their
time in the window (watch_beat_weight) in the IBI distance and in every line fit.
A window with no IBI solution is predicted from the clock gap of its nearest synchronised
neighbours and refined by gap-tolerant beat matching (sync_pipeline.refine_from_neighbours).

A second stage then tests every IBI-synchronised window for a step in the offset partway
through it (sync_pipeline.fit_line_and_step). A window with a step in the sample timeline
gets two offsets: ibi_offset_s becomes the offset of the part after the step, which is the
one that holds at the window close, and ibi_offset_before_step_s is the offset of the part
before it. The single offset of the first stage is kept as first_stage_offset_s. The published
alignment has one offset per window, so in such a window it is compared with the offset of the
part that holds more of the paired beats (compared_part; ibi_minus_published_ms).
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import wfdb

import sync_pipeline as sp

FS_WATCH, FS_REF = 128.0, 500.0
WINDOW_S = 30.0
REFERENCE_LEAD = "I"

# Offsets inside sync_pipeline use end-of-sample time stamps (sample k at (k + 1) / fs on
# both devices). The dataset's offset_s runs from the first sample of the 12-lead recording
# to the first sample of the window. The two differ by this constant (-5.8125 ms).
CONV = 1.0 / FS_REF - 1.0 / FS_WATCH

COLUMNS = [
    "participant", "watch_record", "reference_record", "condition", "published_offset_s",
    "published_alignment_reliable", "published_align_method", "sync_status", "ibi_offset_s",
    "ibi_offset_end_of_sample_s", "ibi_minus_published_ms", "drift_ppm", "drift_se_ppm",
    "ibi_run_length", "runs_agreeing", "beats_watch", "beats_12lead", "beats_paired",
    "residual_sd_ms", "slip_ratio", "clock_offset_s", "clock_gap_s", "neighbour_score",
    "neighbour_next_best", "neighbour_best_decoy",
    # second stage: filled only for windows with a step
    "step_kind", "step_time_s", "step_ms", "step_se_ms", "ibi_offset_before_step_s",
    "first_stage_offset_s", "beats_before_step", "beats_after_step", "compared_part",
]
STEP_COLUMNS = COLUMNS[-9:]
MIN_BEATS_STEP_TEST = 16

# Watch beats near the start of a window are timed less well than the rest (the "window_start"
# check in checks.py measures it). Relative to a beat in the middle of the window, the
# variance of a beat's timing error at time t (s) into the window is
#     1 + START_FAST * exp(-t / START_FAST_TAU) + START_SLOW * exp(-t / START_SLOW_TAU),
# estimated from this dataset's 643 IBI-synchronised windows. Beats are weighted by its
# inverse wherever a line is fitted or IBI runs are compared. The constants were fitted
# twice: first to the residuals of unweighted fits, then to those of fits weighted by the
# first result. The "window_start" check prints what a further round would give.
START_FAST, START_FAST_TAU = 650.0, 0.13
START_SLOW, START_SLOW_TAU = 2.7, 4.2


def watch_beat_weight(t):
    """Relative weight of a watch beat from its time in the window (s): close to 1 from the
    middle of the window on, and about 0.02 at 0.35 s, 0.26 at 0.9 s, 0.5 at 4 s and 0.8 at
    10 s."""
    t = np.asarray(t, float)
    return 1.0 / (1.0 + START_FAST * np.exp(-t / START_FAST_TAU) + START_SLOW * np.exp(-t / START_SLOW_TAU))

DEFAULT_OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                              "ibi_vs_published_alignment.csv")


def read_signal(dataset_dir, participant, record, lead=None):
    """One channel of a WFDB record: the named lead, or the first channel."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = wfdb.rdrecord(os.path.join(dataset_dir, participant, record))
    return rec.p_signal[:, rec.sig_name.index(lead) if lead else 0]


def read_alignment(dataset_dir):
    """alignment.csv with the offset implied by the two device clocks (1 s resolution) added."""
    records = pd.read_csv(os.path.join(dataset_dir, "records.csv"))
    ali = pd.read_csv(os.path.join(dataset_dir, "alignment.csv"))
    start = pd.to_datetime(records.set_index("record").start_datetime_local)
    ali["clock_offset_s"] = (ali.watch_record.map(start) - ali.reference_record.map(start)).dt.total_seconds()
    return ali


def first_sample_offset(fit):
    """Position of the window's first sample in the 12-lead recording, dataset definition."""
    return fit["offset"] + fit["slope"] / FS_WATCH - CONV


def neighbour_prediction(rec_rows, row):
    """Offset of a window predicted from the clock gap of the nearest IBI-synchronised
    windows before and after it in the same recording (end-of-sample convention)."""
    solved = [r for r in rec_rows if r["sync_status"] == "ibi_matching" and r is not row]
    before = [r for r in solved if r["clock_offset_s"] < row["clock_offset_s"]]
    after = [r for r in solved if r["clock_offset_s"] > row["clock_offset_s"]]
    gaps = ([max(before, key=lambda r: r["clock_offset_s"])["_gap"]] if before else []) + \
           ([min(after, key=lambda r: r["clock_offset_s"])["_gap"]] if after else [])
    if not gaps:
        return None
    return row["clock_offset_s"] + float(np.mean(gaps)) + CONV


def second_stage(dataset_dir, table, details, weight=watch_beat_weight):
    """Find the windows with a step in the offset and give each part its own offset.

    Every IBI-synchronised window with at least MIN_BEATS_STEP_TEST paired beats is fitted
    with a line and with a line that has one step. A window has a step if the step model
    improves the Bayesian information criterion by more than it does in 99.9% of simulated
    step-free windows.

    ``step_kind`` is ``"watch_waveform"`` if the watch's own timing point (its downward QRS
    deflection relative to its R-peak) changes across the step by more than three standard
    errors, and ``"timeline"`` otherwise.

    For a ``"timeline"`` step the window's row is rewritten from the step model:
    ``ibi_offset_s`` (and its end-of-sample form) becomes the offset of the part after the
    step, ``ibi_offset_before_step_s`` the offset of the part before it, and the drift and
    residual SD those of the step model. ``beats_before_step`` and ``beats_after_step`` are
    the numbers of paired beats in the two parts. The published alignment gives the window one
    offset, so ``ibi_minus_published_ms`` compares it with the offset of the part that holds
    more of the paired beats, named in ``compared_part`` ("before" or "after"; the part after
    the step if the two hold the same number).
    The single offset of the first stage moves to ``first_stage_offset_s``. A
    ``"watch_waveform"`` step is recorded but the row is otherwise left as it was.

    Fills ``table`` in place and returns the step model of each window with a step (also
    stored as ``details["steps"]``). ``details["pairs_second_stage"]`` holds the paired
    beats of every window with the timeline steps taken out of the per-beat offsets.
    """
    data = {}
    for r in table[table.sync_status == "ibi_matching"].itertuples():
        t, o, median = sp.per_beat_offsets(details["beats_watch"][r.watch_record],
                                           details["beats_ref"][r.reference_record],
                                           details["fits"][r.watch_record], WINDOW_S, absolute=True)
        if len(t) >= MIN_BEATS_STEP_TEST:
            data[r.watch_record] = (t, o, median)
    threshold = sp.step_test_threshold([t for t, _o, _m in data.values()], weight=weight)
    steps = {}
    corrected = dict(details["pairs"])
    index = table.set_index("watch_record")
    for w, (t, o, median) in data.items():
        model = sp.fit_line_and_step(t, o, weight=weight)
        if model["bic_gain"] <= threshold:
            continue
        row = index.loc[w]
        tw = details["beats_watch"][w]
        tw_down = sp.rpeak_times(read_signal(dataset_dir, row.participant, w), FS_WATCH, -1)
        change, change_se = sp.change_across(tw, sp.nearest_difference(tw, tw_down), model["step_t"])
        kind = "watch_waveform" if abs(change) > 3 * change_se else "timeline"
        model.update(threshold=threshold, kind=kind, watch_timing_change_ms=change, watch_timing_change_se=change_se)
        steps[w] = model
        here = table.watch_record == w
        table.loc[here, ["step_kind", "step_time_s", "step_ms", "step_se_ms"]] = [
            kind, model["step_t"], model["step_ms"], model["step_se"]]
        if kind != "timeline":
            continue
        before, after = sp.step_offsets(model, median, WINDOW_S)
        n_before, n_after = int(model["k"]), int(model["n"] - model["k"])     # paired beats in each part
        compared = "after" if n_after >= n_before else "before"
        table.loc[here, ["first_stage_offset_s", "ibi_offset_before_step_s", "ibi_offset_end_of_sample_s",
                         "ibi_offset_s", "ibi_minus_published_ms", "drift_ppm", "drift_se_ppm", "residual_sd_ms",
                         "beats_before_step", "beats_after_step"]] = [
            row.ibi_offset_s, before - CONV, after, after - CONV,
            1e3 * ((after if compared == "after" else before) - CONV - row.published_offset_s),
            model["slope_step"], model["slope_step_se"], model["sd_step"], n_before, n_after]
        table.loc[here, "compared_part"] = compared
        tp, op = details["pairs"][w]
        corrected[w] = (tp, op - 1e-3 * model["step_ms"] * (tp > model["step_t"]))
    details["steps"] = steps
    details["pairs_second_stage"] = corrected
    return steps


def align_dataset(dataset_dir, reference_lead=REFERENCE_LEAD, polarity=1, weight=watch_beat_weight):
    """Run the whole alignment.

    Parameters
    ----------
    dataset_dir : str
        Folder that holds records.csv, alignment.csv and P01 ... P32.
    reference_lead : str
        Lead of the 12-lead recording that supplies the reference beats.
    polarity : int or dict
        1 times the R-peak in both signals (the default); -1 times the downward QRS
        deflection. A dict maps reference_record to 1 or -1 (records not listed use 1).
    weight : callable or None
        Weight of a watch beat as a function of its time in the window (s). The default is
        watch_beat_weight. None gives every beat the same weight.

    Returns
    -------
    table : DataFrame
        One row per watch window, in the order of alignment.csv, with COLUMNS.
    details : dict
        ``beats_watch[watch_record]`` and ``beats_ref[reference_record]``: beat times (s,
        end-of-sample stamps); ``fits[watch_record]``: the accepted fit (or None);
        ``pairs[watch_record]``: the paired beats of that fit as (window beat times,
        per-beat offsets), both from the first stage; ``steps[watch_record]`` and
        ``pairs_second_stage``: see ``second_stage``.
    """
    ali = read_alignment(dataset_dir)
    rows = []
    details = dict(beats_watch={}, beats_ref={}, fits={}, pairs={})

    for ref_name, grp in ali.groupby("reference_record", sort=True):
        participant = grp.participant.iloc[0]
        pol = polarity.get(ref_name, 1) if isinstance(polarity, dict) else polarity
        tr = sp.rpeak_times(read_signal(dataset_dir, participant, ref_name, reference_lead), FS_REF, pol)
        beats = {w: sp.rpeak_times(read_signal(dataset_dir, participant, w), FS_WATCH, pol) for w in grp.watch_record}
        results, _ = sp.sync_recording([beats[w] for w in grp.watch_record], tr, grp.clock_offset_s.values,
                                       weight=weight)
        details["beats_ref"][ref_name] = tr
        details["beats_watch"].update(beats)

        rec_rows = []
        for (fit, pairs), (_, a) in zip(results, grp.iterrows()):
            ok = fit["ok"]
            rec_rows.append(dict(
                participant=a.participant, watch_record=a.watch_record, reference_record=ref_name,
                condition=a.condition, published_offset_s=a.offset_s,
                published_alignment_reliable=bool(a.alignment_reliable),
                published_align_method=a.align_method, clock_offset_s=a.clock_offset_s,
                beats_watch=len(beats[a.watch_record]),
                sync_status="ibi_matching" if ok else "not_synchronised",
                ibi_run_length=fit["L"] if ok else np.nan,
                runs_agreeing=fit["n_agree"] if ok else np.nan,
                slip_ratio=fit["slip_ratio"] if ok else np.nan,
                neighbour_score=np.nan, neighbour_next_best=np.nan, neighbour_best_decoy=np.nan,
                _fit=fit if ok else None, _pairs=pairs if ok else None,
                _gap=first_sample_offset(fit) - a.clock_offset_s if ok else np.nan))

        # Windows without an IBI solution: predict from the neighbours, then refine.
        for row in rec_rows:
            if row["_fit"] is not None:
                continue
            off_pred = neighbour_prediction(rec_rows, row)
            if off_pred is None:
                continue
            ref = sp.refine_from_neighbours(beats[row["watch_record"]], tr, off_pred, weight=weight)
            row.update(neighbour_score=ref["score"], neighbour_next_best=ref["next_best"],
                       neighbour_best_decoy=ref["best_decoy"])
            if ref["status"] != "not_synchronised":
                row.update(sync_status=ref["status"], _fit=ref["fit"], _pairs=ref["pairs"])

        for row in rec_rows:
            fit, pairs = row.pop("_fit"), row.pop("_pairs")
            row.pop("_gap")
            details["fits"][row["watch_record"]] = fit
            details["pairs"][row["watch_record"]] = pairs
            if fit is not None:
                row["ibi_offset_end_of_sample_s"] = fit["offset_close"]     # at the window close
                row["ibi_offset_s"] = fit["offset_close"] - CONV            # same alignment, dataset definition
                row["ibi_minus_published_ms"] = 1e3 * (row["ibi_offset_s"] - row["published_offset_s"])
                row["drift_ppm"] = 1e6 * fit["slope"]
                row["drift_se_ppm"] = 1e6 * fit["slope_se"]
                row["beats_12lead"] = fit["n_ref"]
                row["beats_paired"] = fit["n_inl"]
                row["residual_sd_ms"] = 1e3 * fit["resid_sd"]
                row["clock_gap_s"] = first_sample_offset(fit) - row["clock_offset_s"]
            rows.append(row)

    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    table = table.set_index("watch_record").loc[ali.watch_record].reset_index()[COLUMNS]
    for column in ("step_kind", "compared_part"):
        table[column] = table[column].astype(object)
    second_stage(dataset_dir, table, details, weight=weight)
    return table, details


def main(dataset_dir, out_csv):
    table, _ = align_dataset(dataset_dir)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    table.round(6).to_csv(out_csv, index=False)
    print("windows: %d" % len(table))
    print(table.sync_status.value_counts().to_string())
    rel = table[table.published_alignment_reliable & (table.sync_status == "ibi_matching")]
    d = rel.ibi_minus_published_ms
    print("windows flagged reliable and synchronised by IBI matching: %d; difference from published offset: "
          "mean %.2f ms, SD %.2f ms, largest %.2f ms" % (len(rel), d.mean(), d.std(), d.abs().max()))
    print("windows with a step (second stage): %d" % table.step_kind.notna().sum())
    print(table.step_kind.value_counts().to_string())
    print("written:", os.path.abspath(out_csv))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT)
