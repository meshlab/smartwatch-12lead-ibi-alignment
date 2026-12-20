#!/usr/bin/env python3
"""Draw the seven figures of the report.

Usage
-----
    python make_figures.py <dataset_dir> [output_dir] [--only fig6,...]

The default output folder is ../report/figures. Takes about one minute. With --only, just the
named figures (fig1 to fig7) are drawn.

    fig1_peak_refinement.png   three watch R-peaks at 128 Hz, with the parabola that refines
                               each peak time, and the 12-lead signal for comparison
    fig2_summary.png           agreement with the published offsets (histogram and cumulative
                               distribution), mean offset by time in the window, and the gap
                               between the two device clocks
    fig3_beat_differences.png  R-peak time differences that remain after alignment with the
                               published offsets and with the IBI offsets
    fig4_overlay.png           watch signal and 12-lead lead I overlaid for one window, at
                               the published offset and at the IBI offset
    fig5_steps.png             per-beat offsets of the six windows where a step fits best
    fig6_step_times.png        the 68% and 95% intervals for the time of each step, on the
                               watch signal between its two R-peaks (reads
                               ../results/step_times.csv, which checks.py writes)
    fig7_drift.png             distribution of the drift rate within a window, and each
                               window's rate against its standard error
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from matplotlib.patches import Patch

import step_location as sl
import sync_pipeline as sp
from checks import STEP_TIMES_CSV, beat_differences, drift_distribution, find_steps, offset_steps
from report_numbers import OVERLAY_SPAN, OVERLAY_WINDOW, binned_offsets, overlay_distances, pooled_drift
from run_alignment import CONV, FS_REF, FS_WATCH, REFERENCE_LEAD, align_dataset, read_signal

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT = os.path.join(HERE, "..", "report", "figures")

BLUE, ORANGE, DARK, GREY = "#1F4E79", "#B8730F", "#222222", "#6B6B6B"
VERMILION = "#D55E00"


def apply_style():
    """Open frame, three text sizes (9, 8, 7 pt), 400 dpi."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.titleweight": "normal", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# The window drawn in Figure 1: among the windows flagged reliable, recorded before exercise and
# without a step, the one whose residual SD is nearest the median of those windows.
REFINEMENT_WINDOW = "P20_watch_08_pre_exercise"
REFINEMENT_SHIFTS = (-0.4, 0.0, 0.4)        # wanted position of the peak, in samples from the largest sample


def figure_refinement(dataset_dir, table, details, window=REFINEMENT_WINDOW, shifts=REFINEMENT_SHIFTS):
    """Figure 1: parabolic refinement of three watch R-peaks, with the 12-lead signal for comparison.

    The three beats are the paired beats between 5 and 25 s of the window whose refined peak lies
    nearest ``shifts`` (in samples) from the largest sample.
    """
    row = table.set_index("watch_record").loc[window]
    fit = details["fits"][window]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xw = wfdb.rdrecord(os.path.join(dataset_dir, row.participant, window)).p_signal[:, 0]
        rec = wfdb.rdrecord(os.path.join(dataset_dir, row.participant, row.reference_record))
    yw = sp._prep(xw, FS_WATCH)
    yr = sp._prep(rec.p_signal[:, rec.sig_name.index(REFERENCE_LEAD)], FS_REF)
    t_ref = (np.arange(len(yr)) + 1) / FS_REF                # end-of-sample time stamps

    tp, op = details["pairs"][window]
    x = (tp - 1.0 / FS_WATCH) * FS_WATCH                     # refined peak position, in samples
    largest = np.round(x).astype(int)
    d = x - largest                                           # refined minus largest sample, in samples
    ok = (tp >= 5) & (tp <= 25)
    chosen = [int(np.flatnonzero(ok)[np.argmin(np.abs(d[ok] - s))]) for s in shifts]

    ms = 1e3 / FS_WATCH
    span = 4                                                  # samples drawn either side of the largest
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, constrained_layout=True)
    titles = ("Peak before the largest sample", "Peak near the largest sample", "Peak after the largest sample")
    info = []
    for ax, b, title, letter in zip(axs, chosen, titles, "abc"):
        i = largest[b]
        k = np.arange(-span, span + 1)
        seg = yw[i + k]
        lo, hi = seg.min(), yw[i]
        z = (seg - lo) / (hi - lo)

        # 12-lead signal on the window's time axis, placed by the window's fitted line
        offset = fit["offset"] + fit["slope"] * tp[b]
        rel = 1e3 * (t_ref - offset - (i + 1) / FS_WATCH)     # ms from the largest watch sample
        m = np.abs(rel) <= (span + 0.3) * ms
        zr = (yr[m] - yr[m].min()) / (yr[m].max() - yr[m].min())
        ref_peak = 1e3 * (tp[b] + op[b] - offset - (i + 1) / FS_WATCH)

        # parabola through the largest sample and its two neighbours
        a2, a1, a0 = np.polyfit([-1, 0, 1], z[span - 1:span + 2], 2)
        xx = np.linspace(-1.35, 1.35, 100)
        top = a0 + a1 * d[b] + a2 * d[b] ** 2

        ax.plot(rel[m], zr, color=GREY, lw=1.0, zorder=1, label="12-lead lead I (500 Hz)")
        ax.plot(k * ms, z, color=BLUE, lw=0.6, alpha=0.5, zorder=2)
        ax.scatter(k * ms, z, s=16, color=BLUE, zorder=4, label="watch sample (128 Hz)")
        ax.plot(xx * ms, a0 + a1 * xx + a2 * xx ** 2, color=VERMILION, lw=1.4, zorder=3,
                label="parabola through three samples")
        ax.plot([d[b] * ms] * 2, [-0.06, top], color=VERMILION, lw=1.0, ls=(0, (4, 1.5)), zorder=3,
                label="refined watch R-peak")
        ax.scatter([ref_peak], [1.13], marker="v", s=28, color=DARK, zorder=5, label="12-lead R-peak")
        ax.set_title(title)
        ax.set_xticks(np.arange(-4, 5, 2) * ms)                # every second sample is labelled
        ax.set_xticklabels([("%.1f" % v).replace("-", "\u2212") if v else "0" for v in np.arange(-4, 5, 2) * ms])
        ax.set_xticks(np.arange(-4, 5) * ms, minor=True)       # one tick per watch sample
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlim(-(span + 0.3) * ms, (span + 0.3) * ms)
        ax.set_ylim(-0.06, 1.42)
        ax.set_xlabel("Time from largest watch sample (ms)")
        ax.text(0.03, 0.97, "refined watch peak: %s ms\n12-lead peak: %s ms"
                % tuple(("%+.1f" % v).replace("-", "\u2212") for v in (d[b] * ms, ref_peak)),
                transform=ax.transAxes, ha="left", va="top", fontsize=7, color="#333333")
        panel_letter(ax, letter)
        info.append((float(tp[b]), float(d[b]), float(d[b] * ms), float(ref_peak)))
    axs[0].set_ylabel("Amplitude (normalised)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, handletextpad=0.4, columnspacing=1.5)
    fig.refinement_info = info
    return fig


def figure_summary(table, details):
    """Figure 2: four panels."""
    ibi = table.sync_status == "ibi_matching"
    T = table[ibi]
    diff = table.ibi_minus_published_ms[ibi & table.published_alignment_reliable]

    # mean per-beat offset by time in the window, with the steps in the sample timeline taken out
    # (second stage); the first second is its own bin, and intervals come from resampling participants
    pairs = details["pairs_second_stage"]
    bins, t_zero = binned_offsets(T, pairs)
    mid = 0.5 * (bins.from_s + bins.to_s).values
    est, se, _, _ = pooled_drift(T, pairs)

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    axs = axs.ravel()

    ax = axs[0]
    ax.hist(diff, bins=np.arange(-6, 6.01, 0.25), color=BLUE, alpha=0.9)
    ax.set_xlabel("IBI offset \u2212 published offset (ms)")
    ax.set_ylabel("Windows")
    ax.set_title("Difference from published offset")
    ax.set_xlim(-6, 6)
    ax.annotate("%d windows\nSD %.2f ms" % (len(diff), diff.std()), xy=(0.97, 0.95), xycoords="axes fraction",
                ha="right", va="top", fontsize=8, color="#333333")

    # cumulative distribution of the absolute difference: the share of windows in which the two
    # offsets agree to within the value on the x axis
    ax = axs[1]
    size = np.sort(np.abs(diff.values))
    share = 100.0 * np.arange(1, len(size) + 1) / len(size)
    lowest = 0.01
    ax.step(np.r_[lowest, np.maximum(size, lowest)], np.r_[100.0 * (size < lowest).mean(), share], where="post",
            color=BLUE, lw=1.2)
    for limit, above in ((1.0, False), (2.0, True)):          # each label sits on its own guide line
        within = 100.0 * (size <= limit).mean()
        ax.plot([limit, limit], [0, within], color=GREY, lw=0.6, ls=":")
        ax.plot([lowest, limit], [within, within], color=GREY, lw=0.6, ls=":")
        ax.text(0.013, within + (1.5 if above else -1.5), "%.1f%% within %g ms" % (within, limit), fontsize=8,
                color="#333333", va="bottom" if above else "top")
    ax.set_xscale("log")
    ax.set_xlim(lowest, 10)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Absolute difference from published offset (ms)")
    ax.set_ylabel("Windows (%)")
    ax.set_title("Cumulative distribution of the difference")

    ax = axs[2]
    ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
    err = np.vstack([bins.mean_ms - bins.lo_ms, bins.hi_ms - bins.mean_ms])
    ax.errorbar(mid[1:], bins.mean_ms[1:], yerr=err[:, 1:], fmt="o", ms=3.5, color=BLUE, elinewidth=0.9, capsize=0)
    ax.errorbar(mid[:1], bins.mean_ms[:1], yerr=err[:, :1], fmt="o", ms=4, mfc="white", mec=BLUE, ecolor=BLUE,
                elinewidth=0.9, capsize=0)
    xx = np.array([0, 30])
    ax.plot(xx, est * 1e-3 * (xx - t_zero), color=GREY, lw=1.0, ls="--")
    ax.annotate("first second", xy=(mid[0] + 0.5, bins.mean_ms[0]), xytext=(4.5, bins.mean_ms[0] - 0.12),
                fontsize=8, color="#333333", va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    ax.annotate("pooled slope\n%.1f \u00b1 %.1f ppm" % (est, se), xy=(22, est * 1e-3 * (22 - t_zero)), xytext=(13.5, 0.28),
                fontsize=8, color="#333333", va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    ax.set_xlabel("Time in watch window (s)")
    ax.set_ylabel("Mean offset about\nwindow mean (ms)")
    ax.set_title("Mean offset by time in window")
    ax.set_ylim(-0.75, 0.38)
    ax.set_yticks([-0.6, -0.4, -0.2, 0, 0.2])
    ax.set_xlim(-1, 31)
    ax.set_xticks([0, 10, 20, 30])

    ax = axs[3]
    number = T.participant.str[1:].astype(int)
    for cond, colour, marker, dx, label in (("pre_exercise", BLUE, "o", -0.2, "before exercise"),
                                            ("post_exercise", ORANGE, "^", 0.2, "after exercise")):
        m = T.condition == cond
        ax.scatter(number[m] + dx, T.clock_gap_s[m], s=7, marker=marker, color=colour, alpha=0.6, linewidths=0, label=label)
    ax.set_xlabel("Participant")
    ax.set_ylabel("Offset \u2212 clock-stamp offset (s)")
    ax.set_title("Offset against device clocks")
    ax.set_xticks([1, 8, 16, 24, 32])
    ax.set_ylim(-8, 82)
    ax.set_xlim(0, 33)
    ax.legend(loc="upper left", handletextpad=0.2)

    for a, letter in zip(axs, "abcd"):
        panel_letter(a, letter)
    return fig


def figure_beat_differences(table, details, limit=4.0, width=0.1):
    """Figure 3: R-peak time differences that remain after alignment, in the windows flagged
    reliable, with the published offsets and with one IBI offset per window."""
    D = beat_differences(table, details)
    R = D[D.reliable]
    edges = np.round(np.arange(-limit, limit + width / 2, width), 6)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, constrained_layout=True)
    for ax, col, title, letter in zip(axs, ("published", "ibi"), ("Aligned with the published offsets",
                                                                  "Aligned with the IBI offsets"), "ab"):
        v = R[col].dropna()
        ax.hist(v, bins=edges, color=BLUE, linewidth=0)
        q = np.percentile(v[v.abs() <= 10], [25, 75])
        ax.text(0.98, 0.96, "%.0f%% within 1 ms\ninterquartile range\n%.2f ms wide" % (100 * (v.abs() <= 1).mean(), q[1] - q[0]),
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=DARK, linespacing=1.25)
        ax.set_title(title)
        ax.set_xlim(-limit, limit)
        ax.set_xticks(np.arange(-limit, limit + 0.5, 1))
        ax.set_xlabel("12-lead minus watch R-peak time (ms)")
        ax.text(-0.14 if letter == "a" else -0.06, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
                va="bottom", ha="left")
    counts, _ = np.histogram(R.ibi_grid.dropna(), bins=edges)
    axs[0].stairs(counts, edges, color=DARK, linewidth=0.9)
    at = -1.25
    axs[0].annotate("IBI offsets\nrounded to 2 ms", xy=(at, counts[np.searchsorted(edges, at) - 1]),
                    xytext=(-limit + 0.15, 0.62 * counts.max()), fontsize=8, color=DARK, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=DARK, linewidth=0.6, shrinkA=1, shrinkB=1))
    axs[0].set_ylabel("Paired beats per %g ms" % width)
    return fig


def figure_overlay(dataset_dir, table, details, window=OVERLAY_WINDOW, span=OVERLAY_SPAN):
    """Figure 4: one window overlaid on lead I at the published offset and at the IBI offset."""
    row = table.set_index("watch_record").loc[window]
    fit = details["fits"][window]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xw = wfdb.rdrecord(os.path.join(dataset_dir, row.participant, window)).p_signal[:, 0]
        rec = wfdb.rdrecord(os.path.join(dataset_dir, row.participant, row.reference_record))
    xr = rec.p_signal[:, rec.sig_name.index(REFERENCE_LEAD)]
    yw, yr = sp._prep(xw, FS_WATCH), sp._prep(xr, FS_REF)
    tw = (np.arange(len(yw)) + 1) / FS_WATCH                 # end-of-sample time stamps
    tr = (np.arange(len(yr)) + 1) / FS_REF

    # 12-lead time mapped onto the window's time axis under each alignment
    on_window = {"published": tr - (row.published_offset_s + CONV),
                 "ibi": (tr - fit["offset"]) / (1 + fit["slope"])}
    _, dist = overlay_distances(table, details, window, span)
    later = row.ibi_offset_s - row.published_offset_s
    titles = {"published": "Published offset: beats miss by about %.2f s" % (dist["published"] / 1e3),
              "ibi": "IBI offset, %.1f s %s: beats coincide" % (abs(later), "later" if later > 0 else "earlier")}

    def scaled(v, ref):
        return (v - np.median(ref)) / (np.percentile(ref, 99.5) - np.percentile(ref, 0.5))

    t0, t1 = span
    mw = (tw >= t0) & (tw <= t1)
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 3.9), sharex=True, constrained_layout=True)
    for ax, which in zip(axs, ("published", "ibi")):
        x = on_window[which]
        full = (x > 0) & (x < 30)
        m = (x >= t0) & (x <= t1)
        ax.plot(x[m], scaled(yr[m], yr[full]), color=DARK, lw=1.0, label="12-lead recorder, lead I")
        ax.plot(tw[mw], scaled(yw[mw], yw), color=VERMILION, lw=1.0, ls=(0, (5, 1.2)), label="watch")
        ax.set_title(titles[which])
        ax.set_ylabel("Amplitude (normalised)")
        ax.set_xlim(t0, t1)
        ax.margins(y=0.08)
    lo, hi = axs[0].get_ylim()
    axs[0].set_ylim(lo, hi + 0.38 * (hi - lo))               # room for the legend
    axs[0].legend(loc="upper right", ncol=2, handlelength=2.2, columnspacing=1.6)
    axs[1].set_xlabel("Time in watch window (s)")
    return fig


def figure_steps(table, details, n_panels=6, steps=None):
    """Figure 5: per-beat offsets of the windows where a step fits best."""
    M, offsets, _ = steps if steps is not None else find_steps(table, details)
    S = M[M.is_step].sort_values("bic_gain", ascending=False).head(n_panels)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True, sharey=True, constrained_layout=True)
    for ax, (_, r) in zip(axs.ravel(), S.iterrows()):
        t, o = offsets[r.watch_record]
        k = int(r.k)
        after = (np.arange(len(t)) >= k).astype(float)
        ax.plot(t, r.line[0] + r.line[1] * t, color=GREY, lw=1.0, ls="--", label="line fit", zorder=1)
        for part in (slice(0, k), slice(k, None)):
            ax.plot(t[part], r.coef[0] + r.coef[1] * t[part] + r.coef[2] * after[part], color=VERMILION, lw=1.4,
                    label="step fit" if part.start == 0 else None, zorder=2)
        ax.scatter(t, o, s=9, color=BLUE, linewidths=0, label="beat", zorder=3)
        name = r.watch_record.split("_")
        ax.set_title("%s window %s, %s: step %.1f ms" % (name[0], name[2], "after" if r.condition == "post_exercise" else "before",
                                                           r.step_ms), fontsize=8)
        ax.margins(0.05)
    for ax in axs[1]:
        ax.set_xlabel("Time in watch window (s)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Offset (ms)")
    axs[0, 0].legend(loc="upper right", handlelength=1.6, handletextpad=0.4, borderaxespad=0.2)
    return fig


def figure_drift(table, details, steps=None, core_limit=100.0):
    """Figure 7: the drift rate within a window, one value per window.

    Each rate is the slope of a line through the per-beat offsets of one window, so it uses
    the beats of that window only."""
    M, _, _ = steps if steps is not None else find_steps(table, details)
    D = drift_distribution(M, core_limit)
    d, se, step = M.slope_line.values, M.slope_line_se.values, M.is_step.values
    inside = np.abs(d) <= core_limit

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)

    ax = axs[0]
    bins = np.arange(-core_limit, core_limit + 0.1, 5)
    ax.hist([d[~step & inside], d[step & inside]], bins=bins, stacked=True, color=[BLUE, ORANGE],
            label=["no step", "step in window"], edgecolor="white", linewidth=0.3)
    for patch in ax.patches[len(bins) - 1:]:                 # the second (step) series
        patch.set_hatch("////")
    ax.set_xlabel("Drift rate within a window (ppm)")
    ax.set_ylabel("Windows")
    ax.set_title("Drift rate within a window")
    ax.set_xlim(-core_limit, core_limit)
    ax.legend(loc="upper left")
    ax.annotate("%d windows beyond\n\u00b1%.0f ppm not shown" % ((~inside).sum(), core_limit), xy=(0.98, 0.95),
                xycoords="axes fraction", ha="right", va="top", fontsize=8, color="#333333")

    ax = axs[1]
    s_grid = np.linspace(0, 1.05 * se.max(), 50)
    ax.plot(D["mean"] - 2 * s_grid, s_grid, color=GREY, lw=0.8, ls="--", zorder=1, label="mean \u00b1 2 standard errors")
    ax.plot(D["mean"] + 2 * s_grid, s_grid, color=GREY, lw=0.8, ls="--", zorder=1)
    ax.scatter(d[~step], se[~step], s=8, color=BLUE, alpha=0.55, linewidths=0, label="no step", zorder=2)
    ax.scatter(d[step], se[step], s=26, marker="^", facecolor="none", edgecolor=ORANGE, linewidths=1.1,
               label="step in window", zorder=3)
    ax.set_xlabel("Drift rate within a window (ppm)")
    ax.set_ylabel("Standard error of the drift rate (ppm)")
    ax.set_title("Drift rate and its standard error")
    ax.set_xlim(d.min() - 30, d.max() + 30)
    ax.set_ylim(0, 1.05 * se.max())
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handlelength=1.6, columnspacing=1.0,
              handletextpad=0.4)

    for a, letter in zip(axs, "ab"):
        panel_letter(a, letter)
    return fig


def figure_step_times(dataset_dir, table, details, csv=STEP_TIMES_CSV):
    """Figure 6: where each step can lie between its two R-peaks, on the band-passed watch signal."""
    if not os.path.exists(csv):
        sys.exit("results/step_times.csv not found: run  python checks.py <dataset_dir> --only step_times  first")
    T = pd.read_csv(csv).set_index("watch_record")
    fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.0))
    for ax, s in zip(axs.ravel(), offset_steps(table, details)):
        r = s["row"]
        wf = 1e3 * sl.band(read_signal(dataset_dir, r.participant, r.watch_record), FS_WATCH)
        ts = (np.arange(len(wf)) + 1) / FS_WATCH
        x0, x1 = s["t"][s["k"] - 1], s["t"][s["k"]]
        m = (ts >= x0 - 0.12) & (ts <= x1 + 0.12)
        row = T.loc[r.watch_record]
        ax.axvspan(row.lo95_s - x0, row.hi95_s - x0, color="#DCDCDC", lw=0)
        if (row.hi68_s - row.lo68_s) < 0.98 * (row.hi95_s - row.lo95_s):
            ax.axvspan(row.lo68_s - x0, row.hi68_s - x0, color="#A9A9A9", lw=0)
        ax.plot(ts[m] - x0, wf[m], color=BLUE, lw=1.0)
        name = r.watch_record.split("_")
        ax.set_title("%s window %s: %.1f ms" % (name[0], name[2], abs(row.step_ms)), fontsize=8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.margins(x=0.0, y=0.08)
        ax.set_xticks([0, x1 - x0])
        ax.set_xticklabels(["0", "%.2f" % (x1 - x0)])
    last = axs.ravel()[-1]
    last.axis("off")
    last.legend(handles=[Patch(color="#DCDCDC", label="95% interval"), Patch(color="#A9A9A9", label="68% interval")],
                loc="center", title="Time of the step")
    for ax in list(axs[2, :3]) + [axs[1, 3]]:
        ax.set_xlabel("Time from the R-peak\nbefore the step (s)")
    fig.tight_layout()
    return fig


FIGURES = ("fig1_peak_refinement.png", "fig2_summary.png", "fig3_beat_differences.png", "fig4_overlay.png",
           "fig5_steps.png", "fig6_step_times.png", "fig7_drift.png")


def main(dataset_dir, out_dir, only=None):
    apply_style()
    os.makedirs(out_dir, exist_ok=True)
    table, details = align_dataset(dataset_dir)
    wanted = [f for f in FIGURES if only is None or f.split("_")[0] in only]
    steps = find_steps(table, details) if any(f.startswith(("fig5", "fig7")) for f in wanted) else None
    draw = {"fig1": lambda: figure_refinement(dataset_dir, table, details),
            "fig2": lambda: figure_summary(table, details),
            "fig3": lambda: figure_beat_differences(table, details),
            "fig4": lambda: figure_overlay(dataset_dir, table, details),
            "fig5": lambda: figure_steps(table, details, steps=steps),
            "fig6": lambda: figure_step_times(dataset_dir, table, details),
            "fig7": lambda: figure_drift(table, details, steps=steps)}
    for name in wanted:
        fig = draw[name.split("_")[0]]()
        path = os.path.join(out_dir, name)
        fig.savefig(path)
        plt.close(fig)
        print("written:", os.path.abspath(path))


if __name__ == "__main__":
    args = sys.argv[1:]
    only = None
    if "--only" in args:
        i = args.index("--only")
        only = tuple(args[i + 1].split(","))
        del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    main(args[0], args[1] if len(args) > 1 else DEFAULT_OUTPUT, only)
