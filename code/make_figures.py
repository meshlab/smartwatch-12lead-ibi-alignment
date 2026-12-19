#!/usr/bin/env python3
"""Draw the four figures of the report.

Usage
-----
    python make_figures.py <dataset_dir> [output_dir]

The default output folder is ../report/figures. Takes about one minute.

    fig1_summary.png   agreement with the published offsets, drift within a window, and the
                       gap between the two device clocks
    fig2_overlay.png   watch signal and 12-lead lead I overlaid for one window, at the
                       published offset and at the IBI offset
    fig3_steps.png     per-beat offsets of the six windows where a step fits best
    fig4_drift.png     distribution of the drift rate within a window, and each window's
                       rate against its standard error
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb

import sync_pipeline as sp
from checks import drift_distribution, find_steps
from report_numbers import OVERLAY_SPAN, OVERLAY_WINDOW, overlay_distances, pooled_drift
from run_alignment import CONV, FS_REF, FS_WATCH, REFERENCE_LEAD, align_dataset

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


def figure_summary(table, details):
    """Figure 1: three panels."""
    ibi = table.sync_status == "ibi_matching"
    T = table[ibi]
    diff = table.ibi_minus_published_ms[ibi & table.published_alignment_reliable]

    # per-beat offsets of every IBI-synchronised window, centred within the window, with the
    # steps in the sample timeline taken out (second stage)
    pairs = details["pairs_second_stage"]
    t_all, o_all = [], []
    for w in T.watch_record:
        tp, op = pairs[w]
        if len(tp) >= 5:
            t_all.append(tp - tp.mean())
            o_all.append(1e3 * (op - op.mean()))
    t_all, o_all = np.concatenate(t_all), np.concatenate(o_all)
    edges = np.linspace(-15, 15, 11)
    mid = 0.5 * (edges[1:] + edges[:-1])
    idx = np.clip(np.digitize(t_all, edges) - 1, 0, 9)
    mean = np.array([o_all[idx == i].mean() for i in range(10)])
    sem = np.array([o_all[idx == i].std() / np.sqrt((idx == i).sum()) for i in range(10)])
    est, se, _, _ = pooled_drift(T, pairs)

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True)

    ax = axs[0]
    ax.hist(diff, bins=np.arange(-6, 6.01, 0.25), color=BLUE, alpha=0.9)
    ax.set_xlabel("IBI offset \u2212 published offset (ms)")
    ax.set_ylabel("Windows")
    ax.set_title("Offsets agree to under 1 ms")
    ax.set_xlim(-6, 6)
    ax.annotate("%d windows\nSD %.2f ms" % (len(diff), diff.std()), xy=(0.97, 0.95), xycoords="axes fraction",
                ha="right", va="top", fontsize=8, color="#333333")

    ax = axs[1]
    ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
    ax.errorbar(mid, mean, yerr=1.96 * sem, fmt="o", ms=3.5, color=BLUE, elinewidth=0.9, capsize=0)
    xx = np.array([-15, 15])
    ax.plot(xx, est * 1e-3 * xx, color=GREY, lw=1.0, ls="--")
    ax.annotate("pooled slope\n%.1f \u00b1 %.1f ppm" % (est, se), xy=(9, est * 1e-3 * 9), xytext=(0.5, 0.2),
                fontsize=8, color="#333333", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    ax.set_xlabel("Time from window centre (s)")
    ax.set_ylabel("Offset change (ms)")
    ax.set_title("Drift within a window is tiny")
    ax.set_ylim(-0.35, 0.35)
    ax.set_xlim(-16, 16)

    ax = axs[2]
    number = T.participant.str[1:].astype(int)
    for cond, colour, marker, dx, label in (("pre_exercise", BLUE, "o", -0.2, "before exercise"),
                                            ("post_exercise", ORANGE, "^", 0.2, "after exercise")):
        m = T.condition == cond
        ax.scatter(number[m] + dx, T.clock_gap_s[m], s=7, marker=marker, color=colour, alpha=0.6, linewidths=0, label=label)
    ax.set_xlabel("Participant")
    ax.set_ylabel("Offset \u2212 clock-stamp offset (s)")
    ax.set_title("Device clocks up to %.0f s apart" % T.groupby("reference_record").clock_gap_s.median().max())
    ax.set_xticks([1, 8, 16, 24, 32])
    ax.set_ylim(-8, 82)
    ax.set_xlim(0, 33)
    ax.legend(loc="upper left", handletextpad=0.2)

    for a, letter in zip(axs, "abc"):
        panel_letter(a, letter)
    return fig


def figure_overlay(dataset_dir, table, details, window=OVERLAY_WINDOW, span=OVERLAY_SPAN):
    """Figure 2: one window overlaid on lead I at the published offset and at the IBI offset."""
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
    """Figure 3: per-beat offsets of the windows where a step fits best."""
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
    """Figure 4: the drift rate within a window, one value per window.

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
    ax.set_title(("One mode, near %.0f ppm" % np.median(d)).replace("-", "\u2212") if len(D["main_modes"]) == 1
                 else "Drift rate within a window")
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
    ax.set_title("Steep slopes are steps or noisy windows")
    ax.set_xlim(d.min() - 30, d.max() + 30)
    ax.set_ylim(0, 1.05 * se.max())
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handlelength=1.6, columnspacing=1.0,
              handletextpad=0.4)

    for a, letter in zip(axs, "ab"):
        panel_letter(a, letter)
    return fig


def main(dataset_dir, out_dir):
    apply_style()
    os.makedirs(out_dir, exist_ok=True)
    table, details = align_dataset(dataset_dir)
    steps = find_steps(table, details)
    for name, fig in (("fig1_summary.png", figure_summary(table, details)),
                      ("fig2_overlay.png", figure_overlay(dataset_dir, table, details)),
                      ("fig3_steps.png", figure_steps(table, details, steps=steps)),
                      ("fig4_drift.png", figure_drift(table, details, steps=steps))):
        path = os.path.join(out_dir, name)
        fig.savefig(path)
        plt.close(fig)
        print("written:", os.path.abspath(path))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT)
