#!/usr/bin/env python3
"""Map each result in the report to the script that produces it and to the place in the
script's output where it is printed.

The map is the list ``MAP`` below. This script checks it against the repository and writes it
out in two forms:

    results/traceability.csv         one row per result, for use by other programs
    report/supplement_table.tex      the table of the supplementary material (read by
                                     report/supplement.tex)

The checks are that every script and output file named in the map exists, that every heading
named in the map is the start of a line in its output file, that every heading in the output
files is named in the map at least once, and that every paragraph, section, table and figure
named in the map exists in report.tex. The script stops with an error if any check fails, so
a change to a script's headings or to the report's labels cannot leave the supplement out of date.

Usage
-----
    python traceability.py

Needs no dataset and takes less than a second. Run it after report_numbers.py, checks.py and
control_synthetic.py have written their outputs.
"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
REPORT = os.path.join(REPO, "report", "report.tex")
OUT_CSV = os.path.join(REPO, "results", "traceability.csv")
OUT_TEX = os.path.join(REPO, "report", "supplement_table.tex")

# The file that each script writes (paths from the top of the repository).
OUTPUT_OF = {
    "run_alignment.py": "results/ibi_vs_published_alignment.csv",
    "report_numbers.py": "results/report_numbers.txt",
    "checks.py": "results/checks.txt",
    "control_synthetic.py": "results/control_synthetic.txt",
    "make_figures.py": "report/figures/",
}

# Heading of each check in results/checks.txt, by the name that selects it
# (python checks.py <dataset_dir> <output> --only <name>).
CHECK_HEADING = {
    "dataset": "DATASET",
    "mismatched": "MISMATCHED RECORDINGS",
    "degraded": "GAP-TOLERANT FALLBACK ON DEGRADED COPIES",
    "leave_one_out": "GAP-TOLERANT FALLBACK, LEAVE-ONE-OUT",
    "leads": "REFERENCE LEAD",
    "fiducial": "TIMING POINT",
    "steps": "STEPS WITHIN A WINDOW",
    "step_times": "TIME OF EACH STEP BETWEEN ITS TWO R-PEAKS",
    "step_origin": "SEARCH FOR A CUT IN EITHER SIGNAL AT EACH STEP",
    "clock_rate": "RATE ACROSS WINDOWS, FROM THE CLOCK STAMPS",
    "interruptions": "CHANGES OF SEVERAL SECONDS AND INTERRUPTIONS OF THE 12-LEAD SIGNAL",
    "window_start": "TIMING ERROR OF A WATCH BEAT AGAINST ITS TIME IN THE WINDOW",
    "subsample": "TIMING ERROR OF A BEAT AGAINST THE POSITION OF ITS R-PEAK WITHIN THE SAMPLE PERIOD",
    "weights": "EFFECT OF WEIGHTING WATCH BEATS BY THEIR TIME IN THE WINDOW",
    "scatter": "SCATTER OF THE PAIRED BEATS ABOUT THE FIT",
    "beat_differences": "R-PEAK TIME DIFFERENCES AFTER ALIGNMENT, PUBLISHED AND IBI OFFSETS",
    "correlation": "OFFSET THAT MAXIMISES THE CORRELATION OF THE WAVEFORMS",
    "reliability_rule": "PUBLISHED RELIABILITY RULE",
}


def numbers(where, result, heading):
    return dict(where=where, result=result, script="report_numbers.py", check="", heading=heading)


def check(where, result, name):
    return dict(where=where, result=result, script="checks.py", check=name, heading=CHECK_HEADING[name])


def figure(where, result, file_name):
    return dict(where=where, result=result, script="make_figures.py", check="", heading=file_name)


# ``where`` lists the places in the report: "methods:<paragraph title>" for a paragraph of the
# Methods, or the LaTeX label of a section, table or figure.
MAP = [
    # Methods
    check(["methods:Data"], "Checksums of the dataset's files; numbers of participants, windows and "
          "recordings; lengths of the recordings", "dataset"),
    numbers(["methods:Beat timing"], "Detections rejected because the largest sample within 40 ms is not a "
            "local maximum", "DETECTIONS REJECTED"),
    numbers(["methods:Beat timing"], "Difference between the refined time of a watch R-peak and the time of "
            "its largest sample", "PARABOLIC REFINEMENT OF THE WATCH R-PEAK"),
    check(["methods:Beat timing"], "Timing error against the position of the R-peak within the sample "
          "period, for both signals", "subsample"),
    figure(["fig:refine"], "Refinement of the time of three watch R-peaks", "fig1_peak_refinement.png"),
    check(["methods:Choice of lead"], "The analysis repeated with leads II and V5 as the reference",
          "leads"),
    check(["methods:Weighting by time in the window"], "Weight of a beat at four times in the window; "
          "variance model fitted to the residuals of the weighted fits", "window_start"),
    check(["methods:Weighting by time in the window"], "First round of the fit, to the residuals of "
          "unweighted fits", "weights"),
    numbers(["methods:Counting paired beats"], "Agreement between the line-fit count and the "
            "constant-offset count", "TWO COUNTS OF PAIRED BEATS"),
    check(["methods:Windows without an IBI solution"], "Scatter of the paired beats in the windows "
          "located by the fallback", "scatter"),
    numbers(["methods:Assumption about the acquisition of samples", "tab:acquisition"],
            "Change in every offset under each assumption about how the two devices acquire a sample",
            "ASSUMPTION ABOUT THE ACQUISITION OF SAMPLES"),
    dict(where=["methods:Controls"], result="Simulated windows with known offsets", script="control_synthetic.py",
         check="", heading="SIMULATED DATA WITH KNOWN OFFSETS"),
    check(["methods:Controls"], "Every window matched against a recording from another participant",
          "mismatched"),
    check(["methods:Controls"], "Gap-tolerant rule on degraded copies of windows with a known offset",
          "degraded"),
    # Results
    dict(where=["sec:agreement"], result="Per-window results table: offsets, drift rates, paired beats and "
         "second-stage offsets", script="run_alignment.py", check="", heading="ibi_vs_published_alignment.csv"),
    numbers(["sec:agreement"], "Difference between the IBI offset and the published offset in the windows "
            "flagged as reliable; the offset compared in the windows with a step, and the alternatives",
            "AGREEMENT ON WINDOWS FLAGGED RELIABLE"),
    numbers(["sec:agreement"], "Pooled drift rate within a window, with and without the second stage, with "
            "the first seconds of each window left out, and with equal weights", "DRIFT WITHIN A WINDOW"),
    numbers(["sec:agreement"], "Mean per-beat offset by time in the window",
            "MEAN PER-BEAT OFFSET BY TIME IN THE WINDOW"),
    numbers(["sec:agreement"], "Difference between the two device clocks, by recording", "CLOCK GAP"),
    figure(["fig:summary"], "Agreement with the published offsets, mean offset by time in the window, and "
           "clock gap", "fig2_summary.png"),
    check(["methods:R-peak time differences after alignment", "sec:agreement"], "R-peak time differences that remain "
          "after alignment with the published offsets and with the IBI offsets; the grid on which the published "
          "offsets are stored", "beat_differences"),
    figure(["fig:beatdiff"], "R-peak time differences after alignment with the published offsets and with the IBI "
           "offsets", "fig3_beat_differences.png"),
    numbers(["sec:ibi", "tab:status"], "Windows synchronised by each route, and the IBI run lengths used",
            "WINDOWS"),
    numbers(["sec:ibi", "tab:status", "tab:signal", "tab:clock"], "Windows flagged as unreliable: agreeing, "
            "differing or without an IBI solution; paired beats at the IBI offset and at the published offset",
            "WINDOWS FLAGGED UNRELIABLE"),
    numbers(["sec:signal"], "Signal-derived published offsets that differ, in beat intervals",
            "SIGNAL-DERIVED PUBLISHED OFFSETS THAT DIFFER, IN BEAT INTERVALS"),
    numbers(["fig:overlay"], "Distance of the watch beats from the nearest 12-lead beat at each offset, in "
            "the span drawn", "FIGURE 4"),
    figure(["fig:overlay"], "Watch signal and lead I overlaid at the published offset and at the IBI offset",
           "fig4_overlay.png"),
    numbers(["sec:fallback", "tab:fallback"], "Windows located by the fallback: offsets and paired counts",
            "WINDOWS WITHOUT AN IBI SOLUTION"),
    check(["sec:fallback"], "Label given by the watch to the windows located by the fallback", "dataset"),
    check(["sec:fallback"], "Downward QRS deflection timed in place of the R-peak", "fiducial"),
    check(["sec:fallback"], "Each IBI-synchronised window left out and recovered from its neighbours",
          "leave_one_out"),
    check(["sec:steps", "tab:steps", "tab:stage2"], "Step test; size, time and origin of each step; sizes "
          "against whole numbers of samples; second-stage offsets and the part compared with the published "
          "offset; frequency of steps", "steps"),
    figure(["fig:steps"], "Per-beat offsets of the windows where a step fits best", "fig5_steps.png"),
    check(["methods:Search for a cut at a step", "sec:steps"], "Jump statistic of the 12-lead signal and of the watch signal "
          "between the two beats of each step, and the share of cuts made at known times that the search finds", "step_origin"),
    check(["methods:Time of a step", "sec:steps", "tab:steptimes"], "Interval for the time of each step between its two "
          "R-peaks, with lead I and with a combination of eight leads; number of calibration steps (also written to "
          "results/step_times.csv)", "step_times"),
    figure(["fig:steptimes"], "Intervals for the time of each step, on the watch signal between its two R-peaks",
           "fig6_step_times.png"),
    check(["sec:steps"], "Changes of several seconds in the clock gap, and transients and flat segments in "
          "the 12-lead signal", "interruptions"),
    check(["sec:drift"], "Distribution of the drift rate within a window, its standard error, and the "
          "weighted mean by participant", "steps"),
    check(["sec:drift"], "Rate of the 12-lead recording against the watch clock, from the clock gap across "
          "the windows of a recording", "clock_rate"),
    figure(["fig:drift"], "Drift rate of each window, and each rate against its standard error",
           "fig7_drift.png"),
    check(["sec:start", "tab:start"], "Residual of a beat by its time in the window; isolated 30 s segments "
          "of the 12-lead signal; correction of the mean error", "window_start"),
    check(["sec:start"], "Effect of the weights on the offsets, the drift rate and the step test", "weights"),
    check(["sec:scatter", "tab:scatter"], "Scatter of the paired beats by group of windows, and with "
          "whole-sample watch times", "scatter"),
    check(["methods:Correlation of the waveforms", "sec:correlation"], "Offset that maximises the correlation of the "
          "watch signal with lead I, against the offset given by the R-peaks, by recording and by participant",
          "correlation"),
    check(["methods:Correlation of the waveforms", "sec:correlation"], "The published rule that the R-peak offset must "
          "lie within 4 ms of the unrefined correlation lag, with that lag reproduced: reliable windows at the limit, "
          "and the windows flagged unreliable in which the two offsets agree", "reliability_rule"),
]


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def verify(rows):
    """Check the map against the repository. Returns a list of problems (empty if there are none)."""
    problems = []
    report = read(REPORT)
    outputs = {}
    named = {}
    for r in rows:
        script = os.path.join(HERE, r["script"])
        if not os.path.exists(script):
            problems.append("script not found: %s" % r["script"])
        out = OUTPUT_OF[r["script"]]
        if out.endswith("/") or out.endswith(".csv"):
            path = os.path.join(REPO, *(out + (r["heading"] if out.endswith("/") else "")).split("/"))
            if not os.path.exists(path):
                problems.append("output not found: %s" % os.path.relpath(path, REPO))
        else:
            if out not in outputs:
                path = os.path.join(REPO, *out.split("/"))
                outputs[out] = read(path).splitlines() if os.path.exists(path) else None
                if outputs[out] is None:
                    problems.append("output not found: %s" % out)
            lines = outputs[out] or []
            if not any(line.startswith(r["heading"]) for line in lines):
                problems.append("no line of %s starts with %r" % (out, r["heading"]))
            named.setdefault(out, set()).add(r["heading"])
        for w in r["where"]:
            if w.startswith("methods:"):
                found = "\\paragraph{%s.}" % w.split(":", 1)[1] in report
            else:
                found = "\\label{%s}" % w in report
            if not found:
                problems.append("not found in report.tex: %s" % w)
    # every block of the text outputs must be named in the map
    for out, lines in outputs.items():
        for i, line in enumerate(lines or []):
            is_heading = (line and not line.startswith(" ") and (i == 0 or lines[i - 1] == "")
                          and line.split()[0].isupper())
            if is_heading and not any(line.startswith(h) for h in named.get(out, ())):
                problems.append("heading of %s is not in the map: %r" % (out, line))
    return problems


def where_tex(where):
    kinds = {"sec": "Section", "tab": "Table", "fig": "Figure"}
    parts = []
    for w in where:
        if w.startswith("methods:"):
            parts.append("Methods, ``%s''" % w.split(":", 1)[1])
        else:
            parts.append("%s~\\ref{%s}" % (kinds[w.split(":")[0]], w))
    return ", ".join(parts)


def tt(text):
    """A file or check name in a typewriter face that may break after an underscore."""
    return "\\texttt{%s}" % text.replace("_", "\\_\\allowbreak ")


def write_tex(rows, path):
    lines = ["% Written by code/traceability.py. Do not edit: change the map in that script and run it again.",
             "\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{3.0cm}>{\\raggedright\\arraybackslash}p{5.0cm}"
             ">{\\raggedright\\arraybackslash}p{3.1cm}>{\\raggedright\\arraybackslash}p{3.9cm}@{}}",
             "  \\caption{The script that produces each result in the report, and the heading under which the "
             "result is printed in the output of that script (for \\file{make_figures.py} and "
             "\\file{run_alignment.py}, the file that is written).}",
             "  \\label{tab:scripts} \\\\",
             "  \\toprule",
             "  In the report & Result & Script & Heading in the output \\\\",
             "  \\midrule",
             "  \\endfirsthead",
             "  \\toprule",
             "  In the report & Result & Script & Heading in the output \\\\",
             "  \\midrule",
             "  \\endhead",
             "  \\bottomrule",
             "  \\endfoot"]
    for r in rows:
        script = tt(r["script"]) + (" (%s)" % tt(r["check"]) if r["check"] else "")
        heading = tt(r["heading"]) if "." in r["heading"] else r["heading"]
        result = r["result"].replace("_", "\\_\\allowbreak ")
        lines.append("  %s & %s & %s & %s \\\\\\addlinespace[3pt]" % (where_tex(r["where"]), result, script, heading))
    lines.append("\\end{longtable}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_csv(rows, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["report_location", "result", "script", "check", "output", "heading_or_file"])
        for r in rows:
            target = OUTPUT_OF[r["script"]]
            out.writerow(["; ".join(r["where"]), r["result"], "code/" + r["script"], r["check"],
                          target + (r["heading"] if target.endswith("/") else ""),
                          r["heading"]])


def main():
    problems = verify(MAP)
    if problems:
        print("The map does not match the repository:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    write_csv(MAP, OUT_CSV)
    write_tex(MAP, OUT_TEX)
    checks_used = sorted({r["check"] for r in MAP if r["check"]})
    missing = sorted(set(CHECK_HEADING) - set(checks_used))
    print("results in the map: %d; scripts: %d; checks of checks.py named: %d of %d%s"
          % (len(MAP), len({r["script"] for r in MAP}), len(checks_used), len(CHECK_HEADING),
             "" if not missing else " (not named: %s)" % ", ".join(missing)))
    print("written:", os.path.relpath(OUT_CSV, REPO))
    print("written:", os.path.relpath(OUT_TEX, REPO))


if __name__ == "__main__":
    main()
