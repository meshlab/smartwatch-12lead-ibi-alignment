# smartwatch-12lead-ibi-alignment

An independent check of the watch-to-12-lead alignment published with the PhysioNet dataset
[Simultaneous smartwatch and 12-lead electrocardiograms from healthy adults at rest before and after exercise, v1.0.0](https://physionet.org/content/smartwatch-and-12-lead-ecg/1.0.0/).

Each 30 s smartwatch window is located in its 12-lead recording by matching sequences of
inter-beat intervals (IBIs), following
[Goodwin et al. 2023](https://doi.org/10.1088/1361-6579/ace49e). The method uses only the timing
of heartbeats, so it is largely independent of the cross-correlation used for the published
`alignment.csv`.

The full write-up is [`report/report.pdf`](report/report.pdf).

Author: Andrew J. Goodwin, School of Biomedical Engineering, University of Sydney, and Department of
Critical Care Medicine, The Hospital for Sick Children, Toronto.

## Findings

- **The published alignment is confirmed.** IBI matching synchronised all 601 windows flagged
  reliable and contradicted none of their published offsets: half within 0.5 ms of the
  published offset, 95% within 1.2 ms and all within 6.1 ms
  (mean difference 0.04 ms, SD 0.72 ms). Nearly all of the published offsets lie on a 2 ms grid
  (626 of 647), which accounts for most of the difference: with the IBI offsets rounded to the
  same grid, 78% of paired beats are aligned to within 1 ms, against 77% with the published
  offsets (90% without rounding). This is a difference in the resolution of the offsets (their
  precision), not in their accuracy.
- **Waveform correlation and R-peak timing give slightly different offsets.** The offset that
  maximises the correlation of the watch signal with lead I lies -2.9 to +0.5 ms from the offset
  given by the R-peaks, depending on the recording, and is nearly constant within a recording
  (SD 0.17 ms) and within a participant.
- **IBI matching synchronises more windows.** It synchronised 642 of the 647 windows, 41 more
  than the 601 flagged reliable. A gap-tolerant fallback located the other five.
- **Six signal-derived published offsets differ** from the offset found here by one or more beat
  intervals (0.48 to 5.3 s). All six are flagged unreliable in the published table.
- **Drift within a window is negligible:** -5.9 ± 1.8 ppm, about 0.18 ms over 30 s, once the
  steps below are corrected (-9.1 ± 2.1 ppm before). The window-by-window rates have one mode,
  with a median of -5.1 ppm.
- **Twelve windows show a step of 2 to 10 ms in the offset partway through the window.** Eleven
  of the steps are jumps in the timing offset between the two recordings, of undetermined origin:
  no cut was found in the 12-lead signal at any of them, and the watch signal could not be
  tested. Such steps were found about once per 20 minutes of signal in which the test could
  place one. The two beats between which each step occurs are known, but the time of the step
  between them could be narrowed for only four of the eleven (95% interval of 102 ms for the
  10 ms step, 297 to 500 ms for three others). All twelve windows are flagged reliable in the published
  table, and none of the 41 windows flagged unreliable that could be tested has a step.
- **A second stage gives those eleven windows two offsets,** one for each side of the step. The
  scatter of paired beats then falls from a median of 1.04 ms to 0.39 ms, in line with windows
  without a step. The results table and the report use these offsets.
- **Watch beats in the first second of a window are timed less well,** by a factor of up to
  about 7 in SD at 0.3 to 0.4 s. Beats are weighted by their time in the window in every fit.
  The drift estimate does not depend on those beats: it is -6.1, -6.0 and -6.2 ppm with the first
  1, 2 and 4 s of each window left out.
  A common correction of the mean error (about -1.5 ms at 0.3 to 0.4 s) was tested and not
  applied: it removes the bias but very little of the scatter.
- **The 12-lead signal is interrupted in two recordings.** P05 after exercise lost 4.9 s at
  264.5 s. P18 after exercise is flat from 194.3 to 196.7 s but lost no time.
- **Between windows, only the 1 s clock stamps tie the two devices together.** They give a rate
  of +187 ± 91 ppm for the 12-lead recording against the watch's clock, and cannot show a step
  of a few milliseconds between windows.
- **The device clocks alone are not enough.** The gap between the two clocks ranged from -3.4 to
  75 s by recording, and stepped by several seconds partway through two recordings.

## Layout

| Path | Contents |
| --- | --- |
| `code/sync_pipeline.py` | The method: beat timing, IBI matching, line fit, acceptance, gap-tolerant fallback. It knows nothing about this dataset |
| `code/run_alignment.py` | Reads the dataset and writes the results table |
| `code/report_numbers.py` | Prints every number quoted in the report's Results |
| `code/checks.py` | Controls and robustness checks on the real data |
| `code/control_synthetic.py` | Control on simulated data with known offsets (needs no dataset) |
| `code/step_location.py` | Narrows the time of a step between its two R-peaks, and searches each signal for a cut |
| `code/make_figures.py` | Draws the seven figures of the report |
| `code/traceability.py` | Maps each result in the report to its script and to the heading it is printed under; checks the map and writes the table of the supplementary material (needs no dataset) |
| `results/ibi_vs_published_alignment.csv` | One row per watch window (647 rows) |
| `results/*.txt` | Output of `report_numbers.py`, `checks.py` and `control_synthetic.py` |
| `results/step_times.csv` | One row per step in the timing offset (11 rows): the two R-peaks around it, and the 68% and 95% intervals for its time. Written by `checks.py` |
| `results/traceability.csv` | One row per result in the report: where it is in the report, the script, and the heading or file in the output |
| `report/` | The report: LaTeX source (`report.tex`), BibTeX references (`references.bib`), PDF and the seven figures (`figures/`). The supplementary material (`supplement.tex`, `supplement.pdf`) lists the script that produces each result |

Every number, check and control quoted in the report is printed into `results/` by
`report_numbers.py`, `checks.py` or `control_synthetic.py`. `checks.py` also verifies the dataset's
files against its published SHA-256 checksums. The supplementary material
(`report/supplement.pdf`) and `results/traceability.csv` list the script and the output heading
for each result.

## Running it

The dataset is not included. Download v1.0.0 from
[PhysioNet](https://physionet.org/content/smartwatch-and-12-lead-ecg/1.0.0/) (about 430 MB). The
dataset folder is the one that holds `records.csv`, `alignment.csv` and `P01` to `P32`.

```
git clone https://github.com/meshlab/smartwatch-12lead-ibi-alignment.git
cd smartwatch-12lead-ibi-alignment
pip install -r requirements.txt

python code/run_alignment.py     /path/to/dataset    # results table, about 1 minute
python code/report_numbers.py    /path/to/dataset    # numbers in the report, about 1 minute
python code/checks.py            /path/to/dataset    # controls and checks, about 18 minutes
python code/make_figures.py      /path/to/dataset    # figures, about 1 minute (Figure 6 reads results/step_times.csv, which checks.py writes)
python code/control_synthetic.py                     # simulated-data control, about 2 minutes
python code/traceability.py                          # checks the map of results to scripts, writes the supplement's table
```

`run_alignment.py` should print 642 windows as `ibi_matching` and 5 as `neighbour_refined`.

The files here were produced with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1,
scikit-learn 1.9.1, neurokit2 0.2.12, wfdb 6.3.0 and matplotlib 3.11.2.

To rebuild the report:

```
cd report
pdflatex report && bibtex report && pdflatex report && pdflatex report
pdflatex supplement && pdflatex supplement
```

Build the report first: `supplement.tex` takes the section, table and figure numbers from the
report's `report.aux`. It reads its table from `report/supplement_table.tex`, which
`code/traceability.py` writes. Run that script first if a script's output headings or the
report's labels have changed.

## Checks and controls

`code/checks.py` runs eighteen checks on the real data and prints each under its own heading in
`results/checks.txt`. One check, or several, can be run alone:

```
python code/checks.py /path/to/dataset results/checks_part.txt --only steps,scatter
```

| Name for `--only` | What it tests |
| --- | --- |
| `dataset` | The dataset's files against its published SHA-256 checksums; the number and length of the recordings; how the watch labelled the windows that needed the fallback |
| `mismatched` | Every window matched against a recording from another participant, where no true match exists: how many does IBI matching falsely accept? |
| `degraded` | The gap-tolerant fallback on degraded copies of windows whose offset is known |
| `leave_one_out` | Each IBI-synchronised window left out and recovered from its neighbours by the fallback |
| `leads` | The analysis repeated with 12-lead beats from lead II and V5 in place of lead I |
| `fiducial` | The downward QRS deflection timed in place of the R-peak, in recordings where it is the larger deflection in lead I |
| `steps` | The step test of the second stage; the size, time and origin of each step; step sizes against whole numbers of samples; the second-stage offsets and the part compared with the published offset; how often steps occur; the distribution of the drift rate across windows |
| `step_times` | When each step occurs between its two R-peaks: a 68% and a 95% interval from the timing of the S wave, T wave, P wave and Q wave of the watch signal against lead I, calibrated within the window; the same with a combination of eight leads. Also writes `results/step_times.csv` |
| `step_origin` | A search for a cut in the 12-lead signal and in the watch signal at each step, with the share of cuts made at known times that the search finds |
| `clock_rate` | Rate of the 12-lead recording against the watch's clock stamps across the windows of a recording |
| `interruptions` | Changes of several seconds in the clock gap between windows; transients and flat segments in the 12-lead signal |
| `window_start` | Timing error of a watch beat against its time in the window; the same processing on isolated 30 s segments of the 12-lead signal; correction of the mean error; the variance model behind the weights |
| `subsample` | Timing error of a beat against the position of its R-peak within the sample period, for both signals |
| `weights` | The whole alignment repeated with equal weights for all watch beats; the first round of the weight fit |
| `scatter` | Scatter of the paired beats about the fit, by group of windows, and with whole-sample watch times |
| `beat_differences` | R-peak time differences that remain after alignment with the published offsets and with the IBI offsets (one offset per window, the same from the other half of the beats, as reported, and rounded to 2 ms), and the 2 ms grid on which nearly all of the published offsets lie |
| `correlation` | The offset that maximises the correlation of the watch signal with lead I, against the offset given by the R-peaks, by recording and by participant |
| `reliability_rule` | The published rule that the R-peak offset must lie within 4 ms of the unrefined correlation lag, with that lag reproduced: the reliable windows at the limit, by recording, and the windows flagged unreliable whose published offset is confirmed |

`code/control_synthetic.py` is the nineteenth test: simulated windows with known offsets, which
needs no dataset. `code/report_numbers.py` prints the numbers of the report's Results, including
the detections rejected by the peak rule and the alternatives for the windows with a step.
`results/traceability.csv` and the supplementary material give, for each result in the report, the
script and the heading it is printed under.

## Method in brief

1. Both signals are filtered at 0.5 to 40 Hz with a 50 Hz notch. R-peaks are detected with the
   NeuroKit2 default method at each signal's own rate (watch 128 Hz, 12-lead lead I 500 Hz) and
   refined with a three-point parabola (Figure 1 of the report). A detection is rejected if the
   largest sample within 40 ms of it is not a local maximum, because it is then not on a peak
   (65 of 25,869 watch detections and 44 of 48,124 12-lead detections). With whole-sample watch
   times instead, the scatter of paired beats would be 2.09 ms, against 0.45 ms.
   The refined time depends only slightly on where the peak falls within the sample period
   (amplitude 0.13 ms for the watch, 0.02 ms for the 12-lead signal). The fit treats each sample
   as an instantaneous value at its timestamp; if a device instead averages over the preceding
   sample period, every offset changes by a constant (+3.9, -1.0 or +2.9 ms for the watch, the
   12-lead recorder or both), which no relative result depends on.
2. Every run of 20 consecutive IBIs in a window is matched, by Euclidean distance, against every
   run in the whole 12-lead recording. At least three runs must agree on the offset within
   10 ms. Runs of 10 and then 6 are tried if runs of 20 fail.
3. Watch beats are paired with 12-lead beats and a robust line is fitted to the per-beat offsets.
4. The offset is accepted if at least 60% of the 12-lead beats under the window lie within 10 ms
   of the line, the slope is under 2,000 ppm, no one- or two-beat shift fits more tightly, and
   the offset is within 10 s of the recording's median clock gap.
5. A window with no IBI solution is predicted from the clock gap of its nearest synchronised
   neighbours and refined by gap-tolerant beat matching: within 1.5 s either side of the
   prediction, the offset is chosen at which most watch beats fall within 5 ms of a 12-lead
   beat. This needs no run of consecutive clean beats, so missed and false detections do not
   break it. The result is accepted if it passes two tests. A band here is a range of
   candidate offsets 3 s wide, and the search band is the one centred on the prediction. A
   decoy band is a band placed elsewhere in the recording, where the window cannot be: decoy
   bands are centred every 3.7 s out to 400 s either side of the prediction, leaving out those
   within 8 s of it. In the decoy test the same search is run in every decoy band. What pairs
   there pairs by chance, so the result must pair more beats than the best decoy band. It must
   also pair at least 1.5 times as many beats as the next-best alignment in the search band.
6. Weighting. Watch beats near the start of a window are timed less well, so each watch beat
   has a weight that depends on its time t in the window (s),
   1 / (1 + 650 exp(-t / 0.13) + 2.7 exp(-t / 4.2)). The weight is used in the distance between
   IBI runs, in the line fit, in the step test and in the pooled drift. The constants were
   fitted to this dataset (`window_start` check in `code/checks.py`). The method library takes
   the weight as an argument and uses equal weights without it.
7. Second stage. Every IBI-synchronised window is tested for a step in the offset partway
   through it: its per-beat offsets are fitted with a line and with a line that has one
   step, and the step model must beat the line by more than it does in 99.9% of simulated
   step-free windows. A window with a jump in the timing offset between the two recordings
   (`step_kind` `timeline`)
   gets two offsets:
   `ibi_offset_s` is the offset of the part after the step, which holds at the window close,
   and `ibi_offset_before_step_s` is the offset of the part before it. The single offset of
   the first stage is kept as `first_stage_offset_s`. The published alignment has one offset
   per window, so in these windows it is compared with the offset of the part that holds more
   of the paired beats (`compared_part`).

## Columns of `ibi_vs_published_alignment.csv`

| Column | Meaning |
| --- | --- |
| `participant`, `watch_record`, `reference_record`, `condition` | As in the dataset's `alignment.csv` |
| `published_offset_s` | `offset_s` from `alignment.csv` |
| `published_alignment_reliable` | `alignment_reliable` from `alignment.csv` |
| `published_align_method` | `align_method` from `alignment.csv` |
| `sync_status` | `ibi_matching`: accepted by IBI matching. `neighbour_refined`: no IBI solution, located by the gap-tolerant fallback. `within_one_beat`: located by the fallback, but an alignment one beat away pairs nearly as many beats. `not_synchronised`: none of these. The last two do not occur in this table |
| `ibi_offset_s` | Offset from this analysis, with the same definition as `offset_s`: seconds from the first sample of the 12-lead record to the first sample of the window. Taken from the fitted line at the end of the window. In a window with a `timeline` step it is the offset of the part after the step |
| `ibi_offset_end_of_sample_s` | The same alignment with each sample stamped at the end of its sampling interval. Equals `ibi_offset_s` plus 1/500 s minus 1/128 s |
| `ibi_minus_published_ms` | `ibi_offset_s` minus `published_offset_s`, in milliseconds. In a window with a `timeline` step, the offset of the part named in `compared_part` minus `published_offset_s` |
| `drift_ppm`, `drift_se_ppm` | Slope of the fitted line and its standard error: change in offset per unit of watch time, in parts per million. In a window with a `timeline` step, the slope on either side of the step |
| `ibi_run_length` | Length of the IBI runs that gave the solution: 20, 10 or 6 |
| `runs_agreeing` | Number of IBI runs that agreed on the offset within 10 ms |
| `beats_watch` | Beats detected in the watch window |
| `beats_12lead` | 12-lead beats under the window at the fitted offset |
| `beats_paired` | 12-lead beats with a watch beat within 10 ms of the fitted line |
| `residual_sd_ms` | SD of paired beats about the fitted line, or about the step fit in a window with a `timeline` step. Beats are weighted, so this is the SD of a beat in the settled part of the window |
| `slip_ratio` | Residual SD at the best one- or two-beat shift divided by the residual SD at the chosen offset. Larger means a clearer choice. Empty when no shifted alignment pairs enough beats |
| `clock_offset_s` | Window start time minus 12-lead recording start time, from `records.csv` (1 s resolution) |
| `clock_gap_s` | Fitted position of the window's first sample minus `clock_offset_s` |
| `neighbour_score` | For windows with no IBI solution: watch beats within 5 ms of a 12-lead beat at the best constant offset in the search band |
| `neighbour_next_best` | The same count at the next-best alignment in the search band |
| `neighbour_best_decoy` | The highest such count in any decoy band elsewhere in the recording |
| `step_kind` | Second stage, filled only for windows with a step: `timeline` for a jump in the timing offset between the two recordings (the output files call this a step in the sample timeline; the label does not imply that samples are missing), `watch_waveform` for a step that comes with a change in the watch waveform |
| `step_time_s` | Midpoint of the two R-peaks between which the offset changes, in the window (s). The step lies somewhere between those R-peaks; `results/step_times.csv` gives intervals |
| `step_ms`, `step_se_ms` | Size of the step (12-lead time minus watch time, after the step minus before it) and its standard error |
| `ibi_offset_before_step_s` | For a `timeline` step: offset of the part of the window before the step, defined as `ibi_offset_s` is. `ibi_offset_s` is then the offset of the part after the step, and the two differ by `step_ms` |
| `first_stage_offset_s` | For a `timeline` step: the single offset that the first stage gave the window |
| `beats_before_step`, `beats_after_step` | For a `timeline` step: number of paired beats in the part of the window before the step and in the part after it |
| `compared_part` | For a `timeline` step: the part whose offset is compared with the published offset in `ibi_minus_published_ms`. `before` or `after`, whichever holds more paired beats; `after` if they hold the same number |

## Limits

- All timing is relative. Nothing here says which device clock is correct.
- Beats are timed on the R-peak in both signals, as in the published alignment. Timing another
  deflection, or another 12-lead lead, shifts offsets by a few milliseconds to tens of
  milliseconds.
- The five windows located by the fallback rest on a neighbour prediction and on 12 to 26
  paired beats each. The fallback's acceptance rule was tested on randomly degraded copies of
  windows with a known offset (`code/checks.py`); real artefacts may be more structured.
- The cause of the millisecond steps is not known. The second stage corrects their effect on the
  offset without settling which device they come from, and it cannot see steps near the ends of a
  window or between windows.
- The weights for beats near the start of a window were fitted to this dataset. Another watch or
  recorder would need its own.
- In the mismatched-recording control, 1 of 647 windows was falsely accepted by IBI matching.
- How each device acquires and filters its samples is not known, so every offset contains an
  unknown constant for each device, which could amount to several milliseconds. The report's
  Limitations section gives four simple cases (0, +3.9, -1.0 and +2.9 ms). No relative result
  depends on this constant.

## Citing

If you use this work, please cite the dataset, PhysioNet and the method it follows. BibTeX
entries are in [`report/references.bib`](report/references.bib).

- Puszkarski B, Ghafour I, Petelczyc M, Hryniów K, Buchner T, Iwanowski M. Simultaneous
  smartwatch and 12-lead electrocardiograms from healthy adults at rest before and after
  exercise (version 1.0.0). PhysioNet, 2026. https://doi.org/10.13026/b402-y671
- Pollard T, Moody BE, Lehman LH, Gow BJ, Fernandes C, Xie C, Johnson A, Mark RG, Heldt T.
  PhysioNet as a global platform for biomedical research. Nature Health 1(8):792-795, 2026.
  https://doi.org/10.1038/s44360-026-00096-z
- Goodwin AJ, Dixon W, Mazwi M, Hahn CD, Meir T, Goodfellow SD, Kazazian V, Greer RW, McEwan A,
  Laussen PC, Eytan D. The truth Hertz: synchronization of electroencephalogram signals with
  physiological waveforms recorded in an intensive care unit. Physiological Measurement
  44(8):085002, 2023. https://doi.org/10.1088/1361-6579/ace49e
- Makowski D, Pham T, Lau ZJ, Brammer JC, Lespinasse F, Pham H, Schölzel C, Chen SHA. NeuroKit2:
  A Python toolbox for neurophysiological signal processing. Behavior Research Methods
  53(4):1689-1696, 2021. https://doi.org/10.3758/s13428-020-01516-y

## Licences

- **Code** (`code/`): MIT, see [`LICENSE`](LICENSE).
- **Report, figures and results** (`report/`, `results/`): Creative Commons
  Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- **Dataset**: not redistributed here. It is available from PhysioNet under CC BY 4.0. The
  columns `participant`, `watch_record`, `reference_record`, `condition` and the three
  `published_*` columns of the results table are copied from the dataset's `alignment.csv` and
  are credited to the dataset's authors.
