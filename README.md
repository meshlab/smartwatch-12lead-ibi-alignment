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
  reliable, each within 6 ms of the published offset (mean difference 0.03 ms, SD 0.78 ms).
- **IBI matching synchronises more windows.** It synchronised 643 of the 647 windows, 42 more
  than the 601 flagged reliable. A gap-tolerant fallback located the other four.
- **Six signal-derived published offsets differ** from the offset found here by one or more beat
  intervals (0.48 to 5.3 s). All six are flagged unreliable in the published table.
- **Drift within a window is negligible:** -7.2 ± 2.1 ppm, about 0.22 ms over 30 s.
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
| `code/make_figures.py` | Draws the two figures of the report |
| `results/ibi_vs_published_alignment.csv` | One row per watch window (647 rows) |
| `results/*.txt` | Output of `report_numbers.py`, `checks.py` and `control_synthetic.py` |
| `report/` | The report: LaTeX source (`report.tex`), BibTeX references (`references.bib`), PDF and the two figures (`figures/`) |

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
python code/make_figures.py      /path/to/dataset    # figures, about 1 minute
python code/checks.py            /path/to/dataset    # controls and checks, about 8 minutes
python code/control_synthetic.py                     # simulated-data control, about 2 minutes
```

`run_alignment.py` should print 643 windows as `ibi_matching` and 4 as `neighbour_refined`.

The files here were produced with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1,
scikit-learn 1.9.1, neurokit2 0.2.12, wfdb 6.3.0 and matplotlib 3.11.2.

To rebuild the report:

```
cd report
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

## Method in brief

1. Both signals are filtered at 0.5 to 40 Hz with a 50 Hz notch. R-peaks are detected with the
   NeuroKit2 default method at each signal's own rate (watch 128 Hz, 12-lead lead I 500 Hz) and
   refined with a three-point parabola.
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
   break it. The result is accepted if it pairs more beats than every decoy band elsewhere in
   the recording and at least 1.5 times as many as the next-best alignment in the band.

## Columns of `ibi_vs_published_alignment.csv`

| Column | Meaning |
| --- | --- |
| `participant`, `watch_record`, `reference_record`, `condition` | As in the dataset's `alignment.csv` |
| `published_offset_s` | `offset_s` from `alignment.csv` |
| `published_alignment_reliable` | `alignment_reliable` from `alignment.csv` |
| `published_align_method` | `align_method` from `alignment.csv` |
| `sync_status` | `ibi_matching`: accepted by IBI matching. `neighbour_refined`: no IBI solution, located by the gap-tolerant fallback. `within_one_beat`: located by the fallback, but an alignment one beat away pairs nearly as many beats. `not_synchronised`: none of these. The last two do not occur in this table |
| `ibi_offset_s` | Offset from this analysis, with the same definition as `offset_s`: seconds from the first sample of the 12-lead record to the first sample of the window. Taken from the fitted line at the end of the window |
| `ibi_offset_end_of_sample_s` | The same alignment with each sample stamped at the end of its sampling interval. Equals `ibi_offset_s` plus 1/500 s minus 1/128 s |
| `ibi_minus_published_ms` | `ibi_offset_s` minus `published_offset_s`, in milliseconds |
| `drift_ppm`, `drift_se_ppm` | Slope of the fitted line and its standard error: change in offset per unit of watch time, in parts per million |
| `ibi_run_length` | Length of the IBI runs that gave the solution: 20, 10 or 6 |
| `runs_agreeing` | Number of IBI runs that agreed on the offset within 10 ms |
| `beats_watch` | Beats detected in the watch window |
| `beats_12lead` | 12-lead beats under the window at the fitted offset |
| `beats_paired` | 12-lead beats with a watch beat within 10 ms of the fitted line |
| `residual_sd_ms` | SD of paired beats about the fitted line |
| `slip_ratio` | Residual SD at the best one- or two-beat shift divided by the residual SD at the chosen offset. Larger means a clearer choice. Empty when no shifted alignment pairs enough beats |
| `clock_offset_s` | Window start time minus 12-lead recording start time, from `records.csv` (1 s resolution) |
| `clock_gap_s` | Fitted position of the window's first sample minus `clock_offset_s` |
| `neighbour_score` | For windows with no IBI solution: watch beats within 5 ms of a 12-lead beat at the best constant offset in the search band |
| `neighbour_next_best` | The same count at the next-best alignment in the band |
| `neighbour_best_decoy` | The highest such count in any decoy band elsewhere in the recording |

## Limits

- All timing is relative. Nothing here says which device clock is correct.
- Beats are timed on the R-peak in both signals, as in the published alignment. Timing another
  deflection, or another 12-lead lead, shifts offsets by a few milliseconds to tens of
  milliseconds.
- The four windows located by the fallback rest on a neighbour prediction and on 12 to 26
  paired beats each. The fallback's acceptance rule was tested on randomly degraded copies of
  windows with a known offset (`code/checks.py`); real artefacts may be more structured.
- In the mismatched-recording control, 1 of 647 windows was falsely accepted by IBI matching.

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
