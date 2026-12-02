# HenTwin — analysis code and processed data

Code and processed data for:

> Y. Dhaliwal, S. Rao, and S. Neethirajan, "HenTwin: A Multimodal State-Space Framework Toward a Digital Twin for Longitudinal Monitoring of Laying Hens," submitted to *IEEE Internet of Things Journal* (manuscript IoT-69091-2026).

The notebook `HenTwin_Analysis.ipynb` reproduces every computed number, table and figure in the manuscript (Figs. 6–18, Figs. S1–S2, Tables II–VII and Table S1) from eight processed input files. `HenTwin_Audit_Table.xlsx` maps each reported value to the notebook cell and the output file it comes from.

---

## 1. Repository contents

```
HenTwin/
├── README.md
├── HenTwin_Analysis.ipynb                       # main analysis (46 cells)
├── HenTwin_Audit_Table.xlsx                     # manuscript value → cell → output file
├── Room_1-Temperature__RH____THI.xlsx           # input 1
├── Room_5-Temperature__RH____THI.xlsx           # input 2
├── thermal_data_HenTwin_Project_Final_Version.xlsx  # input 3
├── acoustic_kpis_room1.xlsx                     # input 4
├── acoustic_kpis_room5.xlsx                     # input 5
├── EE_fixed_duration_room1.csv                  # input 6
├── EE_fixed_duration_room5.csv                  # input 7
├── opticalflow_weekly_pivot.csv                 # input 8
├── scripts/
│   ├── compute_acoustic_kpis.py                 # WAV clips → inputs 4–5
│   └── compute_EE_fixed_duration.py             # WAV clips → inputs 6–7
└── outputs/                                     # created by the notebook
    ├── csv/
    └── figures/
```

## 2. Input files

| # | File | Content | Produced by |
|---|------|---------|-------------|
| 1–2 | `Room_1-…THI.xlsx`, `Room_5-…THI.xlsx` | DHT22 readings for Rooms 1 and 5, one sheet per month (June–November 2025): morning minimum/maximum temperature, afternoon temperature, morning and afternoon relative humidity (°C, %) | Manual logging at 08:00 and 16:00 |
| 3 | `thermal_data_HenTwin_Project_Final_Version.xlsx` | 649 annotated thermal images (two-day-of-age session + weeks 1–25): week, image file name, image-level maximum, minimum and mean temperature (°C) | FLIR Ignite export (FLIR Cx5) |
| 4–5 | `acoustic_kpis_room1.xlsx`, `acoustic_kpis_room5.xlsx` | Sheet `clip_level_results`: one row per clip (284 in Room 1, 293 in Room 5) with duration, energy entropy (nats), spectral centroid, band energy ratio (2–5 kHz) and other features | `scripts/compute_acoustic_kpis.py` |
| 6–7 | `EE_fixed_duration_room1.csv`, `EE_fixed_duration_room5.csv` | One row per clip: energy entropy on non-overlapping 9-s segments (898 frames each), in nats and divided by ln 898 | `scripts/compute_EE_fixed_duration.py` |
| 8 | `opticalflow_weekly_pivot.csv` | Weekly optical-flow descriptors for Room 1, weeks 5–25 (mean flow before/during/after caretaker entry, entry reactivity index, etc.) | Dense Inverse Search optical flow (OpenCV 4.5) on GoPro video |

Length-normalized energy entropy (EE / ln N) is computed inside the notebook (cell 6) from the clip-level values in inputs 4–5.

Two morning readings with invalid relative humidity are excluded inside the notebook (cell 3): Room 1, 2025-11-27 (missing) and Room 5, 2025-09-08 (102 %). THI for those days uses the afternoon reading alone; the excluded readings are written to `outputs/csv/thi_excluded_readings.csv`.

**Raw data.** The raw audio recordings (WAV), video recordings and thermal images are not included in this repository because of their size. They are available from the corresponding author (S. Neethirajan, sureshraja@dal.ca) upon request.

**Optical-flow features (input 8).** `opticalflow_weekly_pivot.csv` was produced from the Room 1 GoPro video (weeks 5–25) as follows; the extraction script is available from the corresponding author upon request.

1. *Clips:* three clips of about 15 min per week (days 1, 4 and 7), each centred on a caretaker entry and divided into before (7 min), during (1–2 min) and after (7 min) conditions.
2. *Pre-processing (per frame):* grayscale, cropped to the bird-occupied floor area, resized to 640 × 360 pixels, mild Gaussian blur.
3. *Optical flow:* Dense Inverse Search (OpenCV 4.5), computed on every other frame (15 frame pairs per second); motion magnitude M = √(u² + v²).
4. *Window features:* each condition is split into non-overlapping 30-s windows; per window, mean, standard deviation and 95th percentile of motion magnitude, motion entropy, and fraction of active pixels (magnitude > 0.3).
5. *Weekly values:* window features averaged by week and condition (e.g. `mean_flow_before`), plus the derived indices: entry reactivity (during − before), recovery (after − during), return-to-baseline ratio (after / before) and disturbance amplification (95th percentile during / median before).

The notebook uses `mean_flow_before` as the motion state variable and `entry_reactivity_index` in the motion-descriptor sensitivity analysis (cell 23).

## 3. Software

The authors ran the notebook with Python 3.13.5. All outputs were also reproduced, value for value, in a fresh environment with:

| Package | Version |
|---|---|
| Python | 3.13 |
| pandas | 3.0.5 |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| statsmodels | 0.15.0 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| openpyxl | 3.1.5 |

```bash
pip install pandas numpy scipy statsmodels scikit-learn matplotlib seaborn openpyxl jupyter
```

Figures are drawn in Arial; if Arial is not installed, matplotlib substitutes another sans-serif font. Only the typeface changes.

## 4. How to reproduce the results

**Step 1 (optional) — acoustic features from the raw audio.** Only needed to regenerate inputs 4–7 from the WAV clips. Place the clips in `audio/room1/` and `audio/room5/`, then run from the repository folder:

```bash
python scripts/compute_acoustic_kpis.py        # → acoustic_kpis_room1.xlsx, acoustic_kpis_room5.xlsx
python scripts/compute_EE_fixed_duration.py    # → EE_fixed_duration_room1.csv, EE_fixed_duration_room5.csv
```

Both scripts use 25 ms frames with a 10 ms hop; the fixed-duration script uses 9-s segments.

**Step 2 — the analysis.** Keep the notebook in the same folder as the eight input files, open it in Jupyter, and choose *Kernel → Restart & Run All*. The full run takes about one minute. Cell 1 checks that the input files are present. All tables are written to `outputs/csv/` and all figures (600 dpi) to `outputs/figures/`.

**Random seeds.** Every resampling procedure uses `numpy.random.default_rng(0)`: the clip sub-sampling (cell 9), the moving-block bootstrap of the transition model (cell 24; cell 25 reuses the same 2,000 replicates), the BER sign check (cell 26), the age-augmented ARX (cell 27) and the multivariate change-point permutation test (cell 31). Re-running gives identical results.

## 5. Where each manuscript result is produced

### Figures

The figure file names predate the final figure numbering; use this table.

| Manuscript | Cell | File in `outputs/figures/` |
|---|---|---|
| Fig. 6 | 16 | `fig1_thi_both_rooms.png` |
| Fig. 7 | 13 | `fig7_spearman_correlations.png` |
| Fig. 8 | 20 | `figB_cross_room_correlations.png` |
| Fig. 9 | 44 | `fig9_A_matrix_heatmap_jointARX.png` |
| Fig. 10 | 45 | `fig10_stability_eigenvalues_jointARX.png` |
| Fig. 11 | 17 | `fig6_thi_vs_ee_scatter.png` |
| Fig. 12 | 28 | `fig12_EE_perturbation_jointARX.png` |
| Fig. 13 | 28 | `fig13_full_state_perturbation_jointARX.png` |
| Fig. 14 | 30 | `fig16_changepoint_detection.png` |
| Fig. 15 | 19 | `fig15_pca_biplot.png` |
| Fig. 16 | 32 | `fig16_cross_room_transfer_jointARX.png` |
| Fig. 17 | 33 | `fig17_room_EE_offset_raw_vs_normalized.png` |
| Fig. 18 | 36 | `fig18_two_tier_holdout.png` |
| Fig. S1 | 46 | `FigS1_residual_diagnostics_ARX.png` (and `.pdf`) |
| Fig. S2 | 42 | `figS2_impulse_response_jointARX.png` |

Figs. 1–5 are diagrams and photographs and are not generated by code.

### Tables

| Manuscript | Cell(s) | File in `outputs/csv/` |
|---|---|---|
| Table II | 23, 24, 39 | `joint_arx_steady_states.csv`, `arx_parameters.csv`, `baseline_forecast_insample.csv` |
| Table III | 22, 24 | printed by cells 22 and 24 |
| Table IV | 40 | `rolling_origin_validation.csv` |
| Table V | 39 | `baseline_forecast_loo.csv` |
| Table VI | 34 | printed by cell 34 |
| Table VII | 37, 38 | `two_tier_split_sweep.csv` |
| Table S1 | 27 | `age_augmented_arx.csv` |

### Main analyses

| Analysis (manuscript section) | Cell | Output file |
|---|---|---|
| Weekly THI, invalid-reading exclusion (III.C) | 3 | `thi_excluded_readings.csv` |
| Wet-bulb sensitivity, Chen vs Stull (VIII.D) | 4 | `thi_reconstruction_summary.csv`, `thi_wetbulb_sensitivity_weekly.csv` |
| Weekly master data, Rooms 1 and 5 | 8 | `hentwin_master_room1.csv`, `hentwin_master_room5.csv` |
| Acoustic sub-sampling sensitivity (IV.A) | 9 | printed |
| Fixed-duration energy entropy (IV.A, VII.H) | 10 | `EE_fixed_duration_weekly.csv`, `EE_fixed_duration_summary.csv` |
| Spearman and Pearson correlations (VII.A, V.A) | 12, 14 | `spearman_room1.csv`, `spearman_room5.csv`, `pearson_matrix_room1.csv`, `pearson_matrix_room5.csv`, `cross_room_correlation_comparison.csv` |
| PCA (VII.F) | 18 | printed |
| Age adjustment of THI associations (V.D, VII.C) | 22 | printed |
| Motion-descriptor sensitivity, steady states (V.C, V.D) | 23 | `contemporaneous_thi_regressions.csv`, `joint_arx_steady_states.csv` |
| Joint ARX with moving-block bootstrap (V.B, V.D) | 24 | printed |
| Bootstrap stability, long-run intervals (V.E, VII.B, VII.D) | 25 | `bootstrap_stability.csv` |
| BER coupling sign check (V.D) | 26 | printed |
| Age-augmented ARX (VII.C, Table S1) | 27 | `age_augmented_arx.csv` |
| Pettitt change-points (VII.E) | 29, 31 | `changepoint_detection_results.csv`, `changepoint_multiple_comparison.csv` |
| Raw vs length-normalized EE offset (VII.H) | 33 | `room_EE_offset_raw_vs_normalized.csv` |
| Leave-one-out validation (VII.G) | 39 | `baseline_forecast_insample.csv`, `baseline_forecast_loo.csv` |
| Rolling-origin validation (VII.G) | 40 | `rolling_origin_validation.csv` |
| Residual diagnostics (VII.G) | 41, 43 | `residual_diagnostics.csv`, `arx_parameters.csv`, `residual_normality_detail.csv` |
| Impulse responses (VII.G) | 42 | `impulse_response_functions.csv` |

Cell 41 writes `arx_parameters.csv`, which cells 42, 44 and 45 read, so the notebook must be run in order.

## 6. Audit table

`HenTwin_Audit_Table.xlsx` lists each computed value reported in the manuscript, with the notebook cell and output file that produce it and the exact output value. A few descriptive values (for example clip durations and the thermal-image dispersion) are computed directly from the input files rather than printed by the notebook; these are marked in the table with the file and column used.

