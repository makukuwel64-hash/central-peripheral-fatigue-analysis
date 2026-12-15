# Peripheral responses and corticomuscular coupling during repeated elbow movements

This repository contains derived half-cycle features and Python code for examining how peripheral responses (X) and estimated beta-band corticomuscular coherence (Y) vary with repetition progress (Z). The table includes 728 half-cycles, with 364 in each movement direction, from 30 trials in 23 participants. Seven participants contributed two trials.

## Reproduce the analyses

Use Python 3.11 in a fresh environment. Run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python analysis/contrasts.py
python analysis/cmc.py
python analysis/decoding.py --jobs 4
python analysis/compare_models.py --jobs 4
python analysis/model_statistics.py
```

Each command writes CSV files to `results/`. Use `--out PATH` for a different directory. The decoding script includes a full grid search and 199 draws per null condition. Set `--jobs 1` to reduce memory use. For a shorter check use `--draws 0 --out check` to omit null features. Keep the original row order to reproduce the random draws.

| Analysis | Main output files | Reading the results |
|---|---|---|
| Stage contrasts | `contrasts_seconds.csv`, `contrasts_normalized.csv` | Paired differences in the order named. The normalized family replaces the two lag measures with percentages of duration. Other variables retain their units. |
| Associations | `trial_associations.csv`, `association_summary.csv` | Spearman correlations within each trial and direction, averaged within each participant before group summaries. |
| CMC | `cmc_detection.csv`, `cmc_repeat.csv` | Threshold crossings by stage and agreement across the seven paired trials per direction. |
| Prediction | `metrics.csv`, `participant_scores.csv`, `trial_scores.csv`, `predictions.csv` | Pooled, participant and trial performance, and out-of-fold predictions. Filter by training and evaluation scope. |
| Model comparisons | `paired_test.csv`, `null_summary.csv`, `permutation.csv` | Paired RMSE differences, null reference distributions and within-trial changes in error. |

## Feature dictionary

The row key in [half_cycle_features.csv](features/half_cycle_features.csv) consists of the first four columns.

| Column | Definition |
|---|---|
| `participant` | Study code P01–P23. Keep all trials of a participant together in cross-validation. |
| `trial_id` | Retained trial within participant, T01 or T02. |
| `phase_short` | ASC for elbow flexion and DESC for extension. |
| `cycle_index` | One-based repetition number within trial and direction. |
| `stage` | Early covers the first two repetitions, Late the last two, and Middle the remainder. |
| `cycle_progress` | Z = (k − 1)/(K − 1), where K is the number of repetitions. Z represents repetition order. No independent measure of fatigue severity was collected. |
| `duration_sec` | Half-cycle duration in seconds. |
| `emg_mdf_20_200_hz` | Surface EMG median frequency over 20–200 Hz, in Hz. |
| `emg_rms_mV` | Surface EMG root mean square amplitude in mV. |
| `r_robust_range_kohm` | Fabric resistance range between the 5th and 95th percentiles, in kΩ. |
| `r_coverage_ratio`, `r_complete` | Fraction of the half-cycle covered by the resistance recording and completeness indicator (1 complete, 0 partial). Four extension half-cycles retain estimates from the available samples. |
| `c3_beta_rel_pct` | Relative beta power at C3, in percent. |
| `beta_cmc_multitaper` | Archived beta-band CMC feature used for stage contrasts. The column retains its original analysis label. |
| `beta_cmc_mean_debiased` | Bias-adjusted mean beta-band coherence used for Y. |
| `legacy_fraction_beta_above95` | Fraction of beta frequency bins exceeding the nominal 95% threshold. Any positive fraction counts as a crossing. A participant counts once per stage and direction if any half-cycle crosses. |
| `angle_rom_deg` | Elbow range of motion in degrees. |
| `angle_speed_p95_deg_s` | 95th percentile of angular speed in degrees per second. |
| `emg_centroid_sec`, `r_rate_centroid_sec`, `angle_speed_centroid_sec` | Response centroids for EMG, resistance rate and angular speed in seconds from half-cycle onset. |

## Analysis details

- **Timing.** Subtract the EMG centroid from the mechanical centroid, then multiply each lag by 100 and divide by the duration of that half-cycle. Stage medians are taken within trials and then across trials within participants. The bootstrap uses 5,000 participant resamples per contrast in the original direction, variable and comparison order. The paired signed-rank tests use Benjamini–Hochberg adjustment across 48 comparisons in each analysis. Normalized differences are in percentage points.
- **Coordinates.** Each trial and direction uses its first two cycles for calibration. X combines oriented log changes in MDF, RMS and resistance using robust scaling and a participant-balanced first principal component. Y is the change in Fisher-transformed square-root coherence. Descriptive coordinates in `coordinates.csv` are separate from model training. Rank correlations adjusted for Z are undefined when one residual rank vector is constant. Counts in the output reflect this.
- **Prediction.** Each outer fold holds out one participant. The five inner validation groups are listed in `folds.py`. X is refitted in every training fold using both directions. Input scaling and RBF-SVR tuning are direction-specific. Middle + Late evaluation is provided for both the full fit and a post-calibration refit. The training-mean baseline, X, Y, X+Y and peripheral component models share the outer folds.
- **Weighting.** Pooled scores use half-cycles. For participant-equal RMSE, average squared errors within trials, average trial MSEs per participant, take square roots, then average across participants. The paired statistic is RMSE(X) minus RMSE(X+Y). Positive values favor adding Y. Sign-test probabilities are Holm-adjusted over the two directions.
- **Controls.** With the observed X+Y hyperparameters fixed, refit each model using either Y shuffled within trial and direction or an AR(1) input calibrated on the training fold. The permutation analysis averages all within-trial donor values for each row. Positive signed changes indicate increased MAE. Absolute changes measure sensitivity. Observed intervals use a participant bootstrap. Null intervals are empirical quantiles across draws.

## Three-model comparison

Run `compare_models.py` followed by `model_statistics.py` with the same output directory. The first script trains polynomial ridge regression, RBF-SVR and ExtraTrees on X+Y with identical participant holds and five inner folds. It saves 2,184 predictions for Table 4 and Figure 10 in `model_predictions.csv` and 138 selected settings in `model_parameters.csv`. The ExtraTrees seed is 20260918. The second script produces the following files.

- `model_intervals.csv` gives the pooled metrics and participant bootstrap intervals for Table S10.
- `model_friedman.csv` reports direction-specific Friedman tests of participant-level RMSE.
- `model_pairs.csv` gives Table S11. Differences are first model minus second. Wins count participants with lower RMSE for the first model. Exact sign tests omit ties and use Holm adjustment over the six comparisons.

The 20,000 paired draws (seed 20261215) retain all trials and both directions for each sampled participant. Percentile intervals are pointwise and conditional on the original out-of-fold predictions. They quantify variation in participant composition with fitted models held fixed. The training sets overlap across outer folds. Interpret these comparisons as descriptive evidence about this cohort.

## Scope

This release contains derived features and analysis code only. It excludes continuous recordings and the full signal processing database. The commands above start at the feature level. The optional `cmc.py --signals PATH` step requires aligned 1 kHz half-cycle arrays (processed C3 and full-wave rectified EMG) from continuous EEG and EMG. Each NPZ must contain one-dimensional arrays named `eeg` and `emg` with the same length, using filenames such as `P01_T01_ASC_1.npz`. These arrays are outside this release. The feature table alone cannot regenerate the shifted-EMG surrogate distribution.
