# Analysis Plan, version 1.6

**Study:** Online, sEMG-personalized prediction of remaining endurance time with calibrated uncertainty
**Author:** Md. Mahmudul Hasan Ratul
**Date:** Version 1.0 written and approved on 3 December 2026, after the data audits and before any model was fitted or evaluated, with these choices on the open points: primary checkpoint at 30% elapsed, comparator B4 included, relative amplitude used instead of MVC normalization. Versions 1.1 and 1.2 (3 December 2026) record deviations D1 to D3 and implementation notes, all made after feature extraction and before any model was fitted. Version 1.3 (3 December 2026) records D4, made after testing the baseline code on synthetic data and before any model was fitted to real data. Version 1.4 (3 December 2026) records the baseline run on real data: a code fix to fixed-time checkpoints (N7), the Cerqueira primary sample, and the H1 comparator, all fixed before any work on the proposed method M. Version 1.5 (3 December 2026) specifies M, B4 and M0 in full (N8 to N11, D5); it was written after testing the code on synthetic data only and before the code was run on any real data. Version 1.6 (3 December 2026) records the run of M, B4 and M0 on real data (R4) and the computational details of the statistical tests (N12); N12 was written after the predictions in R4 were seen and before any statistical test was computed.
**Random seed for all stochastic steps:** 20261202
**Recommended:** register this text on OSF (osf.io) or commit it to the code repository to obtain a verifiable timestamp.

## Deviation log (Rule F)

**D1 (version 1.1): definition of sensitivity analysis S5.** Version 1.0 flagged a Rotation window as low-resolution when the RMS of any muscle was below 10 rounding steps (0.01 mV) and excluded affected trials in S5. Feature extraction showed that 66% of Rotation windows meet this condition for at least one muscle (per muscle 5% to 33%, highest in posterior deltoid and pectoralis major, which are largely inactive in the opposite rotation), so trial-level exclusion would remove most of the data and S5 could not serve as a check. The 10-step threshold was also overly conservative: rounding to 0.001 mV adds white noise with an RMS of about 0.0003 mV, which holds about 0.1% of signal power at 10 steps and about 1% at 3 steps, the latter shifting mean frequency by roughly 1 to 2 Hz against fatigue-related shifts of 10 to 30 Hz. New definition: in S5, for each muscle, the spectral features (mean frequency, median frequency, log FInsm5) are set to missing in windows where that muscle's RMS is below 3 rounding steps; no trials are excluded. In addition, the effect of rounding is measured directly by re-rounding high-resolution windows to coarser steps and reporting the resulting change in each feature. The primary analysis is unchanged.

**D2 (version 1.2): corrected Cerqueira count under Rule A; rule unchanged.** Version 1.0 stated that 23 Cerqueira trials fall under Rule A, leaving 133 EMG-evaluable. That count came from an audit script that used a 3 s tolerance instead of the 2 s in Rule A. Applying Rule A as written gives 40 trials, leaving 116 EMG-evaluable trials. Most of the additional 17 trials end 2 to 3 s before the label stream, largely reflecting a systematic offset between the EMG and label devices (muscle activity ends a median of 1.4 s before the label stream ends). Rule A is kept as written; all 40 trials are re-included in sensitivity analysis S3.

**D3 (version 1.2): conformal binning variable.** Version 1.0 computed a separate conformal quantile for each bin of true elapsed fraction (elapsed time divided by true endurance time). True endurance time is unknown at prediction time, so assigning a test point to a bin by true elapsed fraction would leak the outcome into the interval. Bins are instead defined by predicted progress, elapsed time divided by (elapsed time plus predicted remaining time), which is available at prediction time. Evaluation checkpoints are still selected by true elapsed fraction, which is legitimate because checkpoints only choose where performance is measured.

**D4 (version 1.3): B1 score scale, a diagnostic variant, and the H1 comparator.** (a) Version 1.2 (N6) scaled B1's conformal scores by the interquartile range of the remaining times of training trials still running. A test of the code on synthetic data (no real data used) showed that late in a task only a handful of training trials are still running, so this spread becomes unstable and intervals reached widths of up to 10^13 s. B1 is therefore scored unscaled (scale 1), like B0 and B3; its point prediction is unchanged. (b) B2 is also reported with unscaled scores, labelled B2u, as a diagnostic of whether scaling by a predictive spread helps; B2u has the same point predictions as B2 and is not used in any hypothesis test. (c) Section 9 named the H1 comparator as B1 or B2, whichever has the lower MAE at 30%. B0 is also sensor-free and is now included in that choice, which can only make the comparison stricter for the proposed method.

**D5 (version 1.5): equivalent implementations of three statements in Section 6; no change in substance.** (a) Section 6 says each particle is "simulated forward until its residual capacity falls below the target load". At constant target load this has a closed-form solution (N8), which is used instead of numerical simulation; the result is the same. (b) Section 6 says that for Cerqueira "effective intensity is unknown and is filtered jointly with F". Without any load information, F and intensity cannot be separated, and the model's predictions depend on them only through endurance time T; the filter therefore tracks log T for Cerqueira, with a log-normal prior by movement (N8), which is the same model expressed in its identifiable parameter. (c) Section 6 specifies systematic resampling when the effective sample size falls below 1000. Because the person's parameters are fixed during a trial, resampling alone would make the particles collapse onto a few values; each resampling is therefore followed by two Metropolis moves that leave the posterior unchanged (the standard resample-move method, N9).

## Records made after the baseline run on real data (version 1.4)

**R1 (code fix to N7, no rule change).** Cerqueira windows advance by round(1259.26) = 1259 samples, that is 0.99979 s, so window times never equal 10, 20, 30 or 60 s exactly, and the first baseline run, which required an exact match, found no fixed-time checkpoints in Cerqueira. Fixed-time checkpoints now use the step nearest to the fixed time within 0.5 s, as N7 intends. Predictions were re-scored without refitting; all elapsed-fraction results were unchanged (largest difference 5 x 10^-15 s).

**R2 (Cerqueira primary sample).** One Cerqueira subject, S1, has no EMG-evaluable trial: all 12 of S1's trials fall under Rule A (median gap between EMG end and label end 2.9 s). The primary Cerqueira analysis therefore has 12 test subjects and 116 trials; S1's endpoints are still used to fit the sensor-free baselines (N1). The median gap per subject ranges from 1.0 to 3.5 s and is nearly constant within subjects, which indicates a session-specific synchronization offset between the EMG and label devices rather than lost EMG. Rule A is kept as written; sensitivity analysis S3 re-includes S1 and the other 39 Rule A trials.

**R3 (H1 comparator, fixed before work on M).** Subject-level MAE of remaining time at 30% elapsed on Rotation: B0 16.9 s, B1 16.7 s, B2 17.0 s. The H1 comparator is B1. For context, at 30% the generic EMG regression B3 had a higher MAE than B1 in all three datasets (Rotation 18.9 s), and B1's MAE at 30% equalled 28% (Rotation), 32% (SWIFTIES) and 55% (Cerqueira) of the median endurance time of evaluated trials (60, 90 and 231.5 s). Pooled 90% coverage across all test steps was 0.885 to 0.894 for B0 to B2 across datasets. These results were seen before M was designed; M's design and tuning use only inner leave-one-subject-out splits of Rotation training subjects, as Section 6 states.

## Records made after the run of M, B4 and M0 on real data (version 1.6)

**R4 (run of M, B4 and M0; no change to any method).** The code specified in N8 to N11 was run once on real data on 3 December 2026 (44 min for Rotation, 4 min for SWIFTIES, 2 min for Cerqueira), without any change after the run. Descriptive subject-level MAE of remaining time at 30% elapsed (M, B1, M0, B4): Rotation 15.2, 16.7, 16.9, 14.5 s; SWIFTIES 28.2, 28.5, 28.8, 25.3 s; Cerqueira 129.7, 127.0, 134.2, 120.1 s. After 50% elapsed, M had a higher MAE than B1 in all three datasets (Rotation at 90%: 15.5 against 13.4 s). Pooled coverage over all test steps for M was 0.892 (Rotation), 0.897 (SWIFTIES) and 0.870 (Cerqueira). Tuning: the recovery rate R = 0.0045 per second, the upper bound of the grid, was selected for M in 33 of 34 Rotation folds and in the global selection, and kappa = 32, the strongest tempering in the grid, in 31 of 34 folds and in the global selection; B4 and M0 also selected R = 0.0045 globally. Selections at the boundary of a grid indicate that the tuning criterion might have improved beyond it; any analysis with a wider grid is exploratory and will be reported as such. The confirmatory tests (Section 9, N12) are computed on these predictions.

## Implementation notes (N1 to N7: version 1.2, fixed before any model was fitted; N8 to N11: version 1.5, fixed before M was run on real data; N12: version 1.6, fixed before any statistical test was computed)

These specify details the plan left open; N1 to N7 apply identically to every method.

**N1 (training data for endpoints).** Sensor-free baselines (B0, B1, B2) are fitted on the endpoints of all training-subject trials not excluded entirely, including Rule A trials and SWIFTIES Sub7 StSh25 (whose endpoint is known though its EMG file is missing), as Rule A states. EMG-based models are fitted only on EMG-evaluable trials. All methods are evaluated only on EMG-evaluable trials of the test subject.

**N2 (task conditions).** Rotation: the six tasks (direction by load). SWIFTIES: the eight tasks. Cerqueira: the twelve protocol movements (trial number), which also serves as the task-type factor in B2 because Cerqueira has no intensity information.

**N3 (B1 fallback).** If fewer than 3 training trials of the same condition last longer than the current elapsed time, B1 uses all training trials regardless of condition; if none last longer, the prediction is 0 s.

**N4 (B2 specification).** Ordinary least squares on log endurance time with log intensity and dummy-coded task type (Rotation: direction; SWIFTIES: joint and mode; Cerqueira: movement). Residuals are taken as normal on the log scale; conditional quantiles given survival to time t are computed in closed form.

**N5 (B3 specification).** Histogram gradient boosting (scikit-learn HistGradientBoostingRegressor: 300 iterations, learning rate 0.05, 31 leaf nodes, minimum 40 samples per leaf, L2 regularization 1.0, seed 20261202) on log(remaining time + 1 s). Inputs: the current features of every muscle, their running means since the start of the trial, elapsed time and its logarithm, intensity where available, and dummy-coded task type. Hyperparameters are fixed and not tuned.

**N6 (conformal details, amended by D4).** All error scores use log(remaining time + 1 s) to keep the final second finite. The scale of each score is the method's own interquartile range on that log scale (floor 0.05) for B2, B4, M and M0, and 1 for B0, B1 and B3 (D4). Predicted-progress bins are tenths from 0 to 1; a bin with fewer than 30 calibration points uses the quantile pooled over all bins. Point predictions and intervals both come from the model fitted on the 70% fitting subjects, for every method, so that point accuracy and intervals refer to the same model.

**N7 (checkpoints, implementation corrected in R1).** For each test trial and each elapsed fraction from 10% to 90%, the evaluation point is the step whose time is nearest to that fraction of true endurance time, provided it is within 1 s; fixed-time checkpoints (10, 20, 30, 60 s) use the step nearest to that time, within 0.5 s, in trials still running at that time.

**N8 (the model of M, B4 and M0).** *Fatigue model.* In the Xia and Frey Law three-compartment model at a constant target load I (% of maximum), active capacity is held at I while fatigued capacity MF grows as (F I / R)(1 minus e^(minus R t)); exhaustion occurs when residual capacity 100 minus MF falls to I. Endurance time is therefore T = minus (1/R) ln(1 minus R (100 minus I) / (F I)), set to 5 times the longest training endurance when the logarithm is undefined (load below the model's threshold) or larger. Fatigue progress, the share of the fatigue that will have built up at exhaustion, is p(t) = (1 minus e^(minus R t)) / (1 minus e^(minus R T)), which is 0 at the start and 1 at exhaustion. Dynamic tasks are represented by their nominal load. *Prior.* For each training trial, F is back-calculated from its endurance time and intensity; log F is regressed on log intensity and dummy-coded task type (as in N4), and the residual standard deviation gives a log-normal prior for a new person's F. For Rotation, each particle's intensity is drawn uniformly within plus or minus 5 points of the range midpoint (Rule D). For Cerqueira, log T is given a normal prior by movement (D5b). *Survival.* At time t the person is known to be still working, so only parameter values with T greater than t have weight. *Observation model.* Each observed channel follows y(t) = c + beta p(t) + e, where c is a trial-specific intercept with a normal distribution across trials (mean mu_c, variance tau^2) and e is independent noise with variance s^2. The intercept is integrated out exactly, so person-specific baseline levels (for example a high resting mean frequency) carry no information by themselves; only change consistent with fatigue progress does. Channels are treated as independent. beta, mu_c, tau^2 and s^2 are estimated separately for each channel and observation group (Rotation: direction; SWIFTIES: joint by mode; Cerqueira: prime-mover muscle from the protocol; pooled across groups if a group has fewer than 3 training trials) by within-trial least squares on the training trials, using their true endurance times. *Channels.* M uses the EMG features of all muscles in the fixed set (Rule C), in one of three feature sets: spec (mean frequency and log FInsm5), spec_amp (spec plus the logarithm of relative RMS, floored at 0.001) and all (spec_amp plus median frequency). B4 uses one channel: the self-reported value at each new report (Rotation and SWIFTIES: each new Borg rating time; Cerqueira: the first label value and each change of level). M0 uses no channel; it is the prior with survival only, and is reported as an ablation (M against M0 isolates the contribution of EMG; B4 against M0 that of self-report).

**N9 (the filter).** Each trial starts with 2000 particles drawn from the prior. Every 1-s step, each particle's weight is its likelihood of all observations so far, raised to the power 1/kappa, times the survival indicator; kappa at least 1 tempers the likelihood because consecutive 2-s windows overlap by half and their errors are correlated. When the effective sample size falls below 1000, particles are resampled systematically and then moved by two Metropolis steps (random walk on log F with step equal to the particles' standard deviation, floor 0.02; for Rotation also on intensity within its range, step 1 point) targeting the full-history tempered posterior with survival (D5c). If no particle survives, particles are redrawn from the prior restricted to T greater than t and reweighted by their full-history likelihood. The prediction at each step is the weighted median of T minus t; the weighted quartiles give the spread used for conformal scaling (N6). Random numbers are seeded by dataset, stage, fold, method and trial, so every run is reproducible.

**N10 (tuning).** Grids: recovery rate R in {0.0005, 0.0015, 0.0045} per second (spanning published joint-specific values), feature set in {spec, spec_amp, all}, kappa for EMG in {2, 8, 32}, kappa for self-report in {1, 4, 16}. M is tuned over R, feature set and kappa (27 settings), B4 over R and kappa (9), and M0 over R (3), by the same procedure, so that the comparisons are fair. In each Rotation outer fold, the setting is chosen by inner leave-one-subject-out over that fold's fitting subjects only (calibration subjects are not used, so the conformal calibration remains independent of tuning). The criterion is the subject-level MAE of remaining time in seconds averaged over the 20%, 30% and 40% checkpoints; ties go to the first setting in grid order. For SWIFTIES and Cerqueira, the setting is chosen once by the same inner procedure over all Rotation subjects and applied unchanged; nothing is tuned on external data. All criterion values are saved (m_tuning.csv).

**N11 (folds, calibration and evaluation of M, B4 and M0).** Outer folds, fitting and calibration subjects, conformal calibration and checkpoints are identical to the baselines (same seeds), so all comparisons are paired.

**N12 (computation of the tests in Section 9).** All tests use the subject as the unit: errors and widths at a checkpoint are averaged over each subject's trials, and paired differences are M minus comparator. The comparator is B1 (R3) in all three datasets. *H1:* two-sided Wilcoxon signed-rank test on the subject differences in absolute error at 30% (subjects with a zero difference dropped, as in the standard Wilcoxon procedure); effect sizes: median and mean subject difference with 95% hierarchical-bootstrap confidence intervals (10,000 resamples: subjects with replacement, then trials with replacement within each selected subject), percentage change of the subject-mean MAE, number of subjects in whom M is better, and the matched-pairs rank-biserial correlation. *H2:* coverage of M pooled over all test steps (every 1-s prediction), the quantity that split-conformal calibration targets; 95% confidence interval from the hierarchical bootstrap (subjects, then whole trials); p-value one-sided, equal to the share of bootstrap estimates below 0.88; share of subjects with coverage of at least 0.80. Coverage at each checkpoint is reported descriptively. *H3:* interval width at the 30% checkpoint, tested as H1. *H4:* B2-predicted endurance is B2's prediction at the first step of the trial (elapsed time plus predicted remaining time) from the same outer fold; each subject's deviation is the mean over trials of the absolute log ratio of actual to predicted endurance; gain is B2's minus M's subject-mean absolute error at 30%; two-sided Spearman test, with a bootstrap confidence interval over subjects. *Multiplicity:* Holm correction over the four p-values on Rotation. *Replication:* the same four tests on SWIFTIES and Cerqueira, without correction. *Secondary* (Section 9): M against M0, B3 and B4 at 30%, tested as H1. *Exploratory, specified after the R4 predictions were seen:* B4 against B1 at 30% and at 70%, B4 against M at 70%, and M against B1 at 70%, tested as H1 and reported as exploratory. Random numbers are seeded by dataset and test.

## 1. Aim and research questions

**Aim.** To predict, during a fatiguing upper-limb task and for a person not seen in training, how much time remains until exhaustion, with a prediction interval whose stated coverage holds.

**RQ1 (sensor-free benchmark).** How accurately can information that needs no wearable sensor (elapsed time, task type and task intensity) predict remaining endurance time in unseen people?

**RQ2 (value of sEMG).** Does online, sEMG-driven personalization of a biophysical endurance model predict remaining time more accurately than sensor-free and purely data-driven baselines, particularly early in the task?

**RQ3 (calibrated uncertainty).** Do conformal prediction intervals reach their stated coverage in unseen people across three independent datasets, and how does interval width change as the task progresses?

**RQ4 (who benefits).** Is the gain from sEMG larger for people whose endurance departs most from the population endurance model?

**Descriptive aim.** Report how often self-reported fatigue decreases during exhaustive tasks when participants are free to report decreases.

## 2. Hypotheses

**H1 (primary).** At 30% of elapsed endurance time, the proposed method has a lower mean absolute error (MAE) of remaining time than the best sensor-free baseline. Tested on the primary dataset (Rotation).

**H2.** The method's 90% prediction intervals achieve pooled empirical coverage of at least 0.88 in each dataset.

**H3.** At equal target coverage, the method's intervals are narrower on average than those of the best sensor-free baseline.

**H4.** Across subjects, the method's improvement over the sensor-free endurance model is positively correlated with how far that subject's endurance departs from the population model's prediction.

The 30% checkpoint is chosen because the closest prior EMG-based endurance study needed 50 to 70% of the signal before its predictions were reliable.

## 3. Datasets

| Dataset | Zenodo record | Source checksum (md5) | People | Trials | Task | Load information | Role |
|---|---|---|---|---|---|---|---|
| Rotation (Yasar et al., 2024) | 8415066 | WSD4FEDSRM.zip 1e5d9db1a0e3a53a4ef27bcd4464b60a | 34 | 204 | Dynamic shoulder internal and external rotation, 3 loads | Range of %MVIC | Primary: development and tuning |
| SWIFTIES (O'Sullivan, 2024) | 15172815 (supersedes 11202226) | Sensor_Data.zip 6a29192232b45d1f59ef16cf45c09145; Subject_Data.zip bafd0fbb504317975ab009fb5425f2eb | 32 | 256 | Static and dynamic shoulder and elbow flexion, 2 loads | Exact standardized intensity per person | External validation |
| Cerqueira et al. (2024) | 14182446 | sEMG_data.zip ea7338b95543ada98b1ddc65d4b6aabc; self_perceived_fatigue_index.zip 3352c990b2baf2246cfa7b331e52607a | 13 | 156 | 12 dynamic upper-limb movements, uni-articular and compound | None | External validation without load information |

All three datasets are real recordings from healthy adults. Rotation and SWIFTIES are licensed CC BY 4.0; the Cerqueira license is to be confirmed and stated in the paper. Checksums of every source file are stored in logs/source_manifest.json in the analysis Drive folder. The SWIFTIES EMG and subject files used were extracted from the source archive into a derived archive (md5 0d3145b382c6392303ac38f0e861b2b4).

## 4. Data cleaning and exclusion rules

**Rule A (truncated EMG).** If the EMG ends more than 2 s before the exhaustion endpoint, the trial is excluded from EMG-based evaluation but kept for endpoint statistics. Sensitivity analysis S3 adds these trials back, evaluated up to the point where their EMG ends.

**Rule A, endpoint not credible.** Rotation subject 27, task 3 is excluded from all analyses: its reported end (122 s) conflicts with the recording, which ends at 80.9 s while movement is still going on.

**Rule B (impossible ratings).** Borg values outside 6 to 20 are set to missing.

**Rule B2 (isolated implausible drop).** A single Borg value that falls by more than 3 points and is followed by a return to at least the earlier level is set to missing. This rule was defined after inspecting the data, and the paper will state so.

**Rule C (fixed muscle sets and author-flagged files).** Muscle sets were chosen by biomechanical relevance before any modelling. Rotation uses all six recorded muscles (pectoralis major, latissimus dorsi, anterior deltoid, posterior deltoid, infraspinatus, upper trapezius). SWIFTIES uses anterior deltoid, upper trapezius, biceps brachii and triceps brachii; latissimus dorsi is dropped for every subject because the authors flag it as noisy in three subjects and it contributes little to shoulder or elbow flexion. Cerqueira uses the four recorded muscles of the moving arm (anterior, medial and posterior deltoid, biceps brachii). A trial is excluded from EMG-based evaluation if the authors flag a muscle within the fixed set for that trial or if its file is missing.

**Rule D (Rotation intensity).** Intensity is the midpoint of each load range (35, 45 or 55% of MVIC), with a uniform uncertainty of plus or minus 5 percentage points carried into the model. Sensitivity analysis S6 uses the range bounds.

**Rule E (time origin and endpoint).** Time zero is the start of the recording. Audits showed movement begins at the recording start (median 0 s; 95th percentile 0.8 s in Rotation from the gyroscope, 1.1 s in SWIFTIES and 2.2 s in Cerqueira from EMG activity; Cerqueira median 0.2 s, so sensitivity analysis S8 is not triggered). The primary endpoint is each dataset's own protocol endpoint: reported trial length (Borg 20) for Rotation, recorded endurance time (Borg 20) for SWIFTIES, and end of the label stream for Cerqueira.

**Rule F (deviations).** Any change to these rules after results exist is reported alongside the original version, with the reason. Deviations are listed in the Deviation log at the top of this document.

**Resulting sample (confirmed by the feature-extraction runs and the baseline run of 3 December 2026)**

| Dataset | Trials | Excluded entirely | Excluded from EMG evaluation (Rule A) | Missing file or author-flagged muscle (Rule C) | EMG-evaluable trials | Subjects in primary evaluation |
|---|---|---|---|---|---|---|
| Rotation | 204 | 1 (subject 27, task 3) | 3 (subject 21 task 3, subject 30 task 6, subject 10 task 1) | 0 | 200 | 34 |
| SWIFTIES | 256 | 0 | 1 (Sub11 StEl45) | 4 (Sub7 StSh25 file missing; Sub20 StSh25 biceps; Sub21 StEl25 biceps and deltoid; Sub22 StEl25 trapezius) | 251 | 32 |
| Cerqueira | 156 | 0 | 40 (listed in cerqueira_trials.csv; see D2; includes all 12 trials of S1, see R2) | 0 | 116 | 12 |
| Total | 616 | 1 | 44 | 4 | 567 trials | 78 |

Borg cleaning: Rule B sets 7 SWIFTIES values to missing, Rule B2 sets 1 SWIFTIES value to missing (Sub29, StEl25, 105 s). Rotation's single genuine decrease (subject 28, task 3: 17, 16, 17) is kept. Cerqueira labels never decrease; one Cerqueira trial never reaches level 2.

## 5. Signal processing (frozen)

Trailing padding rows in Cerqueira files are removed (at most 3 rows, in 33 trials). Sampling rates are 1000 Hz (Rotation, SWIFTIES) and 1259.26 Hz (Cerqueira). Filtering is causal (forward only) so that the pipeline can run in real time: a 4th-order Butterworth band-pass of 20 to 400 Hz for the 1000 Hz datasets and 20 to 450 Hz for Cerqueira, plus notch filters at 50 Hz and its harmonics within the pass band. Windows are 2 s long and advance every 1 s (Cerqueira: 1259 samples, 0.99979 s), so predictions update once per second. Welch spectra use 0.512 s segments with 50% overlap at every sampling rate (512 samples at 1000 Hz, 645 at 1259.26 Hz).

Four features are computed per muscle and window, each from data recorded so far: RMS amplitude expressed relative to the RMS of the same muscle over the first 5 s of the same trial (over the data so far when fewer than 5 s exist); mean frequency and median frequency from a Welch spectrum; and the Dimitrov spectral fatigue index FInsm5 (log scale). Relative amplitude is used instead of MVC normalization because it uses only information available at prediction time, avoids Cerqueira's irregular multi-rate MVC files, and remains possible for SWIFTIES Sub7, whose shoulder MVCs are missing. Sensitivity analysis S7 uses MVC normalization where possible.

Rotation EMG is rounded to 0.001 mV and SWIFTIES EMG to 0.0001. For each muscle and window, a low-resolution flag is set when that muscle's RMS is below 3 rounding steps (D1). The share of flagged windows per muscle is reported. Sensitivity analysis S5 handles these windows as defined in D1.

## 6. Models

All models predict remaining time R(t) = T_end minus t at every second t, using only information available up to t, with outputs clipped at zero.

**B0 (population median).** R(t) = max(m minus t, 0), where m is the median endurance of training subjects for the same task condition.

**B1 (clock with survival).** R(t) is the median of T minus t among training trials of the same condition with T greater than t (fallback in N3).

**B2 (sensor-free endurance model).** Log endurance time is modelled as a + b log(intensity) + c (task type) + noise, fitted on training subjects (the Frey Law and Avin power-law form); remaining time is the median of the fitted distribution conditioned on T greater than t (specification in N4). For Cerqueira, intensity is unknown, so B2 uses movement only.

**B3 (direct EMG regression).** Gradient-boosted regression of log remaining time on the current EMG features, their running means since the start, elapsed time, intensity and task type, fitted on training subjects (specification in N5).

**B4 (personalization from self-report, no EMG).** The same state-space model as M, updated from Borg ratings as they arrive (Cerqueira: level presses) instead of EMG. It tests whether a sensor beats asking the worker. Specification in N8 to N10.

**M0 (ablation, added in version 1.5).** The same state-space model with no observations: the prior updated only by the fact that the person is still working (N8).

**M (proposed method).** A three-compartment fatigue model (Xia and Frey Law) with the recovery rate R fixed at a population value fitted on training subjects and the fatigue rate F treated as each person's unknown parameter, with a log-normal prior fitted on training subjects' endurance times given intensity. A particle filter (2000 particles, systematic resampling when the effective sample size falls below 1000) updates the belief about F every second from the EMG features through a linear-Gaussian observation model fitted on training subjects only. Each particle is simulated forward until its residual capacity falls below the target load, which gives a predictive distribution of remaining time. For Rotation, the plus or minus 5% intensity uncertainty enters as particle-level variation in intensity. For Cerqueira, effective intensity is unknown and is filtered jointly with F. Implementation details (observation-model features, noise levels, population R) are chosen by inner leave-one-subject-out validation on Rotation training subjects only and frozen before any test fold is evaluated. Full specification in N8 to N11 and D5.

**Conformal calibration.** Within each outer fold, training subjects are split by subject into 70% for fitting and 30% for calibration. Conformity scores are absolute errors in log remaining time, scaled by each method's predictive spread where N6 says so. A separate 90% quantile with the finite-sample correction is computed for each bin of predicted progress (D3), and intervals are back-transformed to seconds (details in N6).

## 7. Validation design

Primary: leave-one-subject-out on Rotation (34 outer folds), with all fitting, tuning and calibration inside the training subjects of each fold. External: the design and hyperparameters frozen on Rotation are re-fitted within SWIFTIES and Cerqueira by leave-one-subject-out without re-tuning (N10). Exploratory: train on Rotation and test on SWIFTIES shoulder tasks using the shared muscles (anterior deltoid, upper trapezius).

## 8. Outcome measures

Point accuracy: MAE of remaining time in seconds and MAE of log(predicted over true) remaining time (both plus 1 s, N6), evaluated at elapsed fractions of 10% to 90% of true endurance time and at fixed elapsed times of 10, 20, 30 and 60 s (N7). Elapsed fraction selects evaluation points only and is never a model input. Intervals: empirical coverage, mean width and interval (Winkler) score, pooled and per subject. Primary endpoint: subject-level MAE at the 30% elapsed checkpoint on Rotation.

## 9. Statistical analysis

The subject is the unit of analysis; trial-level errors are averaged within subject first. H1: M against the best sensor-free baseline (B0, B1 or B2, whichever has the lowest subject-level MAE at 30%; D4; determined as B1 in R3), two-sided Wilcoxon signed-rank test on paired subject means, with a 95% confidence interval for the median paired difference from a hierarchical bootstrap (10,000 resamples of subjects, then trials). H2: pooled coverage with a hierarchical-bootstrap 95% confidence interval and the share of subjects with individual coverage of at least 0.80. H3: paired comparison of subject-mean interval widths, as in H1. H4: Spearman correlation between each subject's gain (B2 error minus M error at 30%) and their mean absolute log ratio of actual to B2-predicted endurance, with a bootstrap confidence interval. Holm correction across H1 to H4 on the primary dataset; external datasets are reported as replication with effect sizes and confidence intervals. Full curves of error, coverage and width against elapsed fraction are reported for every method, with per-dataset and per-task breakdowns. Secondary comparisons, reported descriptively with the same paired tests but outside the Holm family: M against B3 (theory-based against generic EMG model), M against M0 (value of EMG within the same model) and M against B4 (sensor against self-report). Computational details in N12.

## 10. Sensitivity analyses

| Code | Change | Purpose |
|---|---|---|
| S1 | Endpoint = movement or EMG offset | Dependence on the reported end time |
| S2 | Endpoint = first time Borg reaches 19 (Cerqueira: first level-2 press) | Effect of lingering at 19 |
| S3 | Add Rule A trials, evaluated up to the end of their EMG (includes Cerqueira S1, R2) | Bias from excluding truncated trials |
| S4 | Replace obvious Borg typos with the intended value | Effect of Rules B and B2 |
| S5 | Spectral features set to missing per muscle in windows with RMS below 3 rounding steps; plus direct re-rounding test (D1) | Effect of amplitude rounding |
| S6 | Rotation intensity at the range bounds | Effect of Rule D |
| S7 | MVC-normalized amplitude where available | Effect of the normalization choice |
| S8 | Cerqueira time zero = detected onset (not triggered: median onset 0.2 s) | Time-origin alignment |

## 11. Descriptive analyses

Monotonicity: across 460 trials where reporting a decrease was possible (Rotation 204, SWIFTIES 256), self-reported fatigue genuinely decreased in 1 (Rotation subject 28). Time spent at Borg 19 before ending (Rotation): median 10 s, 90th percentile 30 s, maximum 90 s. Endurance time by task and intensity in each dataset. Timing of Cerqueira level transitions: median 32% of the trial for level 1 and 67% for level 2. Within-trial trends of each EMG feature against elapsed time (feature-extraction sanity checks) are reported per dataset and muscle. Median gap between EMG end and label end per Cerqueira subject (R2). Settings selected for M, B4 and M0 in each Rotation fold (N10, R4).

## 12. Reproducibility

Source checksums, per-session environment logs, the fixed seed, a list of every excluded trial with its rule, and code on GitHub archived on Zenodo with a DOI, including one script that regenerates every table and figure. AI assistance in coding and writing will be declared following the target journal's policy.
