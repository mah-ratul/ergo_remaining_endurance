# Logs of the original runs

These are the console outputs of the original runs, as they were returned at the time. The complete set of log files that the scripts wrote to `My Drive/fatigue_data/logs` in the original runs (40 files, copied on 12 December 2026) is in `drive_logs/`; it includes logs not listed below, `source_manifest.json` (source checksums) and the audit tables and activity-window files. The installed packages of the reproducing session are in `rerun_pip_freeze.txt`; the console output of the clean re-run of 12 December 2026 is `rerun_console.txt`, and the time of each of its steps is in `rerun_timings.csv`. (remotezip, used only by d1 and d2, is installed by those scripts at run time and is therefore not in the package list.)

| File | Step | Run |
|---|---|---|
| dataset_peek.txt | inspection, peek 1 | 2 December 2026 |
| dataset_peek2.txt | inspection, peek 2 | 2 December 2026 |
| dataset_peek3.txt | d1 | 2 December 2026 |
| audit1.txt | d2 | 2 December 2026 |
| audit2.txt | d3 | 2 December 2026 |
| audit3.txt | d4 | 2 December 2026 |
| audit4.txt | d5 | 2 December 2026 |
| baselines.txt | s04 | 3 December 2026 |
| baselines_fixed_time_fix.txt | s04b | 3 December 2026 |
| model_m.txt | s05 | 3 December 2026 |
| stats.txt | s06 | 3 December 2026 |
| sensitivity_run1_with_coding_error.txt | s07, first run (stopped in three analyses) | 3 December 2026 |
| sensitivity_run2_after_fix.txt | s07, after the fix | 3 December 2026 |
| e2_mechanism.txt | s08 | 3 December 2026 |
| sensitivity_endpoints.txt | s09 | 3 December 2026 |
| e3_e4.txt | s10 | 3 December 2026 |
| step12.txt | s12 | 3 December 2026 |
| step13.txt | s13 | 3 December 2026 |
| figures.txt | s14 | 8 December 2026 |
| step15.txt | s15 | 8 December 2026 |
| step16.txt | s16 | 9 December 2026 |
| step17.txt | s17 | 9 December 2026 |
| step18.txt | s18 | 9 December 2026 |
| step19.txt | s19 | 11 December 2026 |
| step20.txt | s20 | 11 December 2026 |
| step21.txt | s21 | 12 December 2026 |
| rerun_console.txt | d1 to s21, clean re-run | 12 December 2026 |

Not here (they are in the Drive logs folder): the feature-extraction logs of s01 to s03, the E5 log of s11 and the log of s13b.
