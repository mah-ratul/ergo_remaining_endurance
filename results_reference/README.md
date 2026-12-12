# Original results

`results_manifest_original.csv` lists every file of the original results folder (`My Drive/fatigue_data/results`, 2,790 files, written on 12 December 2026 before the clean re-run) with its size, md5 and, for tables, its number of rows and columns. It identifies the archived results as the ones the paper reports.

`comparison_rerun_2026-12-12.csv` (and the same report as text, `comparison_rerun_2026-12-12.txt`) compares the 99 result tables of the clean re-run of 12 December 2026 with the originals, value by value, with `tools/compare_results.py`: 99 of 99 passed, with a largest difference of 0.

To archive the results themselves with the package (recommended for the deposit), copy `fatigue_data/results` here as `results/` (the `*_parts` folders hold resumable intermediate files and can be left out) and `fatigue_data/figures` as `figures/`; their checksums can be checked against `results_manifest_original.csv`. The three datasets are licensed CC BY 4.0, so the prepared feature files (`fatigue_data/features`) can be archived as well, which keeps the analysis reproducible from s04 onward if a source repository changes.
