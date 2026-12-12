# Calibrated online prediction of remaining endurance time from surface electromyography and perceived exertion: code and records

Md. Mahmudul Hasan Ratul, Department of Industrial Engineering and Management, Khulna University of Engineering & Technology (KUET), Bangladesh.

**Registration.** The analysis plan and its addendum (in `docs/`) were registered on OSF on 12 December 2026 as a retrospective, open-ended registration, after all analyses were completed: https://doi.org/10.17605/OSF.IO/53E82 (https://osf.io/53e82).

**Archived code.** This package is archived on Zenodo, version 1.0.0 at https://doi.org/10.5281/zenodo.25112379; later versions are listed on that record's page.

**Results and features.** The 99 result tables and the extracted features of the original run are archived on Zenodo: https://doi.org/10.5281/zenodo.25113283.

This package holds the code, analysis plan, run logs and tools needed to reproduce every result of the paper from the three datasets. Package version 1.0.1, 12 December 2026. Version 1.0.0 was assembled on 9 December 2026 and completed on 12 December 2026; version 1.0.1 adds the editable Figure 1, the links to the archived code, results and registration, and corrections to this README. No analysis code or result changed.

## What is in the package

| Folder or file | Contents |
|---|---|
| `docs/` | The analysis plan (`analysis_plan_v1.md`, versions 1.0 to 1.6, confirmatory analyses) and its addendum (`analysis_plan_v1_7_addendum.md`, versions 1.7 to 1.7.27, sensitivity and exploratory analyses with their results, the simulation check N24 with its follow-ups N25 and N26, and the record of the clean re-run). Every analysis was specified there before it was run on real data; each version records when. |
| `code/d1` to `code/d5` | Data preparation: download of the archives with checksum checks, the SWIFTIES extraction, and the audits that produced the movement and EMG activity windows used by sensitivity analysis S1. |
| `code/s01` to `code/s21` | The analysis, in the order in which it was run for the paper. These are the scripts that produced the reported results, unchanged except for their file names (the step numbers in their headers and logs are the original ones). Steps 20 and 21 were run in Colab sessions that held the definitions of Step 19; `s20` and `s21` therefore contain those definitions followed by their own code, so that each runs on its own. The one later change: Figure 1 (study design) is now drawn by `code/fig1_design_docx.py`, which `s14` calls, as an editable Word drawing; it replaced the earlier design schematic on 12 December 2026, after the clean re-run. Figure 1 uses no data, so no result is affected. |
| `code/inspection/` | The first two dataset inspections (peeks). They read file listings only and produce nothing that later steps use; kept for the record. |
| `run_all.py` | Runs the steps in order (see below). |
| `tools/compare_results.py` | Compares two results folders value by value, for checking a re-run against the original run. |
| `tools/results_manifest.py` | Lists every result file with its size, md5 and table shape. |
| `tools/make_tables.py` | Rebuilds the results tables from the result files, without recomputing anything. |
| `logs_original/` | The console logs of the original runs, as returned at the time (see `logs_original/LOGS_INDEX.md`). |
| `results_reference/` | The manifest of the original result files and the comparison of the clean re-run with them (see `results_reference/README.md`). |
| `requirements.txt` | The package versions of the original runs. |
| `CITATION.cff` | How to cite this package. |
| `LICENSE` | MIT licence for the code. |

## Data

| Dataset | Source | Files and md5 | Licence |
|---|---|---|---|
| Rotation (Yasar et al., 2024) | Zenodo record 8415066 | `WSD4FEDSRM.zip` 1e5d9db1a0e3a53a4ef27bcd4464b60a | CC BY 4.0 |
| SWIFTIES (O'Sullivan, 2024) | Zenodo record 15172815 (supersedes 11202226) | `Sensor_Data.zip` 6a29192232b45d1f59ef16cf45c09145; `Subject_Data.zip` bafd0fbb504317975ab009fb5425f2eb | CC BY 4.0 |
| Cerqueira et al. (2024) | Zenodo record 14182446 | `sEMG_data.zip` ea7338b95543ada98b1ddc65d4b6aabc; `self_perceived_fatigue_index.zip` 3352c990b2baf2246cfa7b331e52607a | CC BY 4.0 (record version 2, 18 November 2024) |

The data are not redistributed here; step d1 to d3 download them. For SWIFTIES, step d2 reads only the EMG files and the subject data from the 23.6 GB `Sensor_Data.zip` (by HTTP range requests) and stores them in one derived archive, `raw/SWIFTIES_EMG_and_SubjectData.zip` (about 0.36 GB). The derived archive of the original run had md5 0d3145b382c6392303ac38f0e861b2b4. A rebuilt archive holds the same files but will not have the same md5, because zip archives store the time at which each file was written; step s02 prints this md5 and continues if it differs. Step d3 writes the Zenodo checksums of every source file to `logs/source_manifest.json`.

## Software

All results were produced in Google Colab (Linux, 2 CPU cores) with Python 3.13.18, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1 and matplotlib 3.10.0; every log records these versions. The full list of installed packages of the Colab session that reproduced the results (see below) is in `logs_original/rerun_pip_freeze.txt`. Colab's preinstalled versions change over time; if a later Colab image differs, install the versions in `requirements.txt` first (`!pip install -r requirements.txt`, then restart the session).

Random numbers come from numpy's default generator (PCG64), seeded with 20261202 and a stream number recorded for every step in the analysis plan, so a run with the same software versions gives the same numbers. The scripts print their own sanity checks; in the later steps, lines marked "code check" confirm that the new code reproduces earlier results and stop the step if it does not.

## How to reproduce the results

**Step 1. Keep the original results apart.** The scripts always work in `My Drive/fatigue_data`. Before a re-run, rename the existing folder in Google Drive (for example to `fatigue_data_original`). The re-run then creates a fresh `fatigue_data`.

**Step 2. Copy this package to Colab.** Upload the folder (or a zip of it) to Colab or to your Drive, and open a Colab notebook.

**Step 3. Run.** In a Colab cell, change to the package folder and run `%run run_all.py --from d1 --to s21`. Use `%run`, not `!python`: `%run` executes the steps inside the notebook's own Python process, as in the original runs, where the scripts' `drive.mount` call works; a separate process started with `!python` may not be able to mount Drive. This downloads and prepares the data (d1 to d5) and then runs the analysis (s01 to s21). To run only the analysis on data already in `fatigue_data/raw`, use `--from s01`. `%run run_all.py --list` shows the steps; `--only s17` runs one step. Step s13b needs the functions defined by s13 and always runs right after it in the same process. The time each step took is appended to `run_all_timings.csv`. A clean run of the whole pipeline (d1 to s21, one Colab session, 12 December 2026) took 216 minutes; the longest steps were s19 (58 min), s05 (32 min), s07 (21 min), s09 (14 min), d2 (13 min), d3 (13 min) and s16 (11 min); the times of every step are in `logs_original/rerun_console.txt`. Colab sessions can disconnect; the slow steps save their folds as they finish and resume where they stopped when run again.

**Step 4. Compare.** Download both results folders, or work from Drive in Colab, and run `python tools/compare_results.py fatigue_data_original/results fatigue_data/results --out comparison.csv`. Every table is compared value by value; numeric values must agree within 10^-6 (absolute or relative). Figures are not compared automatically; compare them by eye.

**Result of a clean re-run (12 December 2026).** The original results folder was set aside and the whole pipeline was run once with this package, from the data download to s21, in one Colab session with the versions above. All 99 result tables were compared with the originals by `tools/compare_results.py`: 99 of 99 passed, and the largest difference in any value was 0. The comparison report is in `results_reference/comparison_rerun_2026-12-12.csv` (and `.txt`), the console output of the run in `logs_original/rerun_console.txt`, the time of each step in `logs_original/rerun_timings.csv`, and the checksums of the original result files in `results_reference/results_manifest_original.csv`.

**Step 5. Tables.** `python tools/make_tables.py fatigue_data/results tables` writes the results tables as CSV files and a readable `tables.md`.

### Two things that differ from the original sequence

Step s07 (sensitivity analyses) first ran with a coding error that stopped three of its analyses; the script was fixed and re-run, resuming the parts that had finished. The script here is the fixed version, so a clean run produces all of its analyses in one go (addendum, N13). Step s13 stops at Cerqueira with a failed code check, by design of the original sequence; s13b then redoes the Cerqueira part with millisecond time keys (addendum, version 1.7.8). Both logs are in `logs_original/`.

### Running outside Colab

The scripts detect Colab by the presence of `/content`. Elsewhere they read the environment variable `FE_BASE` as the data folder, but this mode was used only to test the code on synthetic data: in it, the feature-extraction steps do not unpack the archives or check their md5, and expect the unpacked folders given by `FE_ROT_LOCAL` and `FE_SW_LOCAL`. Only the Colab route has produced the reported results.

## What has and has not been verified

Every analysis step was first tested on synthetic data and then run once on the real data; the logs of those runs are in `logs_original/`. Steps that re-used earlier results checked, before reporting anything, that their code reproduced the earlier predictions (differences of about 10^-13 s). `run_all.py` and the tools were tested on synthetic data: re-running steps s17 and s18 through `run_all.py` reproduced their earlier outputs exactly (71 of 71 files identical within 10^-6), and s13b ran correctly in the namespace of s13. A complete clean re-run on the real data, from download to figures, was done on 12 December 2026 and reproduced all 99 result tables exactly (see "Result of a clean re-run" above and `results_reference/`).

## Analysis plan and preregistration

The analysis plan and its addendum were written and dated in a private project workspace before each analysis was run. They were deposited on OSF on 12 December 2026, after all analyses were completed, as a retrospective registration: https://doi.org/10.17605/OSF.IO/53E82. The paper therefore calls them an analysis plan written before the analysis, not a preregistration.

## AI assistance

The code was written with the assistance of an AI model (Claude, Anthropic) and run, checked and directed by the author; the paper declares this according to the journal's policy.

## Licence

The code is released under the MIT licence (see `LICENSE`). The analysis plan and addendum are shared under CC BY 4.0. The datasets keep their own licences (CC BY 4.0 for all three).
