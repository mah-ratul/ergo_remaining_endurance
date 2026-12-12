# Run the analysis steps in the order in which they were run for the paper.
#
# Intended for Google Colab, where every result of the paper was produced: each script mounts Google Drive and works
# in My Drive/fatigue_data (raw/, features/, results/, logs/, figures/). See README.md before running.
#
# Usage (in a Colab cell, after copying this package to Colab or Drive; use %run, which runs the steps inside the
# notebook's own process as in the original runs, so that the scripts' drive.mount call works):
#   %run run_all.py --list                    show the steps
#   %run run_all.py --from s01 --to s21       run the analysis steps (data already in Drive/fatigue_data/raw)
#   %run run_all.py --from d1 --to s21        also run the data preparation steps first
#   %run run_all.py --only s17                run one step
#
# The analysis scripts are the files that produced the reported results; they are run unchanged. Step s13b must run in
# the same process right after s13, because it uses the functions and MVC references s13 defines; this runner
# handles that. A step that fails stops the run, except where a script itself catches an error, reports it in its
# log and continues (as s13 does for Cerqueira, which s13b then redoes, exactly as in the original run).

import os, sys, time, runpy, argparse, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    # id, file, what it does
    ('d1', 'd1_peek3_rotation_download.py', 'download the Rotation archive to Drive and check its md5; integrity checks'),
    ('d2', 'd2_audit1_rotation_activity_swifties_archive.py',
     'Rotation movement onset and offset (S1 endpoint); build the SWIFTIES EMG and subject archive from Zenodo'),
    ('d3', 'd3_audit2_cerqueira_download_source_manifest.py',
     'download the Cerqueira archives; source checksums (logs/source_manifest.json); Cerqueira audit'),
    ('d4', 'd4_audit3_cerqueira_timelines.py', 'Cerqueira time columns, samples and labels (diagnosis only)'),
    ('d5', 'd5_audit4_swifties_activity.py', 'SWIFTIES onset and offset from EMG activity (S1 endpoint)'),
    ('s01', 's01_fe_rotation.py', 'Rotation feature extraction'),
    ('s02', 's02_fe_swifties.py', 'SWIFTIES feature extraction'),
    ('s03', 's03_fe_cerqueira.py', 'Cerqueira feature extraction'),
    ('s04', 's04_baselines.py', 'baselines B0 to B3 with split-conformal intervals'),
    ('s04b', 's04b_baselines_fixed_time_fix.py', 'fixed-time checkpoints re-scored (record R1)'),
    ('s05', 's05_model_m_b4_m0.py', 'M, B4 and M0 (three-compartment model and particle filter), nested tuning'),
    ('s06', 's06_confirmatory_stats.py', 'H1 to H4, replication, secondary and exploratory tests (N12)'),
    ('s07', 's07_sensitivity_s3_s5_s6_e1.py', 'sensitivity S3, S5, S6, reproduction check R0, E1'),
    ('s08', 's08_e2_early_emg.py', 'E2: early EMG and individual endurance'),
    ('s09', 's09_sensitivity_s1_s2_endpoints.py', 'sensitivity S1 and S2 (alternative endpoints)'),
    ('s10', 's10_e3_e4_curves_warnings.py', 'E3 accuracy curves, E4 early warnings'),
    ('s11', 's11_e5_emg_plus_self_report.py', 'E5: EMG and self-report combined'),
    ('s12', 's12_mvc_inventory_s4_d1.py', 'MVC inventory, S4 (Borg corrections), D1 re-rounding test'),
    ('s13', 's13_s7_mvc_normalization.py', 'checks on s12, MVC references, S7 (Cerqueira part fails by design; see s13b)'),
    ('s13b', 's13b_s7_cerqueira_e5_recheck.py', 'S7 Cerqueira with millisecond time keys; E5 Cerqueira recheck'),
    ('s14', 's14_figures.py', 'figures 1 to 6 and S1 to S3'),
    ('s15', 's15_n20_transfer.py', 'N20: transfer from Rotation to SWIFTIES shoulder tasks'),
    ('s16', 's16_n21_robustness.py', 'N21: self-report foresight, wider grid, interval score, false discovery rates'),
    ('s17', 's17_n22_nested_grid_fdr_descriptives.py', 'N22: nested grid choice, completed FDR, Section 11 descriptives'),
    ('s18', 's18_n23_task_curves.py', 'N23: per-task curves'),
    ('s19', 's19_n24_simulation_check.py', 'N24: simulation check of the method (known truth, eight scenarios)'),
    ('s20', 's20_n25_followup.py', 'N25: B4 control, error sources, interval width audit, EMG trend curvature'),
    ('s21', 's21_n26_mechanism.py', 'N26: cause of the late-task deficit (slope heterogeneity, time drift, error direction)'),
]
IDS = [s[0] for s in STEPS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from', dest='start', default='s01')
    ap.add_argument('--to', dest='end', default='s21')
    ap.add_argument('--only', default=None)
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    if a.list:
        for i, f, what in STEPS:
            print(f'{i:5s} {f:50s} {what}')
        return
    if a.only:
        sel = [a.only]
    else:
        sel = IDS[IDS.index(a.start): IDS.index(a.end) + 1]
    if 's13b' in sel and 's13' not in sel:
        sys.exit('s13b needs the functions defined by s13 in the same process: run --from s13 --to s13b (or further).')
    g13 = None
    log = os.path.join(HERE, 'run_all_timings.csv')
    for sid in sel:
        f = dict((i, fn) for i, fn, _ in STEPS)[sid]
        path = os.path.join(HERE, 'code', f)
        print('\n' + '#' * 110 + f'\n# {sid}: {f}\n' + '#' * 110, flush=True)
        t0 = time.time()
        if sid == 's13b':
            exec(compile(open(path, encoding='utf-8').read(), path, 'exec'), g13)
        else:
            g = runpy.run_path(path, run_name='__main__')
            if sid == 's13':
                g13 = g
        dt = (time.time() - t0) / 60
        print(f'# {sid} finished in {dt:.1f} min', flush=True)
        new = not os.path.exists(log)
        with open(log, 'a') as fh:
            if new:
                fh.write('step,file,finished_at,minutes\n')
            fh.write(f'{sid},{f},{datetime.datetime.now().isoformat()},{dt:.2f}\n')


if __name__ == '__main__':
    main()
