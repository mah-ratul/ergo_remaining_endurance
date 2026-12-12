# Regenerate the results tables from the saved result files. Nothing is recomputed; every number is read from
# results/*.csv, so a table can always be traced to the file and column it came from.
#
# Usage:  python make_tables.py RESULTS_DIR OUTPUT_DIR
#
# Writes OUTPUT_DIR/T*.csv (full precision) and OUTPUT_DIR/tables.md (rounded, for reading). Table numbering here
# is the package's own; the manuscript's tables are built from these files.

import os, sys
import numpy as np, pandas as pd

METHODS = ['B0', 'B1', 'B2', 'B3', 'M0', 'M', 'B4', 'E5']


def read(d, f):
    p = os.path.join(d, f)
    return pd.read_csv(p) if os.path.exists(p) else None


def main(d, out):
    os.makedirs(out, exist_ok=True)
    tabs = []

    t = read(d, 'n22c_endurance.csv')
    if t is not None:
        tabs.append(('T1_endurance_by_task', 'Endurance time by task (s), trials not excluded entirely', t))

    t = read(d, 'stats_tests.csv')
    if t is not None:
        keep = [c for c in ['dataset', 'role', 'test', 'n_subjects', 'mean_a', 'mean_b', 'mean_diff', 'mean_diff_lo',
                            'mean_diff_hi', 'median_diff', 'subjects_a_better', 'rho', 'coverage', 'ci_lo', 'ci_hi',
                            'share_subjects_cov_ge_080', 'p', 'p_holm'] if c in t.columns]
        tabs.append(('T2_confirmatory_and_replication', 'H1 to H4 (Rotation, Holm) and their replication',
                     t[t.role.isin(['confirmatory', 'replication'])][keep]))

    t = read(d, 'e3_curves.csv')
    if t is not None:
        for meas, title in [('mae_s', 'Subject-level MAE of remaining time (s)'), ('coverage', 'Coverage of 90% intervals'),
                            ('width_s', 'Mean interval width (s)')]:
            pv = t.pivot_table(index=['dataset', 'checkpoint'], columns='method', values=meas)
            pv = pv[[m for m in METHODS if m in pv.columns]].reset_index()
            tabs.append((f'T3_{meas}_by_checkpoint', f'{title} by elapsed fraction (E3; E5 in figures/e5_curves.csv)', pv))

    t = read(d, 'n21c_fixed_time.csv')
    if t is not None:
        tabs.append(('T4_mae_fixed_times', 'Subject-level MAE (s) at fixed elapsed times (N21c)', t))

    t = read(d, 'n21c_interval_score.csv')
    if t is not None:
        tabs.append(('T5a_interval_score_mean', 'Interval (Winkler) score, subject-level mean (s) (N21c)', t))
    t = read(d, 'n23_interval_score_spread.csv')
    if t is not None:
        tabs.append(('T5b_interval_score_spread', 'Interval score over all steps, spread over subjects (s) (N23)', t))

    w = read(d, 'e4_warning.csv')
    if w is not None:
        w = w[(w.rule == 'point') & (w.threshold_s == 15.0)]
        tabs.append(('T6a_warnings_point_15s', 'Warnings under the point rule at 15 s (E4)', w))
    t = read(d, 'n21a_rules.csv')
    if t is not None:
        tabs.append(('T6b_rating_threshold_rules', 'Rating-threshold warning rules (N21a i)', t))

    t = read(d, 'n22b_fdr.csv')
    if t is not None:
        tabs.append(('T7_all_tests_with_q', 'Secondary, exploratory and sensitivity tests with Benjamini-Hochberg q (N22b)',
                     t[[c for c in ['family', 'source', 'dataset', 'test', 'effect', 'ci_lo', 'ci_hi', 'p', 'q',
                                    'q_extended'] if c in t.columns]]))

    t = read(d, 'transfer_tests.csv')
    if t is not None:
        tabs.append(('T8_transfer', 'Transfer from Rotation to SWIFTIES shoulder tasks (N20)',
                     t[[c for c in t.columns if not c.startswith(('coverage_', 'MAE_')) or c in
                        ('coverage_MT', 'coverage_B4T', 'coverage_M0T', 'coverage_B3T', 'coverage_MW2')]]))

    t = read(d, 'n22a_tests.csv')
    if t is not None:
        tabs.append(('T9_nested_grid', 'Out-of-sample choice from the wider grid (N22a)',
                     t[[c for c in ['criterion', 'checkpoint', 'comparison', 'n_subjects', 'mean_a', 'mean_b', 'mean_diff',
                                    'mean_diff_lo', 'mean_diff_hi', 'subjects_a_better', 'p'] if c in t.columns]]))

    t = read(d, 'n22c_emg_trends.csv')
    if t is not None:
        tabs.append(('T10_emg_trends', 'Within-trial change of the EMG features (N22c)', t))

    md = ['# Results tables', '', f'Generated from `{os.path.abspath(d)}`. Values rounded for reading; full precision '
          'in the CSV files next to this one.', '']
    for name, title, t in tabs:
        t.to_csv(os.path.join(out, f'{name}.csv'), index=False)
        md += [f'## {name}: {title}', '', t.round(3).to_markdown(index=False), '']
    with open(os.path.join(out, 'tables.md'), 'w') as f:
        f.write('\n'.join(md))
    missing = [f for f in ['n22c_endurance.csv', 'stats_tests.csv', 'e3_curves.csv', 'n21c_fixed_time.csv',
                           'n21c_interval_score.csv', 'n23_interval_score_spread.csv', 'e4_warning.csv', 'n21a_rules.csv',
                           'n22b_fdr.csv', 'transfer_tests.csv', 'n22a_tests.csv', 'n22c_emg_trends.csv']
               if not os.path.exists(os.path.join(d, f))]
    print(f'{len(tabs)} tables written to {out}' + (f'; result files not found: {missing}' if missing else ''))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python make_tables.py RESULTS_DIR OUTPUT_DIR')
    main(sys.argv[1], sys.argv[2])
