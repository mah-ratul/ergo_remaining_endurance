# ===== Step 4b: fixed-time checkpoint fix + Cerqueira subject check =====
# Cerqueira windows advance by round(1259.26) = 1259 samples, i.e. 0.99979 s, so window times are never
# exactly 10, 20, 30 or 60 s and the exact-match rule in Step 4 found no fixed-time checkpoints there.
# N7 rule as implemented now: the step nearest to the fixed time, within 0.5 s, in trials still running.
# This only re-scores saved predictions; no model is refitted.
import os, numpy as np, pandas as pd
BASE = '/content/drive/MyDrive/fatigue_data' if os.path.exists('/content') else os.environ.get('FE_BASE', './base')
ALPHA, FRACS, FIXED_T = 0.10, [round(0.1 * k, 1) for k in range(1, 10)], [10, 20, 30, 60]
REPORTED = ['B0', 'B1', 'B2', 'B3', 'B2u']
L1 = lambda r: np.log(np.maximum(r, 0.0) + 1.0)

def checkpoints(pred):
    rows, keep = [], [k for k in pred.columns if k.startswith(('pt_', 'lo_', 'hi_'))]
    for (subj, task), g in pred.groupby(['subject', 'task'], sort=False):
        T, tt = g['T_end'].iloc[0], g['t'].values
        targets = [(f'frac_{f:.1f}', f * T, 1.0) for f in FRACS] + \
                  [(f'time_{ft}s', float(ft), 0.5) for ft in FIXED_T if T > ft]
        for name, target, tol in targets:
            i = int(np.argmin(np.abs(tt - target)))
            if abs(tt[i] - target) <= tol:
                r = g.iloc[i]
                rows.append(dict(subject=subj, task=task, checkpoint=name, t=r.t, T_end=T, y=r.remaining_s,
                                 **{k: r[k] for k in keep}))
    return pd.DataFrame(rows)

def summarise(cp, methods):
    out = []
    for ck, g in cp.groupby('checkpoint'):
        for m in methods:
            lo, hi, y, p = g[f'lo_{m}'], g[f'hi_{m}'], g['y'], g[f'pt_{m}']
            d = pd.DataFrame({'subject': g['subject'], 'ae': np.abs(p - y), 'ale': np.abs(L1(p) - L1(y)),
                              'cov': (y >= lo) & (y <= hi), 'w': hi - lo,
                              'wk': (hi - lo) + (2 / ALPHA) * np.maximum(lo - y, 0) + (2 / ALPHA) * np.maximum(y - hi, 0)})
            subj = d.groupby('subject').mean()
            out.append(dict(checkpoint=ck, method=m, n_trials=len(g), n_subjects=len(subj),
                            MAE_s_subject_mean=subj['ae'].mean(), MAE_s_subject_median=subj['ae'].median(),
                            MAE_log_subject_mean=subj['ale'].mean(), coverage_pooled=d['cov'].mean(),
                            coverage_subject_min=subj['cov'].min(), width_mean_s=d['w'].mean(),
                            winkler_mean=d['wk'].mean()))
    return pd.DataFrame(out)

lines, all_cp, all_sum = [], [], []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)

for ds in ['rotation', 'swifties', 'cerqueira']:
    pred = pd.read_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz')
    cp = checkpoints(pred); cp.insert(0, 'dataset', ds)
    sm = summarise(cp, REPORTED); sm.insert(0, 'dataset', ds)
    all_cp.append(cp); all_sum.append(sm)
    say(f'\n===== {ds.upper()} =====')
    n_fixed = cp[cp.checkpoint.str.startswith('time_')].groupby('checkpoint').size()
    say('fixed-time checkpoints found (trials):', n_fixed.to_dict())
    fx = sm[sm.checkpoint.str.startswith('time_')].pivot(index='method', columns='checkpoint', values='MAE_s_subject_mean')
    say('Fixed-time subject-level MAE (s):\n' + fx.round(1).to_string())
    tr = pd.read_csv(f'{BASE}/features/{ds}_trials.csv')
    tr = tr[~tr['excluded_entirely'].astype(bool) & tr['emg_evaluable'].astype(bool)]
    say(f'median endurance of evaluated trials {tr.T_end.median():.1f} s (IQR {tr.T_end.quantile(.25):.1f} to '
        f'{tr.T_end.quantile(.75):.1f}); B1 MAE at 30% as share of median endurance: '
        f'{sm[(sm.checkpoint=="frac_0.3")&(sm.method=="B1")].MAE_s_subject_mean.iloc[0]/tr.T_end.median():.2f}')
    s30 = sm[sm.checkpoint == 'frac_0.3'].set_index('method')[['MAE_log_subject_mean', 'coverage_subject_min']]
    say('At 30%: MAE of log remaining time and lowest single-subject coverage:\n' + s30.round(3).to_string())

say('\n===== CERQUEIRA SUBJECTS =====')
tr = pd.read_csv(f'{BASE}/features/cerqueira_trials.csv')
g = tr.groupby('subject').agg(trials=('task', 'size'), evaluable=('emg_evaluable', 'sum'),
                             ruleA=('ruleA_truncated', 'sum'),
                             gap_median_s=('T_end', lambda s: np.nan))
g['gap_median_s'] = (tr['T_end'] - tr['emg_end_s']).groupby(tr['subject']).median()
say(g.to_string())
say('subjects with no EMG-evaluable trial:', list(g.index[g.evaluable == 0]))

pd.concat(all_cp).to_csv(f'{BASE}/results/baselines_checkpoints.csv', index=False)
pd.concat(all_sum).to_csv(f'{BASE}/results/baselines_summary.csv', index=False)
with open(f'{BASE}/logs/baselines_fix_fixedtime.txt', 'w') as f:
    f.write('\n'.join(lines) + '\n')
print('\nsaved: results/baselines_checkpoints.csv and results/baselines_summary.csv (overwritten), '
      'logs/baselines_fix_fixedtime.txt')
