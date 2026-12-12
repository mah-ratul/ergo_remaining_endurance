# ===== Step 18: N23, per-task curves of error, coverage and width (addendum version 1.7.19) =====
# Reads  Drive/fatigue_data/results/baselines_predictions_*.csv.gz, m_predictions_*.csv.gz, e5_predictions_*.csv.gz,
#        e3_curves.csv
# Writes Drive/fatigue_data/results/n23_task_curves.csv, n23_interval_score_spread.csv
# Log:   Drive/fatigue_data/logs/step18.txt

import os, sys, time, datetime, platform, contextlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
LOG_PATH = f'{BASE}/logs/step18.txt'

FRACS = [round(0.1 * k, 1) for k in range(1, 10)]
E3_METHODS = ['B0', 'B1', 'B2', 'B3', 'B4', 'M0', 'M']
METHODS = ['B0', 'B1', 'B2', 'B3', 'M0', 'M', 'B4', 'E5']
L1 = lambda r: np.log(np.maximum(r, 0.0) + 1.0)


class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x); st.flush()
    def flush(self):
        for st in self.s: st.flush()


def load(ds):
    b = pd.read_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz')
    m = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz')
    keep = ['subject', 'task', 't'] + [c for c in m.columns if c.startswith(('pt_', 'lo_', 'hi_'))]
    d = b.merge(m[keep], on=['subject', 'task', 't'], how='inner', validate='one_to_one')
    assert len(d) == len(b) == len(m), 'baseline and M predictions do not cover the same test steps'
    return d.sort_values(['subject', 'task', 't']).reset_index(drop=True)

def tkey(df):
    df = df.copy(); df['tk'] = np.round(df['t'].astype(float) * 1000).astype(np.int64); return df

def checkpoint_rows(d, f):
    rows = []
    for (s, k), g in d.groupby(['subject', 'task'], sort=True):
        T, tt = g['T_end'].iloc[0], g['t'].values
        i = int(np.argmin(np.abs(tt - f * T)))
        if abs(tt[i] - f * T) <= 1.0:
            rows.append(g.iloc[i])
    return pd.DataFrame(rows).reset_index(drop=True)

def metrics(cp, methods):
    """Subject-level MAE (s, log) and, as in E3, coverage and width averaged over checkpoint steps."""
    out = {}
    for m in methods:
        ae = np.abs(cp[f'pt_{m}'] - cp['remaining_s'])
        ale = np.abs(L1(cp[f'pt_{m}']) - L1(cp['remaining_s']))
        cov = ((cp['remaining_s'] >= cp[f'lo_{m}']) & (cp['remaining_s'] <= cp[f'hi_{m}'])).astype(float)
        wid = cp[f'hi_{m}'] - cp[f'lo_{m}']
        out[m] = dict(mae_s=float(ae.groupby(cp['subject']).mean().mean()),
                      mae_log=float(ale.groupby(cp['subject']).mean().mean()),
                      coverage=float(cov.mean()), width_s=float(wid.mean()))
    return out

def winkler(y, lo, hi, alpha=0.10):
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)


with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Step 18 run at', datetime.datetime.now().isoformat())
    print(f'Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__}')
    t0 = time.time()
    e3 = pd.read_csv(f'{BASE}/results/e3_curves.csv')
    rows, spread = [], []
    for ds in ['rotation', 'swifties', 'cerqueira']:
        d = load(ds)
        n0 = len(d)
        e5 = tkey(pd.read_csv(f'{BASE}/results/e5_predictions_{ds}.csv.gz'))[['subject', 'task', 'tk', 'pt_E5', 'lo_E5', 'hi_E5']]
        d = tkey(d).merge(e5, on=['subject', 'task', 'tk'], how='inner', validate='one_to_one')
        assert len(d) == n0, f'{ds}: E5 predictions do not cover the primary steps'
        # code check: pooled over tasks, the same code must reproduce E3
        dmax = 0.0
        for f in FRACS:
            cp = checkpoint_rows(d, f)
            res = metrics(cp, E3_METHODS)
            ref = e3[(e3.dataset == ds) & (np.isclose(e3.checkpoint, f))].set_index('method')
            for m in E3_METHODS:
                for k in ['mae_s', 'mae_log', 'coverage', 'width_s']:
                    dmax = max(dmax, abs(res[m][k] - float(ref.loc[m, k])))
        ok = dmax < 1e-9
        print(f'{ds}: code check (pooled over tasks against e3_curves.csv, 7 methods x 9 checkpoints x 4 measures): '
              f'largest difference {dmax:.2e} -> {"PASSED" if ok else "FAILED"}')
        assert ok, 'N23 code check failed; results not used'
        for f in FRACS:
            cp = checkpoint_rows(d, f)
            for k, g in cp.groupby('task', sort=True):
                res = metrics(g, METHODS)
                for m in METHODS:
                    rows.append(dict(dataset=ds, task=k, checkpoint=f, method=m, n_trials=len(g),
                                     n_subjects=g['subject'].nunique(), **res[m]))
        for m in METHODS:
            ws = pd.Series(winkler(d['remaining_s'].values, d[f'lo_{m}'].values, d[f'hi_{m}'].values)).groupby(d['subject'].values).mean()
            spread.append(dict(dataset=ds, method=m, n_subjects=len(ws), mean=ws.mean(), median=ws.median(),
                               q25=ws.quantile(0.25), q75=ws.quantile(0.75), min=ws.min(), max=ws.max()))
    tc = pd.DataFrame(rows); tc.to_csv(f'{BASE}/results/n23_task_curves.csv', index=False)
    sp = pd.DataFrame(spread); sp.to_csv(f'{BASE}/results/n23_interval_score_spread.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 3000, 'display.max_columns', 30):
        for meas, dig in [('mae_s', 1), ('coverage', 2), ('width_s', 1)]:
            print(f'\n=== per task: {meas} (rows: dataset, task, checkpoint; columns: methods) ===')
            print(tc.pivot_table(index=['dataset', 'task', 'checkpoint'], columns='method', values=meas)[METHODS]
                  .round(dig).to_string())
        print('\n=== number of trials per task and checkpoint ===')
        print(tc[tc.method == 'B1'].pivot_table(index=['dataset', 'task'], columns='checkpoint', values='n_trials').to_string())
        print('\n=== interval (Winkler) score over all steps, spread over subjects (s) ===')
        print(sp.round(1).to_string(index=False))
    print(f'\nTotal {(time.time() - t0) / 60:.1f} min')
    print('saved: results/n23_task_curves.csv, n23_interval_score_spread.csv')
print(f'\nSaved full output to {LOG_PATH}')
