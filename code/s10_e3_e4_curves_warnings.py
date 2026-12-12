# ===== Step 10: Exploratory analyses E3 (accuracy over the task) and E4 (calibrated early warning of exhaustion) =====
# Analysis Plan v1.7.4 addendum, E3 and E4 (written before this code was run on real data). Exploratory.
# Uses only the primary predictions of Steps 4 and 5; nothing is refitted.
# Reads  Drive/fatigue_data/results/baselines_predictions_{dataset}.csv.gz and m_predictions_{dataset}.csv.gz
# Writes Drive/fatigue_data/results/e3_curves.csv, e3_first_benefit.csv, e4_warning.csv, e4_tests.csv
# Log:   Drive/fatigue_data/logs/e3_e4.txt

import os, sys, json, datetime, platform, contextlib, warnings
import numpy as np, pandas as pd
import scipy
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
LOG_PATH = f'{BASE}/logs/e3_e4.txt'

SEED = 20261202
DATASETS = ['rotation', 'swifties', 'cerqueira']
E3_METHODS = ['B0', 'B1', 'B2', 'B3', 'B4', 'M0', 'M']
E4_METHODS = ['B1', 'B2', 'B3', 'B4', 'M0', 'M']
FRACS = [round(0.1 * k, 1) for k in range(1, 10)]
N_BOOT_E3 = 2000
THRESH = [15.0, 30.0]
MISSED_BELOW, PREMATURE_ABOVE = 5.0, 60.0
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

def checkpoint_rows(d, f):
    rows = []
    for (s, k), g in d.groupby(['subject', 'task'], sort=True):
        T, tt = g['T_end'].iloc[0], g['t'].values
        i = int(np.argmin(np.abs(tt - f * T)))
        if abs(tt[i] - f * T) <= 1.0:
            rows.append(g.iloc[i])
    return pd.DataFrame(rows).reset_index(drop=True)

def e3_checkpoint(cp, rng):
    """Subject-level MAE (s, log), coverage and width for every method, with hierarchical-bootstrap 95% CIs for MAE and
    for the MAE difference against B1 (same resamples for all methods)."""
    ae = np.column_stack([np.abs(cp[f'pt_{m}'] - cp['remaining_s']).values for m in E3_METHODS])
    ale = np.column_stack([np.abs(L1(cp[f'pt_{m}']) - L1(cp['remaining_s'])).values for m in E3_METHODS])
    cov = np.column_stack([((cp['remaining_s'] >= cp[f'lo_{m}']) & (cp['remaining_s'] <= cp[f'hi_{m}'])).values
                           for m in E3_METHODS]).astype(float)
    wid = np.column_stack([(cp[f'hi_{m}'] - cp[f'lo_{m}']).values for m in E3_METHODS])
    subj = cp['subject'].values
    groups = [np.flatnonzero(subj == s) for s in np.unique(subj)]
    smean = lambda X: np.array([X[g].mean(0) for g in groups])
    mae_s = smean(ae)
    b1 = E3_METHODS.index('B1')
    boot_mae, boot_diff = np.empty((N_BOOT_E3, len(E3_METHODS))), np.empty((N_BOOT_E3, len(E3_METHODS)))
    for i in range(N_BOOT_E3):
        sm = np.array([ae[g[rng.integers(0, len(g), len(g))]].mean(0) for g in (groups[j] for j in rng.integers(0, len(groups), len(groups)))])
        boot_mae[i] = sm.mean(0); boot_diff[i] = sm.mean(0) - sm[:, b1].mean()
    out = []
    for j, m in enumerate(E3_METHODS):
        out.append(dict(method=m, n_trials=len(cp), n_subjects=len(groups), mae_s=mae_s[:, j].mean(),
                        mae_lo=np.quantile(boot_mae[:, j], 0.025), mae_hi=np.quantile(boot_mae[:, j], 0.975),
                        mae_log=smean(ale)[:, j].mean(), coverage=cov[:, j].mean(), width_s=wid[:, j].mean(),
                        diff_vs_B1=mae_s[:, j].mean() - mae_s[:, b1].mean(),
                        diff_lo=np.quantile(boot_diff[:, j], 0.025), diff_hi=np.quantile(boot_diff[:, j], 0.975)))
    return out

def e4_trial(g, m, rule, W):
    """Warning time = first step at which the rule holds; lead = endurance minus warning time."""
    T = g['T_end'].iloc[0]
    x = g[f'pt_{m}'].values if rule == 'point' else g[f'lo_{m}'].values
    hit = np.flatnonzero(x <= W)
    if len(hit) == 0:
        return dict(lead=np.nan, cat='missed', T=T)
    lead = T - g['t'].values[hit[0]]
    cat = 'missed' if lead < MISSED_BELOW else ('premature' if lead > PREMATURE_ABOVE else 'timely')
    return dict(lead=lead, cat=cat, T=T)

curves, first_rows, warn_rows, test_rows = [], [], [], []
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('E3/E4 run at', datetime.datetime.now().isoformat())
    print('Settings:', json.dumps(dict(seed=SEED, n_boot_e3=N_BOOT_E3, thresholds_s=THRESH, missed_below_s=MISSED_BELOW,
                                       premature_above_s=PREMATURE_ABOVE)))
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '| scipy',
          scipy.__version__, '|', platform.platform())
    for ds_i, ds in enumerate(DATASETS):
        d = load(ds)
        print('\n' + '=' * 100 + f'\n{ds.upper()} | test steps {len(d)} | trials {d.groupby(["subject", "task"]).ngroups} | '
              f'subjects {d.subject.nunique()}\n' + '=' * 100)
        # ---------------- E3
        res = []
        for f_i, f in enumerate(FRACS):
            for r in e3_checkpoint(checkpoint_rows(d, f), np.random.default_rng([SEED, 14, ds_i, f_i])):
                res.append(dict(dataset=ds, checkpoint=f, **r))
        res = pd.DataFrame(res); curves.append(res)
        with pd.option_context('display.width', 250, 'display.max_columns', 20):
            print('\nE3  subject-level MAE of remaining time (s) by elapsed fraction:')
            print(res.pivot(index='method', columns='checkpoint', values='mae_s').loc[E3_METHODS].round(1).to_string())
            print('\nE3  coverage of 90% intervals:')
            print(res.pivot(index='method', columns='checkpoint', values='coverage').loc[E3_METHODS].round(2).to_string())
        print('\nE3  first checkpoint at which the 95% CI of the MAE difference against B1 lies entirely below zero:')
        for m in E3_METHODS:
            if m == 'B1':
                continue
            r = res[(res.method == m) & (res.diff_hi < 0)]
            fb = float(r.checkpoint.min()) if len(r) else np.nan
            all_b = sorted(r.checkpoint.tolist())
            first_rows.append(dict(dataset=ds, method=m, first_benefit=fb, benefit_checkpoints=json.dumps(all_b)))
            print(f'    {m:3s}: ' + (f'{fb:.0%} (all checkpoints with a benefit: {", ".join(f"{x:.0%}" for x in all_b)})'
                                     if len(r) else 'none'))
        # ---------------- E4
        trials = list(d.groupby(['subject', 'task'], sort=True))
        print('\nE4  early warning (share of trials: timely 5 to 60 s before exhaustion | premature > 60 s | missed < 5 s or none)')
        for rule in ['point', 'conservative']:
            for W in THRESH:
                per = {}
                for m in E4_METHODS:
                    tr = pd.DataFrame([dict(subject=k[0], **e4_trial(g, m, rule, W)) for k, g in trials])
                    per[m] = tr
                    subj_share = tr.assign(t=(tr.cat == 'timely').astype(float)).groupby('subject')['t'].mean()
                    warn_rows.append(dict(dataset=ds, rule=rule, threshold_s=W, method=m, n_trials=len(tr),
                                          timely=(tr.cat == 'timely').mean(), premature=(tr.cat == 'premature').mean(),
                                          missed=(tr.cat == 'missed').mean(), timely_subject_mean=subj_share.mean(),
                                          median_lead_s=tr.lead.median(), median_lead_frac=(tr.lead / tr['T']).median()))
                print(f'  rule {rule}, threshold {W:.0f} s:')
                for m in E4_METHODS:
                    w = warn_rows[-len(E4_METHODS) + E4_METHODS.index(m)]
                    line = (f"    {m:3s}  timely {w['timely']:.2f} | premature {w['premature']:.2f} | missed {w['missed']:.2f} | "
                            f"median lead {w['median_lead_s']:.1f} s ({w['median_lead_frac']:.0%} of endurance)")
                    if m != 'B1':
                        a = per[m].assign(x=(per[m].cat == 'timely').astype(float)).groupby('subject')['x'].mean()
                        b = per['B1'].assign(x=(per['B1'].cat == 'timely').astype(float)).groupby('subject')['x'].mean()
                        dif = (a - b).values; nz = dif[dif != 0]
                        p = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
                        test_rows.append(dict(dataset=ds, rule=rule, threshold_s=W, method=m, timely_minus_B1=float(dif.mean()),
                                              subjects_better=int((dif > 0).sum()), subjects_worse=int((dif < 0).sum()), p=p))
                        line += f" | timely vs B1 {dif.mean():+.2f} (better in {int((dif > 0).sum())}, worse in {int((dif < 0).sum())}), p = {p:.4f}"
                    print(line)
    pd.concat(curves).to_csv(f'{BASE}/results/e3_curves.csv', index=False)
    pd.DataFrame(first_rows).to_csv(f'{BASE}/results/e3_first_benefit.csv', index=False)
    pd.DataFrame(warn_rows).to_csv(f'{BASE}/results/e4_warning.csv', index=False)
    pd.DataFrame(test_rows).to_csv(f'{BASE}/results/e4_tests.csv', index=False)
    print('\nsaved: results/e3_curves.csv, e3_first_benefit.csv, e4_warning.csv, e4_tests.csv')
print(f'\nSaved full output to {LOG_PATH}')
