# ===== Step 8: Exploratory analysis E2: does early EMG carry information about a person's endurance? =====
# Analysis Plan v1.7.1 addendum, E2 (written before this code was run on real data). Exploratory.
# Reads  Drive/fatigue_data/features/{dataset}_windows.csv.gz, results/baselines_predictions_{dataset}.csv.gz
# Writes Drive/fatigue_data/results/e2_feature_correlations.csv, e2_ridge.csv, e2_trial_slopes.csv.gz
# Log:   Drive/fatigue_data/logs/e2_mechanism.txt

import os, sys, json, datetime, platform, contextlib, warnings
import numpy as np, pandas as pd
import scipy
from scipy.stats import spearmanr
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
LOG_PATH = f'{BASE}/logs/e2_mechanism.txt'

SEED = 20261202
DATASETS = ['rotation', 'swifties', 'cerqueira']
FEATS = ['mnf', 'log_fi', 'log_rel_rms']                 # E2: mean frequency, log FInsm5, log relative RMS
WINDOWS = {'first20s': None, 'first30pct': 0.3}          # (a) first 20 s, real-time; (b) first 30%, retrospective bound
MIN_T_FOR_20S = 25.0
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
N_BOOT_R2, N_BOOT_RHO = 10000, 2000
MIN_POINTS = 5
REPORT = {'rotation': ('borg', 't_borg'), 'swifties': ('borg', 't_borg')}   # comparison: self-report slope

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x); st.flush()
    def flush(self):
        for st in self.s: st.flush()

def slope(t, y, min_points=MIN_POINTS):
    m = ~np.isnan(y)
    if m.sum() < min_points:
        return np.nan
    t, y = t[m], y[m]
    tc = t - t.mean()
    den = (tc ** 2).sum()
    return float((tc * (y - y.mean())).sum() / den) if den > 0 else np.nan

def trial_table(ds):
    """One row per EMG-evaluable trial: endurance deviation from B2's out-of-subject prediction, and slopes."""
    w = pd.read_csv(f'{BASE}/features/{ds}_windows.csv.gz')
    w = w[w['emg_evaluable'].astype(bool)].sort_values(['subject', 'task', 't'])
    for c in [c for c in w.columns if c.endswith('__rel_rms')]:
        w[c.replace('__rel_rms', '__log_rel_rms')] = np.log(np.clip(w[c].astype(float), 1e-3, None))
    muscles = sorted({c.split('__')[0] for c in w.columns if c.endswith('__mnf')})
    cols = [f'{m}__{f}' for m in muscles for f in FEATS]
    b = pd.read_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz').sort_values(['subject', 'task', 't'])
    first = b.groupby(['subject', 'task'], sort=True).first().reset_index()
    first['dev'] = np.log(first['T_end']) - np.log(first['pt_B2'] + first['t'])
    rows = []
    for (s, k), g in w.groupby(['subject', 'task'], sort=True):
        T = float(g['T_end'].iloc[0]); tt = g['t'].values.astype(float)
        r = dict(subject=s, task=k, T_end=T)
        for wn, frac in WINDOWS.items():
            end = 20.0 if frac is None else frac * T
            ok = (frac is not None) or (T >= MIN_T_FOR_20S)
            sel = tt <= end
            for c in cols:
                r[f'{wn}|{c}'] = slope(tt[sel], g[c].values[sel].astype(float)) if ok else np.nan
            if ds in REPORT:
                v, tr = REPORT[ds]
                rep = g.loc[sel, [tr, v]].dropna().drop_duplicates(subset=[tr])
                rep = rep[rep[tr] <= end]
                r[f'{wn}|report'] = slope(rep[tr].values.astype(float), rep[v].values.astype(float), 2) \
                    if ok else np.nan                                  # at least two reports in the window
        rows.append(r)
    out = pd.DataFrame(rows).merge(first[['subject', 'task', 'dev']], on=['subject', 'task'], how='inner')
    return out, cols

def ridge_fit(X, y, alpha):
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.nan_to_num((X - mu) / sd)                      # missing slopes -> training mean
    ym = y.mean()
    beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return mu, sd, beta, ym

def ridge_pred(model, X):
    mu, sd, beta, ym = model
    return ym + np.nan_to_num((X - mu) / sd) @ beta

def loso_ridge(df, xcols):
    """Outer leave-one-subject-out; penalty chosen by inner leave-one-subject-out on the training subjects.
    Returns out-of-fold predictions, the training-mean predictions (reference) and the chosen penalties."""
    subj = df['subject'].values; X = df[xcols].values.astype(float); y = df['dev'].values.astype(float)
    pred, ref, chosen = np.empty(len(y)), np.empty(len(y)), []
    for s in np.unique(subj):
        te, tr = subj == s, subj != s
        inner = np.unique(subj[tr]); sse = []
        for a in ALPHAS:
            e = 0.0
            for h in inner:
                itr, ite = tr & (subj != h), subj == h
                e += ((y[ite] - ridge_pred(ridge_fit(X[itr], y[itr], a), X[ite])) ** 2).sum()
            sse.append(e)
        a = ALPHAS[int(np.argmin(sse))]; chosen.append(a)
        pred[te] = ridge_pred(ridge_fit(X[tr], y[tr], a), X[te])
        ref[te] = y[tr].mean()
    return pred, ref, chosen

def r2_with_ci(df, pred, ref, rng):
    y = df['dev'].values; subj = df['subject'].values
    r2 = 1.0 - ((y - pred) ** 2).sum() / ((y - ref) ** 2).sum()
    groups = [np.flatnonzero(subj == s) for s in np.unique(subj)]
    boot = np.empty(N_BOOT_R2)
    for i in range(N_BOOT_R2):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        boot[i] = 1.0 - ((y[idx] - pred[idx]) ** 2).sum() / ((y[idx] - ref[idx]) ** 2).sum()
    return float(r2), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

def rho_with_ci(df, col, rng):
    d = df[['subject', col, 'dev']].dropna()
    if len(d) < 10:
        return np.nan, np.nan, np.nan, len(d)
    rho = spearmanr(d[col], d['dev'])[0]
    groups = [g.index.values for _, g in d.groupby('subject')]
    boot = np.empty(N_BOOT_RHO)
    for i in range(N_BOOT_RHO):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        boot[i] = spearmanr(d.loc[idx, col], d.loc[idx, 'dev'])[0]
    return float(rho), float(np.nanquantile(boot, 0.025)), float(np.nanquantile(boot, 0.975)), len(d)

corr_rows, ridge_rows, slopes_all = [], [], []
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('E2 run at', datetime.datetime.now().isoformat())
    print('Settings:', json.dumps(dict(seed=SEED, feats=FEATS, windows=WINDOWS, min_T_20s=MIN_T_FOR_20S, alphas=ALPHAS,
                                       n_boot_r2=N_BOOT_R2, n_boot_rho=N_BOOT_RHO, min_points=MIN_POINTS)))
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '| scipy',
          scipy.__version__, '|', platform.platform())
    print('Outcome: log endurance minus log of B2\'s out-of-subject prediction (personal deviation from the population '
          'model given task and load). Predictors: slope against time of each EMG feature per muscle.')
    for ds_i, ds in enumerate(DATASETS):
        tab, cols = trial_table(ds)
        slopes_all.append(tab.assign(dataset=ds))
        print('\n' + '=' * 100 + f'\n{ds.upper()} | trials {len(tab)} | subjects {tab.subject.nunique()} | '
              f'SD of personal deviation {tab.dev.std():.3f} (log scale)\n' + '=' * 100)
        for w_i, wn in enumerate(WINDOWS):
            xc = [f'{wn}|{c}' for c in cols]
            d = tab.dropna(subset=['dev'])
            d = d[d[xc].notna().any(axis=1)].reset_index(drop=True)
            pred, ref, chosen = loso_ridge(d, xc)
            r2, lo, hi = r2_with_ci(d, pred, ref, np.random.default_rng([SEED, 9, ds_i, w_i]))
            ridge_rows.append(dict(dataset=ds, window=wn, predictors='EMG', n_trials=len(d), n_subjects=d.subject.nunique(),
                                   r2_out_of_subject=r2, ci_lo=lo, ci_hi=hi,
                                   penalty_counts=json.dumps(pd.Series(chosen).value_counts().to_dict())))
            verdict = 'little information (R2 < 0.05)' if r2 < 0.05 else 'some information'
            print(f'\n  Window {wn}: trials {len(d)} | out-of-subject R2 from all EMG slopes {r2:+.3f} '
                  f'(95% CI {lo:+.3f} to {hi:+.3f}) -> {verdict}')
            print(f'    penalties chosen: {pd.Series(chosen).value_counts().to_dict()}')
            res = []
            for c_i, c in enumerate(xc):
                rho, rlo, rhi, n = rho_with_ci(d, c, np.random.default_rng([SEED, 10, ds_i, w_i, c_i]))
                res.append(dict(dataset=ds, window=wn, feature=c.split('|')[1], rho=rho, ci_lo=rlo, ci_hi=rhi, n_trials=n))
            res = pd.DataFrame(res); corr_rows.append(res)
            excl = res[(res.ci_lo > 0) | (res.ci_hi < 0)]
            print(f'    single slopes with a 95% CI excluding zero: {len(excl)} of {len(res)}')
            top = res.reindex(res.rho.abs().sort_values(ascending=False).index).head(5)
            for _, r in top.iterrows():
                print(f'      {r.feature:32s} rho {r.rho:+.3f} (95% CI {r.ci_lo:+.3f} to {r.ci_hi:+.3f}), n = {r.n_trials}')
            if ds in REPORT:
                c = f'{wn}|report'
                dr = tab.dropna(subset=['dev', c]).reset_index(drop=True)
                rho, rlo, rhi, n = rho_with_ci(dr, c, np.random.default_rng([SEED, 11, ds_i, w_i]))
                corr_rows.append(pd.DataFrame([dict(dataset=ds, window=wn, feature='self_report_slope', rho=rho,
                                                    ci_lo=rlo, ci_hi=rhi, n_trials=n)]))
                if len(dr) >= 20:
                    p2, r2f, ch2 = loso_ridge(dr, [c])
                    r2b, lob, hib = r2_with_ci(dr, p2, r2f, np.random.default_rng([SEED, 12, ds_i, w_i]))
                else:
                    r2b = lob = hib = np.nan
                ridge_rows.append(dict(dataset=ds, window=wn, predictors='self-report', n_trials=len(dr),
                                       n_subjects=dr.subject.nunique(), r2_out_of_subject=r2b, ci_lo=lob, ci_hi=hib))
                print(f'    comparison, self-report slope: rho {rho:+.3f} (95% CI {rlo:+.3f} to {rhi:+.3f}), n = {n} | '
                      f'out-of-subject R2 {r2b:+.3f} (95% CI {lob:+.3f} to {hib:+.3f})')
    pd.concat(corr_rows, ignore_index=True).to_csv(f'{BASE}/results/e2_feature_correlations.csv', index=False)
    pd.DataFrame(ridge_rows).to_csv(f'{BASE}/results/e2_ridge.csv', index=False)
    pd.concat(slopes_all, ignore_index=True).to_csv(f'{BASE}/results/e2_trial_slopes.csv.gz', index=False, compression='gzip')
    print('\nsaved: results/e2_feature_correlations.csv, e2_ridge.csv, e2_trial_slopes.csv.gz')
print(f'\nSaved full output to {LOG_PATH}')
