# ===== Step 4: Baselines B0 to B3, leave-one-subject-out, with split-conformal intervals =====
# Analysis Plan v1.3, Sections 6 to 9, notes N1 to N7, deviations D3 and D4.
# Reads  Drive/fatigue_data/features/{dataset}_trials.csv and {dataset}_windows.csv.gz
# Writes Drive/fatigue_data/results/baselines_predictions_{dataset}.csv.gz  (every test step, every method)
#        Drive/fatigue_data/results/baselines_checkpoints.csv              (every test trial x checkpoint x method)
#        Drive/fatigue_data/results/baselines_summary.csv                  (subject-level summary)
# Log:   Drive/fatigue_data/logs/baselines.txt

import os, re, sys, json, datetime, platform, contextlib, traceback, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
for sub in ['results', 'logs']:
    os.makedirs(f'{BASE}/{sub}', exist_ok=True)
LOG_PATH = f'{BASE}/logs/baselines.txt'

SEED = 20261202
ALPHA = 0.10                       # 90% intervals
FIT_SHARE = 0.70                   # N6 / plan Section 6
N_BINS, MIN_BIN = 10, 30           # N6
SPREAD_FLOOR = 0.05                # N6
FRACS = [round(0.1 * k, 1) for k in range(1, 10)]
FIXED_T = [10, 20, 30, 60]
DATASETS = {
    'rotation':  dict(intensity='intensity_mid',    types=['direction']),
    'swifties':  dict(intensity='intensity_actual', types=['joint', 'mode']),
    'cerqueira': dict(intensity=None,               types=['task']),
}
B3_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                 l2_regularization=1.0, random_state=SEED)
FEAT_RE = re.compile(r'__(rel_rms|mnf|mdf|log_fi)$')

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x)
    def flush(self):
        for st in self.s: st.flush()

L1 = lambda r: np.log(np.maximum(r, 0.0) + 1.0)           # log(R + 1 s), N6

# ---------------------------------------------------------------- sensor-free models (fit on trial endpoints)
def fit_B0(tr):
    return tr.groupby('cond')['T_end'].median().to_dict(), float(tr['T_end'].median())

def pred_B0(model, cond, t):
    med, pooled = model
    m = np.array([med.get(c, pooled) for c in cond])
    return np.maximum(m - t, 0.0), np.ones_like(t, dtype=float)

def fit_B1(tr):
    by = {c: np.sort(g['T_end'].values) for c, g in tr.groupby('cond')}
    return by, np.sort(tr['T_end'].values)

def pred_B1(model, cond, t):
    by, pooled = model
    cache, point, spread = {}, np.empty(len(t)), np.empty(len(t))
    for i, (c, ti) in enumerate(zip(cond, t)):
        key = (c, ti)
        if key not in cache:
            T = by.get(c, pooled)
            res = T[T > ti] - ti
            if len(res) < 3:                                  # N3 fallback
                res = pooled[pooled > ti] - ti
            # D4: B1 is scored unscaled; its empirical spread from the few trials still
            # running late in a task is unstable, so only the conditional median is used.
            cache[key] = (float(np.median(res)) if len(res) else 0.0, 1.0)
        point[i], spread[i] = cache[key]
    return point, spread

def b2_design(df, cfg, levels):
    X = [np.ones(len(df))]
    if cfg['intensity']:
        X.append(np.log(df[cfg['intensity']].astype(float).values))
    for col in cfg['types']:
        for lv in levels[col][1:]:                            # dummy coding, first level as reference
            X.append((df[col].astype(str).values == lv).astype(float))
    return np.column_stack(X)

def fit_B2(tr, cfg):
    levels = {col: sorted(tr[col].astype(str).unique()) for col in cfg['types']}
    X = b2_design(tr, cfg, levels)
    y = np.log(tr['T_end'].values)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma = float(np.sqrt(np.sum(resid ** 2) / max(len(y) - X.shape[1], 1)))
    return dict(beta=beta, sigma=sigma, levels=levels, n=len(y))

def b2_cond_quantile(mu, sigma, t, p):
    """Quantile p of T given T > t, T ~ LogNormal(mu, sigma)."""
    logt = np.log(np.maximum(t, 1e-9))
    S = norm.sf((logt - mu) / sigma)
    S = np.maximum(S, 1e-12)
    z = norm.isf((1 - p) * S)
    return np.exp(mu + sigma * z)

def pred_B2(model, rows, cfg, t):
    mu = b2_design(rows, cfg, model['levels']) @ model['beta']
    s = model['sigma']
    q25, q50, q75 = (b2_cond_quantile(mu, s, t, p) for p in (0.25, 0.5, 0.75))
    point = np.maximum(q50 - t, 0.0)
    spread = np.maximum(L1(q75 - t) - L1(q25 - t), SPREAD_FLOOR)
    return point, spread

# ---------------------------------------------------------------- EMG regression
def b3_matrix(w, cfg, feat_cols, type_levels):
    X = w[feat_cols].copy()
    run = w.groupby(['subject', 'task'], sort=False)[feat_cols].transform(lambda s: s.expanding().mean())
    run.columns = [c + '__runmean' for c in feat_cols]
    X = pd.concat([X, run], axis=1)
    X['t'] = w['t'].values
    X['log_t'] = np.log(w['t'].values)
    if cfg['intensity']:
        X['intensity'] = w[cfg['intensity']].astype(float).values
    for col in cfg['types']:
        for lv in type_levels[col]:
            X[f'type__{col}__{lv}'] = (w[col].astype(str).values == lv).astype(float)
    return X

# ---------------------------------------------------------------- conformal (split, Mondrian on predicted progress, D3)
def progress_bin(t, point):
    prog = t / (t + np.maximum(point, 0.0))
    return np.minimum((prog * N_BINS).astype(int), N_BINS - 1)

def conformal_quantiles(t_cal, y_cal, p_cal, s_cal):
    scores = np.abs(L1(p_cal) - L1(y_cal)) / s_cal
    def q(sc):
        n = len(sc)
        k = int(np.ceil((n + 1) * (1 - ALPHA)))
        return np.inf if k > n else np.sort(sc)[k - 1]
    pooled = q(scores)
    bins = progress_bin(t_cal, p_cal)
    out = {}
    for b in range(N_BINS):
        sc = scores[bins == b]
        out[b] = q(sc) if len(sc) >= MIN_BIN else pooled
    return out, pooled

def intervals(t, point, spread, qs):
    qb = np.array([qs[b] for b in progress_bin(t, point)])
    lo = np.maximum(np.exp(L1(point) - qb * spread) - 1.0, 0.0)
    hi = np.exp(L1(point) + qb * spread) - 1.0
    return lo, hi

# ---------------------------------------------------------------- evaluation helpers
def checkpoints(pred):
    # N7: nearest step within 1 s of each elapsed fraction; nearest step within 0.5 s of each fixed time
    # (Cerqueira steps are 0.99979 s, so exact matching on fixed times would find none).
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
            ae = np.abs(g[f'pt_{m}'] - g['y'])
            ale = np.abs(L1(g[f'pt_{m}']) - L1(g['y']))
            cov = (g['y'] >= g[f'lo_{m}']) & (g['y'] <= g[f'hi_{m}'])
            width = g[f'hi_{m}'] - g[f'lo_{m}']
            wink = width + (2 / ALPHA) * np.maximum(g[f'lo_{m}'] - g['y'], 0) + \
                   (2 / ALPHA) * np.maximum(g['y'] - g[f'hi_{m}'], 0)
            d = pd.DataFrame({'subject': g['subject'], 'ae': ae, 'ale': ale, 'cov': cov, 'w': width, 'wk': wink})
            subj = d.groupby('subject').mean()
            out.append(dict(checkpoint=ck, method=m, n_trials=len(g), n_subjects=len(subj),
                            MAE_s_subject_mean=subj['ae'].mean(), MAE_s_subject_median=subj['ae'].median(),
                            MAE_log_subject_mean=subj['ale'].mean(), coverage_pooled=d['cov'].mean(),
                            coverage_subject_min=subj['cov'].min(), width_mean_s=d['w'].mean(),
                            winkler_mean=d['wk'].mean()))
    return pd.DataFrame(out)

# ---------------------------------------------------------------- main
METHODS = ['B0', 'B1', 'B2', 'B3']
REPORTED = METHODS + ['B2u']          # B2u: B2 point prediction with unscaled conformal scores
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Baselines run at', datetime.datetime.now().isoformat())
    print('Settings:', json.dumps(dict(seed=SEED, alpha=ALPHA, fit_share=FIT_SHARE, n_bins=N_BINS, min_bin=MIN_BIN,
                                       spread_floor=SPREAD_FLOOR, b3=B3_PARAMS)))
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__,
          '| scikit-learn', sklearn.__version__, '|', platform.platform())
    all_cp, all_sum = [], []
    for ds, cfg in DATASETS.items():
        try:
            print('\n' + '=' * 100 + f'\n{ds.upper()}\n' + '=' * 100)
            trials = pd.read_csv(f'{BASE}/features/{ds}_trials.csv')
            win = pd.read_csv(f'{BASE}/features/{ds}_windows.csv.gz')
            trials['cond'] = trials['task'].astype(str)
            win['cond'] = win['task'].astype(str)
            for col in cfg['types']:
                if col not in win.columns:
                    win = win.merge(trials[['subject', 'task', col]], on=['subject', 'task'], how='left')
            feat_cols = sorted(c for c in win.columns if FEAT_RE.search(c))
            type_levels = {col: sorted(trials[col].astype(str).unique()) for col in cfg['types']}
            endpoint_pool = trials[~trials['excluded_entirely'].astype(bool)].copy()               # N1
            win_ev = win[win['emg_evaluable'].astype(bool)].copy()
            Xall = b3_matrix(win_ev, cfg, feat_cols, type_levels)
            print(f'  trials {len(trials)} | endpoint pool {len(endpoint_pool)} | EMG-evaluable windows {len(win_ev)} '
                  f'| EMG features {len(feat_cols)} | B3 inputs {Xall.shape[1]}')
            subjects = sorted(win_ev['subject'].unique())
            preds = []
            for k, s_test in enumerate(subjects):
                train_subj = np.array(sorted(set(endpoint_pool['subject'].unique()) - {s_test}))
                rng = np.random.default_rng([SEED, k])
                perm = rng.permutation(train_subj)
                n_fit = int(round(FIT_SHARE * len(perm)))
                fit_s, cal_s = set(perm[:n_fit]), set(perm[n_fit:])
                assert s_test not in fit_s and s_test not in cal_s and not (fit_s & cal_s)

                tr_fit = endpoint_pool[endpoint_pool['subject'].isin(fit_s)]
                m_cal = win_ev['subject'].isin(cal_s).values
                m_tst = (win_ev['subject'] == s_test).values
                m_fit = win_ev['subject'].isin(fit_s).values
                fold_pred = win_ev.loc[m_tst, ['subject', 'task', 't', 'T_end', 'remaining_s', 'elapsed_frac']].copy()
                fold_pred['fold'] = k

                models = {'B0': fit_B0(tr_fit), 'B1': fit_B1(tr_fit), 'B2': fit_B2(tr_fit, cfg)}
                b3 = HistGradientBoostingRegressor(**B3_PARAMS).fit(Xall[m_fit], L1(win_ev['remaining_s'].values[m_fit]))

                def predict(method, mask):
                    w = win_ev[mask]; t = w['t'].values.astype(float)
                    if method == 'B0': return pred_B0(models['B0'], w['cond'].values, t)
                    if method == 'B1': return pred_B1(models['B1'], w['cond'].values, t)
                    if method == 'B2': return pred_B2(models['B2'], w, cfg, t)
                    p = np.maximum(np.exp(b3.predict(Xall[mask])) - 1.0, 0.0)
                    return p, np.ones_like(p)

                for mth in METHODS:
                    pc, sc = predict(mth, m_cal)
                    pt, st = predict(mth, m_tst)
                    variants = [(mth, sc, st)] + ([('B2u', np.ones_like(sc), np.ones_like(st))] if mth == 'B2' else [])
                    for name, sc_v, st_v in variants:
                        qs, _ = conformal_quantiles(win_ev['t'].values[m_cal], win_ev['remaining_s'].values[m_cal], pc, sc_v)
                        lo, hi = intervals(win_ev['t'].values[m_tst].astype(float), pt, st_v, qs)
                        fold_pred[f'pt_{name}'], fold_pred[f'lo_{name}'], fold_pred[f'hi_{name}'] = pt, lo, hi
                preds.append(fold_pred)
                if (k + 1) % 5 == 0 or k + 1 == len(subjects):
                    print(f'  fold {k + 1}/{len(subjects)} done')
            pred = pd.concat(preds, ignore_index=True)
            pred.to_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz', index=False, compression='gzip')
            cp = checkpoints(pred); cp.insert(0, 'dataset', ds)
            sm = summarise(cp, REPORTED); sm.insert(0, 'dataset', ds)
            all_cp.append(cp); all_sum.append(sm)

            print(f'\n  Test subjects {len(subjects)} | test steps {len(pred)} | trials {pred.groupby(["subject","task"]).ngroups}')
            show = sm[sm.checkpoint.isin(['frac_0.1', 'frac_0.3', 'frac_0.5', 'frac_0.7', 'frac_0.9'])]
            with pd.option_context('display.width', 250, 'display.max_columns', 20):
                print('\n  Subject-level MAE of remaining time (s), mean over subjects:')
                print(show.pivot(index='method', columns='checkpoint', values='MAE_s_subject_mean').round(1).to_string())
                print('\n  Coverage of 90% intervals (pooled over test trials):')
                print(show.pivot(index='method', columns='checkpoint', values='coverage_pooled').round(3).to_string())
                print('\n  Mean interval width (s):')
                print(show.pivot(index='method', columns='checkpoint', values='width_mean_s').round(1).to_string())
                print('\n  Fixed-time checkpoints, subject-level MAE (s):')
                fx = sm[sm.checkpoint.str.startswith('time_')]
                print(fx.pivot(index='method', columns='checkpoint', values='MAE_s_subject_mean').round(1).to_string())
            r30 = sm[(sm.checkpoint == 'frac_0.3') & sm.method.isin(['B0', 'B1', 'B2'])].sort_values('MAE_s_subject_mean')
            print(f'\n  Best sensor-free baseline at 30% (for H1): {r30.iloc[0].method} '
                  f'(subject-level MAE {r30.iloc[0].MAE_s_subject_mean:.1f} s)')
            print(f'  Overall pooled coverage across all test steps: ' +
                  ', '.join(f'{m} {((pred.remaining_s >= pred[f"lo_{m}"]) & (pred.remaining_s <= pred[f"hi_{m}"])).mean():.3f}'
                            for m in REPORTED))
        except Exception:
            traceback.print_exc(file=sys.stdout)

    if all_cp:
        pd.concat(all_cp).to_csv(f'{BASE}/results/baselines_checkpoints.csv', index=False)
        pd.concat(all_sum).to_csv(f'{BASE}/results/baselines_summary.csv', index=False)
        print('\nsaved: results/baselines_checkpoints.csv, results/baselines_summary.csv, '
              'results/baselines_predictions_{dataset}.csv.gz')

print(f'\nSaved full output to {LOG_PATH}')
