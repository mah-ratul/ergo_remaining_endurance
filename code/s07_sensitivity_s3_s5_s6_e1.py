# ===== Step 7: Sensitivity analyses S3, S5, S6, a reproduction check, and exploratory check E1 (H4) =====
# Analysis Plan v1.7 (addendum), N13 and E1 (written before this code was run on real data).
# Methods are NOT re-tuned: each Rotation fold uses the setting it selected in the primary run (Step 5); SWIFTIES and
# Cerqueira use the global setting. Folds, seeds and code are those of Steps 4 and 5.
# Reads  Drive/fatigue_data/features/*, results/baselines_predictions_*.csv.gz, results/m_predictions_*.csv.gz
# Writes Drive/fatigue_data/results/sens_predictions_{analysis}_{dataset}.csv.gz, sensitivity_tests.csv, e1_h4_check.csv
# Log:   Drive/fatigue_data/logs/sensitivity.txt

import os, re, sys, json, time, datetime, platform, contextlib, traceback, warnings
import numpy as np, pandas as pd
import scipy
from scipy.stats import norm, wilcoxon, spearmanr, rankdata
from joblib import Parallel, delayed
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
LOG_PATH = f'{BASE}/logs/sensitivity.txt'
PARTS = f'{BASE}/results/sens_parts'
os.makedirs(PARTS, exist_ok=True)
N_JOBS = os.cpu_count() or 1

SEED = 20261202
ALPHA, FIT_SHARE, N_BINS, MIN_BIN, SPREAD_FLOOR = 0.10, 0.70, 10, 30, 0.05
FRACS = [round(0.1 * k, 1) for k in range(1, 10)]
P, ESS_MIN, MH_STEPS = 2000, 1000, 2
TUNE_FRACS = [0.2, 0.3, 0.4]
FEATSETS = {'spec': ['mnf', 'log_fi'], 'spec_amp': ['mnf', 'log_fi', 'log_rel_rms'],
            'all': ['mnf', 'mdf', 'log_fi', 'log_rel_rms']}
DATASETS = {
    'rotation':  dict(intensity='intensity_mid', i_halfwidth=5.0, types=['direction'], obs_group=['direction'],
                      rep_val='borg', rep_time='t_borg', rep_event='new_time'),
    'swifties':  dict(intensity='intensity_actual', i_halfwidth=0.0, types=['joint', 'mode'], obs_group=['joint', 'mode'],
                      rep_val='borg', rep_time='t_borg', rep_event='new_time'),
    'cerqueira': dict(intensity=None, i_halfwidth=0.0, types=['task'], obs_group=['agonist'],
                      rep_val='level', rep_time='t_lab', rep_event='value_change'),
}
DS_INDEX = {ds: i for i, ds in enumerate(DATASETS)}          # as in Step 5, so random numbers match
METHODS = ['M', 'B4', 'M0']
N_BOOT, COV_TARGET, SUBJ_COV, CK, COMPARATOR = 10000, 0.88, 0.80, 'frac_0.3', 'B1'
S5_STEP = {'rotation': ('__rms_mV', 0.001), 'swifties': ('__rms', 0.0001)}   # rounding step of the stored EMG
ANALYSES = [                                     # (name, dataset, description)
    ('R0', 'rotation', 'reproduction of the primary run (must match Step 5 and Step 4 exactly)'),
    ('S3', 'rotation', 'Rule A trials added, evaluated up to the end of their EMG'),
    ('S3', 'swifties', 'Rule A trials added, evaluated up to the end of their EMG'),
    ('S3', 'cerqueira', 'Rule A trials added (including S1), evaluated up to the end of their EMG'),
    ('S5', 'rotation', 'spectral features missing where the muscle RMS is below 3 rounding steps'),
    ('S5', 'swifties', 'spectral features missing where the muscle RMS is below 3 rounding steps'),
    ('S6lo', 'rotation', 'intensity at the lower bound of each load range (30, 40, 50%), no intensity uncertainty'),
    ('S6hi', 'rotation', 'intensity at the upper bound of each load range (40, 50, 60%), no intensity uncertainty'),
]
STAMP = json.dumps(dict(version='S-v1.7', seed=SEED, P=P, ess=ESS_MIN, mh=MH_STEPS, ds=DATASETS))

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x); st.flush()
    def flush(self):
        for st in self.s: st.flush()

L1 = lambda r: np.log(np.maximum(r, 0.0) + 1.0)

# ================================================================ three-compartment model (N8)
def T_from_F(F, I, R, T_cap):
    """Endurance time of the Xia and Frey Law model at constant target load I (% MVC): the time at which residual
    capacity (100 - MF) falls to I, with MA held at I. Infinite (sub-threshold) or longer cases are capped."""
    arg = 1.0 - R * (100.0 - I) / (F * I)
    with np.errstate(invalid='ignore', divide='ignore'):
        T = np.where(arg > 0, -np.log(np.where(arg > 0, arg, 1.0)) / R, np.inf)
    return np.minimum(T, T_cap)

def F_from_T(T, I, R):
    return R * (100.0 - I) / (I * (1.0 - np.exp(-R * T)))

def progress(t, T, R):
    """Fatigue progress MF(t) / MF(T) under the model; 0 at the start, 1 at exhaustion."""
    return (1.0 - np.exp(-R * t)) / (1.0 - np.exp(-R * T))

def type_design(rows_types, levels):
    cols = []
    for col, lv in levels.items():
        vals = np.asarray(rows_types[col]).astype(str)
        for l in lv[1:]:
            cols.append((vals == l).astype(float))
    return cols

class Prior:
    """Log-normal prior for the person's fatigue rate F given intensity and task type (Rotation, SWIFTIES), or for
    endurance T given task type when intensity is unknown (Cerqueira). Fitted on training endpoints (N1)."""
    def __init__(self, tr, cfg, R):
        self.R, self.icol, self.hw = R, cfg['intensity'], cfg['i_halfwidth']
        self.levels = {c: sorted(tr[c].astype(str).unique()) for c in cfg['types']}
        T = tr['T_end'].values.astype(float)
        self.T_cap = 5.0 * T.max()
        if self.icol:
            I = tr[self.icol].values.astype(float)
            y = np.log(F_from_T(T, I, R))
            X = np.column_stack([np.ones(len(tr)), np.log(I)] + type_design(tr, self.levels))
        else:
            y = np.log(T)
            X = np.column_stack([np.ones(len(tr))] + type_design(tr, self.levels))
        self.beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ self.beta
        self.sigma = float(np.sqrt(np.sum(res ** 2) / max(len(y) - X.shape[1], 1)))

    def for_trial(self, row):
        return TrialPrior(self, row)

class TrialPrior:
    def __init__(self, pr, row):
        self.pr = pr
        self.tvec = np.array([1.0] + [c[0] for c in type_design({k: [row[k]] for k in pr.levels}, pr.levels)])
        self.I0 = float(row[pr.icol]) if pr.icol else np.nan

    def mu(self, I):
        b = self.pr.beta
        if self.pr.icol:
            return b[0] + b[1] * np.log(I) + (self.tvec[1:] @ b[2:] if len(b) > 2 else 0.0)
        return float(self.tvec @ b)

    def T(self, th):
        if self.pr.icol:
            return T_from_F(np.exp(th['u']), th['I'], self.pr.R, self.pr.T_cap)
        return np.minimum(np.exp(th['u']), self.pr.T_cap)

    def draw(self, n, rng):
        if self.pr.icol:
            I = self.I0 + (rng.uniform(-self.pr.hw, self.pr.hw, n) if self.pr.hw > 0 else np.zeros(n))
        else:
            I = np.full(n, np.nan)
        u = self.mu(I) + self.pr.sigma * rng.standard_normal(n) if self.pr.icol else \
            self.mu(None) + self.pr.sigma * rng.standard_normal(n)
        th = dict(u=u, I=I); th['T'] = self.T(th)
        return th

    def logpdf(self, th):
        m = self.mu(th['I']) if self.pr.icol else self.mu(None)
        lp = norm.logpdf(th['u'], m, self.pr.sigma)
        if self.pr.icol and self.pr.hw > 0:
            lp = np.where(np.abs(th['I'] - self.I0) <= self.pr.hw, lp, -np.inf)
        return lp

    def propose(self, th, h, rng):
        n = len(th['u'])
        new = dict(u=th['u'] + h * rng.standard_normal(n), I=th['I'].copy())
        if self.pr.icol and self.pr.hw > 0:
            x = th['I'] + 0.2 * self.pr.hw * rng.standard_normal(n) - self.I0
            x = np.abs((x + self.pr.hw) % (4 * self.pr.hw) - 2 * self.pr.hw) - self.pr.hw   # reflect into the range
            new['I'] = self.I0 + x
        new['T'] = self.T(new)
        return new

# ================================================================ observation model (N8)
def fit_obs(w, ycols, R, group_col):
    """Per observation group and channel: y = c_trial + beta * progress + e, with c_trial ~ N(mu_c, tau2) and
    e ~ N(0, s2), fitted by within-trial least squares on training trials using their true endurance times."""
    p_all = progress(w['t'].values.astype(float), w['T_end'].values.astype(float), R)
    Yall = w[ycols].values.astype(float)
    keys_all = (w['subject'].astype(str) + '|' + w['task'].astype(str)).values
    out = {}
    for g, idx in w.groupby(group_col, sort=True).indices.items():
        code, uniq = pd.factorize(keys_all[idx])
        if len(uniq) < 3:
            continue
        p = p_all[idx]
        beta, muc, s2, tau2 = (np.zeros(len(ycols)) for _ in range(4))
        for j in range(len(ycols)):
            y = Yall[idx, j]; m = ~np.isnan(y)
            if m.sum() < 10:
                beta[j], muc[j], s2[j], tau2[j] = 0.0, 0.0, 1.0, 1.0; continue
            c, yy, pp = code[m], y[m], p[m]
            nj = np.bincount(c, minlength=len(uniq)).astype(float); ok = nj > 0
            yb = np.bincount(c, yy, len(uniq))[ok] / nj[ok]; pb = np.bincount(c, pp, len(uniq))[ok] / nj[ok]
            remap = np.cumsum(ok) - 1
            yc, pc = yy - yb[remap[c]], pp - pb[remap[c]]
            bj = float((yc * pc).sum() / max((pc ** 2).sum(), 1e-12))
            res = yc - bj * pc
            n_tr = int(ok.sum())
            s2_ = float((res ** 2).sum() / max(len(yy) - n_tr - 1, 1))
            cj = yb - bj * pb
            v = float(np.var(cj, ddof=1)) if n_tr > 1 else 0.0
            beta[j], muc[j], s2[j] = bj, float(cj.mean()), max(s2_, 1e-12)
            tau2[j] = max(v - s2_ * float((1.0 / nj[ok]).mean()), 0.01 * v, 1e-12)
        out[g] = (beta, muc, s2, tau2)
    return out

def loglik(S, SS, n, s2, tau2):
    """Marginal log-likelihood of each channel's residual sequence with the trial intercept integrated out, up to
    a term that is the same for every particle (it cancels in all weights and Metropolis ratios)."""
    if S.shape[1] == 0:
        return np.zeros(S.shape[0])
    return -0.5 * (SS @ (1.0 / s2) - (S * S) @ (tau2 / (s2 * (s2 + n * tau2))))

def hist_sums(T, tt, Y, R, beta, muc):
    """Residual sums S and SS over the whole history for each particle (used after resampling)."""
    M = ~np.isnan(Y)
    Yc = np.where(M, Y - muc[None, :], 0.0)
    p = progress(tt[None, :], T[:, None], R)
    Mf = M.astype(float)
    S = Yc.sum(0)[None, :] - beta[None, :] * (p @ Mf)
    SS = (Yc ** 2).sum(0)[None, :] - 2 * beta[None, :] * (p @ Yc) + beta[None, :] ** 2 * ((p ** 2) @ Mf)
    return S, SS

def systematic(w, rng):
    n = len(w); pos = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(w), pos), n - 1)

def run_filter(tt, Y, tp, obs, R, kappa, rng, t_stop=np.inf, need=None):
    """Particle filter over the person's static parameters (N9). Returns per step: median, Q25, Q75 of remaining time."""
    beta, muc, s2, tau2 = obs
    d = Y.shape[1]
    th = tp.draw(P, rng)
    S, SS, n = np.zeros((P, d)), np.zeros((P, d)), np.zeros(d)
    ll = np.zeros(P); base = np.zeros(P)
    out = np.full((len(tt), 3), np.nan)
    order = None
    for k, t in enumerate(tt):
        if t > t_stop:
            break
        y = Y[k]; m = ~np.isnan(y)
        if m.any():
            p = progress(t, th['T'], R)
            if m.all():
                r = (y - muc)[None, :] - p[:, None] * beta[None, :]
                S += r; SS += r * r; n += 1
            else:
                r = (y[m] - muc[m])[None, :] - p[:, None] * beta[m][None, :]
                S[:, m] += r; SS[:, m] += r * r; n[m] += 1
            ll = loglik(S, SS, n, s2, tau2)
        alive = th['T'] > t
        if not alive.any():                                       # rejuvenate from the prior truncated at T > t
            big = tp.draw(20 * P, rng); ok = np.flatnonzero(big['T'] > t)
            if len(ok) == 0:
                out[k] = 0.0; continue
            pick = ok[rng.integers(0, len(ok), P)]
            th = {kk: v[pick] for kk, v in big.items()}
            S, SS = hist_sums(th['T'], tt[:k + 1], Y[:k + 1], R, beta, muc)
            ll = loglik(S, SS, n, s2, tau2); base = np.zeros(P); alive = th['T'] > t; order = None
        lw = np.where(alive, (ll - base) / kappa, -np.inf)
        w = np.exp(lw - lw.max()); w /= w.sum()
        if 1.0 / np.sum(w ** 2) < ESS_MIN:                          # resample, then Metropolis moves (resample-move)
            idx = systematic(w, rng)
            th = {kk: v[idx] for kk, v in th.items()}
            S, SS, ll = S[idx], SS[idx], ll[idx]
            lp = tp.logpdf(th)
            h = max(float(np.std(th['u'])), 0.02)
            for _ in range(MH_STEPS):
                prop = tp.propose(th, h, rng)
                Sp, SSp = hist_sums(prop['T'], tt[:k + 1], Y[:k + 1], R, beta, muc)
                llp = loglik(Sp, SSp, n, s2, tau2); lpp = tp.logpdf(prop)
                a = np.where(prop['T'] > t, (llp - ll) / kappa + lpp - lp, -np.inf)
                acc = np.log(rng.random(P)) < a
                for kk in th: th[kk] = np.where(acc, prop[kk], th[kk])
                S[acc], SS[acc] = Sp[acc], SSp[acc]
                ll, lp = np.where(acc, llp, ll), np.where(acc, lpp, lp)
            base = ll.copy()
            alive = th['T'] > t
            w = alive / alive.sum()
            order = None
        if need is not None and not need[k]:
            continue
        if order is None:
            order = np.argsort(th['T'], kind='stable')
        To, wo = th['T'][order], w[order]
        a_ = To > t
        To, wo = To[a_], wo[a_]
        c = np.cumsum(wo) - 0.5 * wo
        out[k] = np.interp([0.5, 0.25, 0.75], c / wo.sum(), To - t)
    return out

# ================================================================ data preparation
def prepare(ds, cfg):
    trials = pd.read_csv(f'{BASE}/features/{ds}_trials.csv')
    win = pd.read_csv(f'{BASE}/features/{ds}_windows.csv.gz')
    for col in set(cfg['types']) | set(cfg['obs_group']):
        if col not in win.columns:
            win = win.merge(trials[['subject', 'task', col]], on=['subject', 'task'], how='left')
    if cfg['intensity'] and cfg['intensity'] not in win.columns:
        win = win.merge(trials[['subject', 'task', cfg['intensity']]], on=['subject', 'task'], how='left')
    win = win.sort_values(['subject', 'task', 't']).reset_index(drop=True)
    for c in [c for c in win.columns if c.endswith('__rel_rms')]:
        win[c.replace('__rel_rms', '__log_rel_rms')] = np.log(np.clip(win[c].astype(float), 1e-3, None))
    win['obsgrp'] = win[cfg['obs_group']].astype(str).agg('|'.join, axis=1)
    # self-report observation events (N8): a new report time (Borg) or a change in the reported level (Cerqueira)
    v, tr_ = win[cfg['rep_val']].astype(float), win[cfg['rep_time']].astype(float)
    key = win['subject'] + '|' + win['task']
    first = key != key.shift()
    if cfg['rep_event'] == 'new_time':
        ev = v.notna() & (first | (tr_ != tr_.shift()))
    else:
        ev = v.notna() & (first | (v != v.shift()) | v.shift().isna())
    win['rep_obs'] = np.where(ev, v, np.nan)
    muscles = sorted({c.split('__')[0] for c in win.columns if c.endswith('__mnf')})
    return trials, win, muscles

def ycols_for(method, feats, muscles):
    if method == 'B4':
        return ['rep_obs']
    if method == 'M0':
        return []
    return [f'{m}__{f}' for m in muscles for f in FEATSETS[feats]]

class Fitted:
    """Prior and observation model fitted on one set of training subjects, cached by configuration."""
    def __init__(self, cfg, tr_pool, w_ev, muscles):
        self.cfg, self.tr_pool, self.w_ev, self.muscles = cfg, tr_pool, w_ev, muscles
        self.priors, self.obs = {}, {}
    def prior(self, R):
        if R not in self.priors:
            self.priors[R] = Prior(self.tr_pool, self.cfg, R)
        return self.priors[R]
    def obsmodel(self, method, feats, R):
        k = (method, feats, R)
        if k not in self.obs:
            yc = ycols_for(method, feats, self.muscles)
            self.obs[k] = (yc, fit_obs(self.w_ev, yc, R, 'obsgrp') if yc else {})
        return self.obs[k]

def predict_trials(fit, method, conf, trial_rows, wins, rng_key, t_stop_frac=None):
    """Run the filter on each trial; returns arrays (point, spread) aligned with the concatenated windows."""
    R = conf['R']; kappa = conf.get('kappa', 1.0); feats = conf.get('feats')
    yc, om = fit.obsmodel(method, feats, R)
    pr = fit.prior(R)
    pts, sps = [], []
    for j, (key, w) in enumerate(wins):
        row = trial_rows[key]
        tt = w['t'].values.astype(float)
        if yc:
            g = w['obsgrp'].iloc[0]
            obs = om.get(g)
            if obs is None:                                              # group too small in training: pooled fit
                obs = fit_obs(fit.w_ev.assign(obsgrp='all'), yc, R, 'obsgrp').get('all')
            Y = w[yc].values.astype(float)
        else:
            obs = (np.zeros(0), np.zeros(0), np.ones(0), np.ones(0)); Y = np.zeros((len(tt), 0))
        rng = np.random.default_rng(list(rng_key) + [j])
        if t_stop_frac is None:
            t_stop, need = np.inf, None
        else:
            T_ = row['T_end']; t_stop = t_stop_frac * T_ + 1.0
            need = np.zeros(len(tt), bool)
            for f in TUNE_FRACS:
                need[int(np.argmin(np.abs(tt - f * T_)))] = True
        o = run_filter(tt, Y, pr.for_trial(row), obs, R, kappa, rng, t_stop, need)
        pts.append(o[:, 0]); sps.append(np.maximum(L1(o[:, 2]) - L1(o[:, 1]), SPREAD_FLOOR))
    return np.concatenate(pts), np.concatenate(sps)


# ================================================================ conformal and evaluation (identical to Step 4)
def progress_bin(t, point):
    prog = t / (t + np.maximum(point, 0.0))
    return np.minimum((prog * N_BINS).astype(int), N_BINS - 1)

def conformal_quantiles(t_cal, y_cal, p_cal, s_cal):
    scores = np.abs(L1(p_cal) - L1(y_cal)) / s_cal
    def q(sc):
        n = len(sc); k = int(np.ceil((n + 1) * (1 - ALPHA)))
        return np.inf if k > n else np.sort(sc)[k - 1]
    pooled = q(scores); bins = progress_bin(t_cal, p_cal)
    return {b: (q(scores[bins == b]) if (bins == b).sum() >= MIN_BIN else pooled) for b in range(N_BINS)}

def intervals(t, point, spread, qs):
    qb = np.array([qs[b] for b in progress_bin(t, point)])
    return np.maximum(np.exp(L1(point) - qb * spread) - 1.0, 0.0), np.exp(L1(point) + qb * spread) - 1.0

# ================================================================ B1 (Step 4)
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

# ================================================================ test helpers (Step 6)
def load(ds):
    b = pd.read_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz')
    m = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz')
    keep = ['subject', 'task', 't'] + [c for c in m.columns if c.startswith(('pt_', 'lo_', 'hi_'))]
    d = b.merge(m[keep], on=['subject', 'task', 't'], how='inner', validate='one_to_one')
    assert len(d) == len(b) == len(m), 'baseline and M predictions do not cover the same test steps'
    return d.sort_values(['subject', 'task', 't']).reset_index(drop=True)

def checkpoint_rows(d, ck):
    f = float(ck.split('_')[1]); rows = []
    for (s, k), g in d.groupby(['subject', 'task'], sort=True):
        T, tt = g['T_end'].iloc[0], g['t'].values
        i = int(np.argmin(np.abs(tt - f * T)))
        if abs(tt[i] - f * T) <= 1.0:
            rows.append(g.iloc[i])
    return pd.DataFrame(rows).reset_index(drop=True)

def paired_test(cp, a, b, metric, rng):
    """Subject-level paired comparison of method a against b at one checkpoint. metric: 'ae' (absolute error, s),
    'width' (interval width, s). Returns dict with Wilcoxon p, rank-biserial r and hierarchical-bootstrap CIs."""
    if metric == 'ae':
        da, db = np.abs(cp[f'pt_{a}'] - cp['remaining_s']), np.abs(cp[f'pt_{b}'] - cp['remaining_s'])
    else:
        da, db = cp[f'hi_{a}'] - cp[f'lo_{a}'], cp[f'hi_{b}'] - cp[f'lo_{b}']
    t = pd.DataFrame({'subject': cp['subject'].values, 'a': da.values, 'b': db.values, 'diff': (da - db).values})
    subj = t.groupby('subject')[['a', 'b', 'diff']].mean()
    dif = subj['diff'].values
    nz = dif[dif != 0]
    p = float(wilcoxon(nz, alternative='two-sided').pvalue) if len(nz) > 0 else 1.0
    rk = rankdata(np.abs(nz)); r_rb = float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()) if len(nz) else 0.0
    groups = [g['diff'].values for _, g in t.groupby('subject', sort=True)]
    med_b, mean_b = np.empty(N_BOOT), np.empty(N_BOOT)
    for i in range(N_BOOT):                                     # subjects, then trials within subject
        pick = rng.integers(0, len(groups), len(groups))
        sm = np.array([groups[j][rng.integers(0, len(groups[j]), len(groups[j]))].mean() for j in pick])
        med_b[i], mean_b[i] = np.median(sm), sm.mean()
    return dict(n_subjects=len(subj), n_trials=len(t), mean_a=subj['a'].mean(), mean_b=subj['b'].mean(),
                median_diff=float(np.median(dif)), median_diff_lo=float(np.quantile(med_b, 0.025)),
                median_diff_hi=float(np.quantile(med_b, 0.975)), mean_diff=float(dif.mean()),
                mean_diff_lo=float(np.quantile(mean_b, 0.025)), mean_diff_hi=float(np.quantile(mean_b, 0.975)),
                pct_change_of_means=float(100 * (subj['a'].mean() - subj['b'].mean()) / subj['b'].mean()),
                subjects_a_better=int((dif < 0).sum()), rank_biserial=r_rb, p=p)

def coverage_test(d, m, rng):
    """H2: coverage pooled over all test steps of method m; hierarchical bootstrap over subjects, then trials."""
    cov = ((d['remaining_s'] >= d[f'lo_{m}']) & (d['remaining_s'] <= d[f'hi_{m}'])).astype(float)
    tr = pd.DataFrame({'subject': d['subject'], 'task': d['task'], 'c': cov}).groupby(['subject', 'task'])['c'].agg(['sum', 'size'])
    by_s = [g[['sum', 'size']].values for _, g in tr.groupby(level=0, sort=True)]
    subj_cov = np.array([x[:, 0].sum() / x[:, 1].sum() for x in by_s])
    est = float(cov.mean()); boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = rng.integers(0, len(by_s), len(by_s)); num = den = 0.0
        for j in pick:
            x = by_s[j][rng.integers(0, len(by_s[j]), len(by_s[j]))]; num += x[:, 0].sum(); den += x[:, 1].sum()
        boot[i] = num / den
    return dict(n_subjects=len(by_s), n_steps=len(d), coverage=est, ci_lo=float(np.quantile(boot, 0.025)),
                ci_hi=float(np.quantile(boot, 0.975)), share_subjects_cov_ge_080=float((subj_cov >= SUBJ_COV).mean()),
                p=float((boot < COV_TARGET).mean()))          # one-sided: evidence that coverage is at least 0.88

# ================================================================ sensitivity-specific code
def modify(name, ds, cfg, trials, win, muscles):
    """Apply one sensitivity analysis. Returns (cfg, trials, win, evaluable mask over windows)."""
    cfg = dict(cfg)
    flags = win[['subject', 'task']].merge(trials[['subject', 'task', 'excluded_entirely', 'ruleA_truncated']],
                                           on=['subject', 'task'], how='left')        # trial flags, in window order
    exc = flags['excluded_entirely'].fillna(False).astype(bool).values
    ev = win['emg_evaluable'].astype(bool).values & ~exc
    if name == 'S3':
        ev = ev | (flags['ruleA_truncated'].fillna(False).astype(bool).values & ~exc)
    elif name == 'S5':
        suf, step = S5_STEP[ds]
        for mu in muscles:
            low = win[f'{mu}{suf}'].astype(float) < 3 * step
            for f in ['mnf', 'mdf', 'log_fi']:
                win.loc[low, f'{mu}__{f}'] = np.nan
    elif name in ('S6lo', 'S6hi'):
        cfg['intensity'] = 'intensity_lo' if name == 'S6lo' else 'intensity_hi'
        cfg['i_halfwidth'] = 0.0
        if cfg['intensity'] not in win.columns:
            win = win.merge(trials[['subject', 'task', cfg['intensity']]], on=['subject', 'task'], how='left')
    return cfg, trials, win, np.asarray(ev)

def run_fold_fixed(ds, cfg, k, s_test, pool, w_ev, muscles, trial_rows, conf):
    """One outer fold with fixed settings: M, B4, M0 (as Step 5) and B1 (as Step 4)."""
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    ds_i = DS_INDEX[ds]
    train_subj = np.array(sorted(set(pool['subject'].unique()) - {s_test}))
    perm = np.random.default_rng([SEED, k]).permutation(train_subj)
    n_fit = int(round(FIT_SHARE * len(perm)))
    fit_s, cal_s = set(perm[:n_fit]), set(perm[n_fit:])
    assert s_test not in fit_s and s_test not in cal_s and not (fit_s & cal_s)
    fit = Fitted(cfg, pool[pool['subject'].isin(fit_s)], w_ev[w_ev['subject'].isin(fit_s)], muscles)
    wc = list(w_ev[w_ev['subject'].isin(cal_s)].groupby(['subject', 'task'], sort=True))
    wt = list(w_ev[w_ev['subject'] == s_test].groupby(['subject', 'task'], sort=True))
    cal_df = pd.concat([w for _, w in wc]); tst_df = pd.concat([w for _, w in wt])
    fold_pred = tst_df[['subject', 'task', 't', 'T_end', 'remaining_s', 'elapsed_frac']].copy()
    fold_pred['fold'] = k
    t_cal, y_cal, t_tst = cal_df['t'].values.astype(float), cal_df['remaining_s'].values, tst_df['t'].values.astype(float)
    for mi, m in enumerate(METHODS):
        pc, sc = predict_trials(fit, m, conf[m], trial_rows, wc, [SEED, ds_i, 2, k, mi, 0])
        pt, st = predict_trials(fit, m, conf[m], trial_rows, wt, [SEED, ds_i, 2, k, mi, 1])
        lo, hi = intervals(t_tst, pt, st, conformal_quantiles(t_cal, y_cal, pc, sc))
        fold_pred[f'pt_{m}'], fold_pred[f'lo_{m}'], fold_pred[f'hi_{m}'] = pt, lo, hi
    b1 = fit_B1(pool[pool['subject'].isin(fit_s)].assign(cond=lambda d: d['task'].astype(str)))
    pc, sc = pred_B1(b1, cal_df['task'].astype(str).values, t_cal)
    pt, st = pred_B1(b1, tst_df['task'].astype(str).values, t_tst)
    lo, hi = intervals(t_tst, pt, st, conformal_quantiles(t_cal, y_cal, pc, sc))
    fold_pred['pt_B1'], fold_pred['lo_B1'], fold_pred['hi_B1'] = pt, lo, hi
    return k, fold_pred

def primary_settings(ds):
    """Settings each Rotation fold selected in Step 5, keyed by test subject; the global setting elsewhere."""
    p = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz', usecols=['subject', 'config'])
    by_subj = {s: json.loads(c) for s, c in p.groupby('subject')['config'].first().items()}
    glob = json.loads(p['config'].iloc[0])
    return by_subj, glob

def e1_table(d, cp, rng, methods=('M', 'M0', 'B4', 'B1')):
    """E1: the H4 statistic with each method in place of M, and the difference rho(M) minus rho(other) with a
    bootstrap CI that uses the same resampled subjects for both."""
    first = d.groupby(['subject', 'task'], sort=True).first().reset_index()
    first['dev'] = np.abs(np.log(first['T_end'] / (first['pt_B2'] + first['t'])))
    j = first.groupby('subject')['dev'].mean().rename('dev').to_frame()
    eB2 = np.abs(cp['pt_B2'] - cp['remaining_s'])
    for x in methods:
        j[x] = (eB2 - np.abs(cp[f'pt_{x}'] - cp['remaining_s'])).groupby(cp['subject']).mean()
    j = j.dropna()
    rho = {x: spearmanr(j[x], j['dev'])[0] for x in methods}
    pv = {x: spearmanr(j[x], j['dev'])[1] for x in methods}
    boot = {x: np.empty(N_BOOT) for x in methods}
    for i in range(N_BOOT):
        s_ = j.iloc[rng.integers(0, len(j), len(j))]
        for x in methods:
            boot[x][i] = spearmanr(s_[x], s_['dev'])[0]
    out = []
    for x in methods:
        dif = boot['M'] - boot[x]
        out.append(dict(method=x, n_subjects=len(j), rho=float(rho[x]), p=float(pv[x]),
                        ci_lo=float(np.nanquantile(boot[x], 0.025)), ci_hi=float(np.nanquantile(boot[x], 0.975)),
                        rho_M_minus_this=float(rho['M'] - rho[x]),
                        diff_ci_lo=float(np.nanquantile(dif, 0.025)), diff_ci_hi=float(np.nanquantile(dif, 0.975))))
    return out

# ================================================================ main
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Sensitivity run at', datetime.datetime.now().isoformat())
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '| scipy',
          scipy.__version__, '|', platform.platform(), f'| {N_JOBS} CPU cores used')

    print('\n' + '=' * 100 + '\nE1: is the H4 correlation specific to EMG? Same statistic with other methods in place of M\n' + '=' * 100)
    e1 = []
    for ds_i, ds in enumerate(DATASETS):
        d = load(ds); cp = checkpoint_rows(d, CK)
        for r in e1_table(d, cp, np.random.default_rng([SEED, 7, ds_i])):
            e1.append(dict(dataset=ds, **r))
            print(f"  {ds:9s} {r['method']:3s}: rho {r['rho']:+.3f} (95% CI {r['ci_lo']:+.3f} to {r['ci_hi']:+.3f}), "
                  f"p = {r['p']:.4f}, n = {r['n_subjects']}" + ('' if r['method'] == 'M' else
                  f" | rho(M) minus this {r['rho_M_minus_this']:+.3f} (95% CI {r['diff_ci_lo']:+.3f} to {r['diff_ci_hi']:+.3f})"))
    pd.DataFrame(e1).to_csv(f'{BASE}/results/e1_h4_check.csv', index=False)

    rows = []
    for a_i, (name, ds, desc) in enumerate(ANALYSES):
        try:
            t0 = time.time()
            print('\n' + '=' * 100 + f'\n{name} {ds.upper()}: {desc}\n' + '=' * 100)
            cfg = DATASETS[ds]
            trials, win, muscles = prepare(ds, cfg)
            cfg, trials, win, ev = modify(name, ds, cfg, trials, win, muscles)
            trials['key'] = list(zip(trials['subject'], trials['task']))
            trial_rows = {k: r for k, r in zip(trials['key'], trials.to_dict('records'))}
            pool = trials[~trials['excluded_entirely'].astype(bool)].copy()
            w_ev = win[ev].copy()
            subjects = sorted(w_ev['subject'].unique())
            by_subj, glob = primary_settings(ds)
            print(f'  test subjects {len(subjects)} | trials {w_ev.groupby(["subject", "task"]).ngroups} | windows {len(w_ev)}'
                  + (f' | spectral values set missing: {int(win[[c for c in win.columns if c.endswith("__mnf")]].isna().sum().sum())}'
                     if name == 'S5' else ''))
            done, todo = {}, []
            for k, s in enumerate(subjects):
                fp = f'{PARTS}/{name}_{ds}_fold{k:02d}.pkl'
                if os.path.exists(fp):
                    part = pd.read_pickle(fp)
                    if part.get('stamp') == STAMP:
                        done[k] = part['pred']; continue
                todo.append((k, s))
            jobs = (delayed(run_fold_fixed)(ds, cfg, k, s, pool, w_ev, muscles, trial_rows,
                                            by_subj.get(s, glob) if ds == 'rotation' else glob) for k, s in todo)
            for k, fp_ in Parallel(n_jobs=N_JOBS, return_as='generator_unordered')(jobs):
                pd.to_pickle(dict(stamp=STAMP, pred=fp_), f'{PARTS}/{name}_{ds}_fold{k:02d}.pkl'); done[k] = fp_
            pred = pd.concat([done[k] for k in sorted(done)], ignore_index=True)
            pred.to_csv(f'{BASE}/results/sens_predictions_{name}_{ds}.csv.gz', index=False, compression='gzip')

            if name == 'R0':                                   # reproduction check against Steps 4 and 5
                mp = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz')
                bp = pd.read_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz')
                j = pred.merge(mp, on=['subject', 'task', 't'], suffixes=('', '_m')).merge(
                    bp[['subject', 'task', 't', 'pt_B1', 'lo_B1', 'hi_B1']], on=['subject', 'task', 't'], suffixes=('', '_b'))
                diffs = {f'{c}': float(np.nanmax(np.abs(j[c] - j[c + ('_b' if c.endswith('B1') else '_m')])))
                         for c in ['pt_M', 'lo_M', 'hi_M', 'pt_B4', 'pt_M0', 'pt_B1', 'lo_B1', 'hi_B1']}
                print(f'  rows matched {len(j)} of {len(pred)} | largest absolute difference: ' +
                      ', '.join(f'{k} {v:.2e}' for k, v in diffs.items()))
                print('  REPRODUCTION ' + ('PASSED' if len(j) == len(pred) and max(diffs.values()) < 1e-6 else 'FAILED'))

            cp = checkpoint_rows(pred, CK)
            h1 = paired_test(cp, 'M', COMPARATOR, 'ae', np.random.default_rng([SEED, 8, a_i, 1]))
            h2 = coverage_test(pred, 'M', np.random.default_rng([SEED, 8, a_i, 2]))
            mae = {m: float(np.abs(cp[f'pt_{m}'] - cp['remaining_s']).groupby(cp['subject']).mean().mean())
                   for m in ['B1', 'M', 'M0', 'B4']}
            rows.append(dict(analysis=name, dataset=ds, description=desc, n_subjects=h1['n_subjects'], n_trials_30=len(cp),
                             **{f'MAE30_{m}': v for m, v in mae.items()},
                             H1_mean_diff=h1['mean_diff'], H1_mean_diff_lo=h1['mean_diff_lo'], H1_mean_diff_hi=h1['mean_diff_hi'],
                             H1_median_diff=h1['median_diff'], H1_M_better=h1['subjects_a_better'], H1_p=h1['p'],
                             coverage_M=h2['coverage'], coverage_M_lo=h2['ci_lo'], coverage_M_hi=h2['ci_hi'],
                             coverage_B1=float(((pred.remaining_s >= pred.lo_B1) & (pred.remaining_s <= pred.hi_B1)).mean())))
            print(f"  MAE at 30% (s): " + ', '.join(f'{m} {v:.1f}' for m, v in mae.items()))
            print(f"  H1 (M vs B1): mean difference {h1['mean_diff']:+.2f} s (95% CI {h1['mean_diff_lo']:+.2f} to "
                  f"{h1['mean_diff_hi']:+.2f}) | M better in {h1['subjects_a_better']}/{h1['n_subjects']} | p = {h1['p']:.4f}")
            print(f"  H2 coverage of M over all steps {h2['coverage']:.3f} (95% CI {h2['ci_lo']:.3f} to {h2['ci_hi']:.3f}) | "
                  f"B1 {rows[-1]['coverage_B1']:.3f} | {(time.time() - t0) / 60:.1f} min")
        except Exception:
            traceback.print_exc(file=sys.stdout)
    pd.DataFrame(rows).to_csv(f'{BASE}/results/sensitivity_tests.csv', index=False)
    print('\nsaved: results/sensitivity_tests.csv, results/e1_h4_check.csv, results/sens_predictions_*.csv.gz')
print(f'\nSaved full output to {LOG_PATH}')
