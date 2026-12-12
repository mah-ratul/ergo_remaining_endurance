# ===== Step 16: completion and robustness analyses N21a to N21d (addendum version 1.7.16) =====
# N21a  is the self-report advantage foresight or a report of the end? (rating-threshold rules; B4 without ratings of
#       18 or more; B4 before any high rating)
# N21b  is the absence of an EMG benefit an artefact of the tuning grid? (wider grid on Rotation, hindsight-best M vs M0)
# N21c  outcomes promised in Sections 8 and 9 (interval score, fixed-time checkpoints, per-task results)
# N21d  Benjamini-Hochberg false discovery rates over exploratory and secondary tests
# Reads  Drive/fatigue_data/features/*, results/{baselines,m,e5}_predictions_*.csv.gz, stats_tests.csv, e4_tests.csv,
#        e5_tests.csv, transfer_tests.csv
# Writes Drive/fatigue_data/results/n21a_rules.csv, n21b_grid.csv, n21c_*.csv, n21d_fdr.csv, n21_tests.csv,
#        b4c_predictions_*.csv.gz
# Log:   Drive/fatigue_data/logs/step16.txt

import os, re, io, sys, json, time, zipfile, datetime, platform, contextlib, traceback, warnings
import numpy as np, pandas as pd
import scipy, sklearn
from scipy.stats import norm, wilcoxon, rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from joblib import Parallel, delayed
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
LOG_PATH = f'{BASE}/logs/step16.txt'
PARTS = f'{BASE}/results/n21_parts'
os.makedirs(PARTS, exist_ok=True)
N_JOBS = os.cpu_count() or 1

SEED = 20261202
ALPHA, FIT_SHARE, N_BINS, MIN_BIN, SPREAD_FLOOR = 0.10, 0.70, 10, 30, 0.05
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
N_BOOT, SUBJ_COV, COV_TARGET = 10000, 0.80, 0.88

# Step 4 (B3), unchanged
B3_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                 l2_regularization=1.0, random_state=SEED)
FEAT_RE = re.compile(r'__(rel_rms|mnf|mdf|log_fi)$')

# N21
N21_STREAM = 31
HIGH = {'rotation': 18.0, 'swifties': 18.0, 'cerqueira': 2.0}            # first "high" rating: Borg 18, level 2
THR_RULES = {'rotation': [17.0, 18.0, 19.0], 'swifties': [17.0, 18.0, 19.0], 'cerqueira': [1.0, 2.0]}
W_WARN, MISSED_BELOW, PREMATURE_ABOVE = 15.0, 5.0, 60.0
GRID_R = [0.0005, 0.0015, 0.0045, 0.0090, 0.0135]
GRID_FEATS = ['spec', 'spec_amp', 'all']
GRID_KAPPA = [1, 2, 8, 32, 128]
FIXED_T = [10.0, 20.0, 30.0, 60.0]
ALL_METHODS = ['B0', 'B1', 'B2', 'B3', 'M0', 'M', 'B4', 'E5']
STAMP = json.dumps(dict(version='N21-v1.7.16', seed=SEED, P=P, ess=ESS_MIN, mh=MH_STEPS))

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

# ================================================================ coverage and settings (Step 6, unchanged)

def coverage_test(d, m, rng):
    """Coverage pooled over all test steps of method m; hierarchical bootstrap over subjects, then trials."""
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
                ci_hi=float(np.quantile(boot, 0.975)), share_subjects_cov_ge_080=float((subj_cov >= SUBJ_COV).mean()))

def primary_settings(ds):
    """Settings each Rotation fold selected in Step 5, keyed by test subject; the global setting elsewhere."""
    p = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz', usecols=['subject', 'config'])
    by_subj = {s: json.loads(c) for s, c in p.groupby('subject')['config'].first().items()}
    return by_subj, json.loads(p['config'].iloc[0])

# ================================================================ B3 (Step 4, unchanged)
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

# ================================================================ M with fixed settings (Step 7, M only)
def run_fold_m(ds, cfg, k, s_test, pool, w_ev, muscles, trial_rows, conf):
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
    pc, sc = predict_trials(fit, 'M', conf['M'], trial_rows, wc, [SEED, ds_i, 2, k, 0, 0])      # M stream of Step 5
    pt, st = predict_trials(fit, 'M', conf['M'], trial_rows, wt, [SEED, ds_i, 2, k, 0, 1])
    lo, hi = intervals(tst_df['t'].values.astype(float), pt, st,
                       conformal_quantiles(cal_df['t'].values.astype(float), cal_df['remaining_s'].values, pc, sc))
    out = tst_df[['subject', 'task', 't']].copy()
    out['pt'], out['lo'], out['hi'], out['fold'] = pt, lo, hi, k
    return k, out


# ================================================================ N21 helpers
def run_fold_b4(ds, cfg, k, s_test, pool, w_ev, muscles, trial_rows, conf):
    """B4 in one outer fold with the primary folds, calibration and random-number streams (Step 5, method index 1)."""
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    ds_i = DS_INDEX[ds]
    train_subj = np.array(sorted(set(pool['subject'].unique()) - {s_test}))
    perm = np.random.default_rng([SEED, k]).permutation(train_subj)
    n_fit = int(round(FIT_SHARE * len(perm)))
    fit_s, cal_s = set(perm[:n_fit]), set(perm[n_fit:])
    fit = Fitted(cfg, pool[pool['subject'].isin(fit_s)], w_ev[w_ev['subject'].isin(fit_s)], muscles)
    wc = list(w_ev[w_ev['subject'].isin(cal_s)].groupby(['subject', 'task'], sort=True))
    wt = list(w_ev[w_ev['subject'] == s_test].groupby(['subject', 'task'], sort=True))
    cal_df = pd.concat([w for _, w in wc]); tst_df = pd.concat([w for _, w in wt])
    pc, sc = predict_trials(fit, 'B4', conf['B4'], trial_rows, wc, [SEED, ds_i, 2, k, 1, 0])
    pt, st = predict_trials(fit, 'B4', conf['B4'], trial_rows, wt, [SEED, ds_i, 2, k, 1, 1])
    lo, hi = intervals(tst_df['t'].values.astype(float), pt, st,
                       conformal_quantiles(cal_df['t'].values.astype(float), cal_df['remaining_s'].values, pc, sc))
    out = tst_df[['subject', 'task', 't']].copy()
    out['pt'], out['lo'], out['hi'], out['fold'] = pt, lo, hi, k
    return k, out

def predict_cp(fit, method, conf, rows, wins, base_key, fracs=(0.3, 0.7)):
    """Point predictions at the checkpoint steps only (nearest step within 1 s, as checkpoint_rows); the filter stops
    after the last checkpoint. With the same key, values equal those of a full run (outputs do not use random numbers)."""
    R = conf['R']; kappa = conf.get('kappa', 1.0)
    yc, om = fit.obsmodel(method, conf.get('feats'), R)
    pr = fit.prior(R); out = []
    for j, (key, w) in enumerate(wins):
        row = rows[key]; tt = w['t'].values.astype(float); T_ = row['T_end']
        need = np.zeros(len(tt), bool); idx = {}
        for f in fracs:
            i = int(np.argmin(np.abs(tt - f * T_)))
            if abs(tt[i] - f * T_) <= 1.0:
                need[i] = True; idx[f] = i
        if not idx:
            continue
        if yc:
            obs = om.get(w['obsgrp'].iloc[0])
            if obs is None:
                obs = fit_obs(fit.w_ev.assign(obsgrp='all'), yc, R, 'obsgrp').get('all')
            Y = w[yc].values.astype(float)
        else:
            obs = (np.zeros(0), np.zeros(0), np.ones(0), np.ones(0)); Y = np.zeros((len(tt), 0))
        o = run_filter(tt, Y, pr.for_trial(row), obs, R, kappa, np.random.default_rng(list(base_key) + [j]),
                       t_stop=tt[max(idx.values())] + 1e-9, need=need)
        for f, i in idx.items():
            out.append(dict(subject=key[0], task=key[1], t=tt[i], frac=f, pt=o[i, 0]))
    return out

def grid_fold(cfg, k, s_test, pool, w_ev, muscles, rows, method, conf, base_key):
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    train_subj = np.array(sorted(set(pool['subject'].unique()) - {s_test}))
    perm = np.random.default_rng([SEED, k]).permutation(train_subj)
    fit_s = set(perm[:int(round(FIT_SHARE * len(perm)))])
    fit = Fitted(cfg, pool[pool['subject'].isin(fit_s)], w_ev[w_ev['subject'].isin(fit_s)], muscles)
    wt = list(w_ev[w_ev['subject'] == s_test].groupby(['subject', 'task'], sort=True))
    return predict_cp(fit, method, conf, rows, wt, list(base_key) + [k])

def tkey(df):
    df = df.copy(); df['tk'] = np.round(df['t'].astype(float) * 1000).astype(np.int64); return df

def warn_category(T, t_warn):
    if t_warn is None:
        return 'missed', np.nan
    lead = T - t_warn
    return ('missed' if lead < MISSED_BELOW else 'premature' if lead > PREMATURE_ABOVE else 'timely'), lead

def warnings_table(d, col_fn):
    """col_fn(g) -> warning time or None for one trial; returns a trial-level frame."""
    rows = []
    for (s, k), g in d.groupby(['subject', 'task'], sort=True):
        cat, lead = warn_category(g['T_end'].iloc[0], col_fn(g))
        rows.append(dict(subject=s, task=k, cat=cat, lead=lead))
    return pd.DataFrame(rows)

def first_time(g, x, thr):
    hit = np.flatnonzero(np.asarray(x) <= thr)
    return None if len(hit) == 0 else float(g['t'].values[hit[0]])

def timely_test(a, b):
    """Subject-level share of timely warnings: a against b (two-sided Wilcoxon on subject differences)."""
    sa = a.assign(x=(a.cat == 'timely').astype(float)).groupby('subject')['x'].mean()
    sb = b.assign(x=(b.cat == 'timely').astype(float)).groupby('subject')['x'].mean()
    dif = (sa - sb.reindex(sa.index)).values; nz = dif[dif != 0]
    return dict(timely_a=float((a.cat == 'timely').mean()), timely_b=float((b.cat == 'timely').mean()),
                diff=float(dif.mean()), better=int((dif > 0).sum()), worse=int((dif < 0).sum()),
                p=float(wilcoxon(nz).pvalue) if len(nz) else 1.0)

def winkler(y, lo, hi, alpha=0.10):
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)

def subj_mean(cp, vals):
    return float(pd.Series(vals, index=cp.index).groupby(cp['subject']).mean().mean())

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)

def show(a, b, r):
    return (f"{a} vs {b}: mean difference {r['mean_diff']:+.2f} s (95% CI {r['mean_diff_lo']:+.2f} to {r['mean_diff_hi']:+.2f}) | "
            f"{a} better in {r['subjects_a_better']}/{r['n_subjects']} | p = {r['p']:.4f}")

# ================================================================ main
new_tests, rule_rows = [], []
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Step 16 run at', datetime.datetime.now().isoformat())
    print(f'Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | scipy {scipy.__version__} | '
          f'{platform.platform()} | {N_JOBS} CPU cores used')
    t0 = time.time()
    data = {}
    for ds, cfg in DATASETS.items():
        trials, win, muscles = prepare(ds, cfg)
        trials['key'] = list(zip(trials['subject'], trials['task']))
        rows = {k: r for k, r in zip(trials['key'], trials.to_dict('records'))}
        pool = trials[~trials['excluded_entirely'].astype(bool)].copy()
        w_prim = win[win['emg_evaluable'].astype(bool)].copy()
        subjects = sorted(w_prim['subject'].unique())
        by_subj, glob = primary_settings(ds)
        conf_of = {s: (by_subj.get(s, glob) if ds == 'rotation' else glob) for s in subjects}
        data[ds] = dict(cfg=cfg, rows=rows, pool=pool, w=w_prim, muscles=muscles, subjects=subjects, conf_of=conf_of)

    # ============================================================ N21a
    print('\n' + '=' * 100 + '\nN21a  Self-report: foresight or a report of the end?\n' + '=' * 100)
    for ds_i, ds in enumerate(DATASETS):
        D = data[ds]; cfg = D['cfg']; hi_ = HIGH[ds]
        d = load(ds)
        rat = tkey(D['w'][['subject', 'task', 't', cfg['rep_val']]]).rename(columns={cfg['rep_val']: 'rating'}).drop(columns='t')
        d = tkey(d).merge(rat, on=['subject', 'task', 'tk'], how='left', validate='one_to_one')
        assert len(d) == len(load(ds)), f'{ds}: rating merge changed the number of steps'
        print(f'\n--- {ds.upper()} ({d.subject.nunique()} subjects, {d.groupby(["subject", "task"]).ngroups} trials)')
        # (i) rating-threshold rules
        b4w = warnings_table(d, lambda g: first_time(g, g['pt_B4'].values, W_WARN))
        b1w = warnings_table(d, lambda g: first_time(g, g['pt_B1'].values, W_WARN))
        print(f"  (i) warnings: B4 point rule 15 s timely {(b4w.cat == 'timely').mean():.2f}, premature "
              f"{(b4w.cat == 'premature').mean():.2f}, missed {(b4w.cat == 'missed').mean():.2f}; B1 timely {(b1w.cat == 'timely').mean():.2f}")
        for thr in THR_RULES[ds]:
            rw = warnings_table(d, lambda g: first_time(g, -g['rating'].fillna(-np.inf).values, -thr))
            r1, r2 = timely_test(rw, b4w), timely_test(rw, b1w)
            print(f"      rating >= {thr:g}: timely {r1['timely_a']:.2f}, premature {(rw.cat == 'premature').mean():.2f}, "
                  f"missed {(rw.cat == 'missed').mean():.2f}, median lead {rw.lead.median():.1f} s | vs B4: {r1['diff']:+.2f} "
                  f"(better in {r1['better']}, worse in {r1['worse']}), p = {r1['p']:.4f} | vs B1: {r2['diff']:+.2f}, p = {r2['p']:.4f}")
            for other, r in [('B4', r1), ('B1', r2)]:
                new_tests.append(dict(family='exploratory', source='N21a(i)', dataset=ds, test=f'rating>={thr:g} rule vs {other}, timely share', p=r['p'],
                                      effect=r['diff']))
            rule_rows.append(dict(dataset=ds, rule=f'rating>={thr:g}', timely=(rw.cat == 'timely').mean(), premature=(rw.cat == 'premature').mean(),
                                  missed=(rw.cat == 'missed').mean(), median_lead_s=rw.lead.median(), timely_vs_B4=r1['diff'], p_vs_B4=r1['p'],
                                  timely_vs_B1=r2['diff'], p_vs_B1=r2['p']))
        # (iii) before any high rating
        print(f'  (iii) checkpoints before the first rating >= {hi_:g}:')
        t_high = d[d['rating'] >= hi_].groupby(['subject', 'task'])['t'].min()
        for c_i, ck in enumerate(['frac_0.3', 'frac_0.5', 'frac_0.7']):
            cp = checkpoint_rows(d, ck)
            th = np.array([t_high.get((s, k), np.inf) for s, k in zip(cp.subject, cp.task)])
            cp = cp[cp['t'].values < th].reset_index(drop=True)
            if cp.subject.nunique() < 5:
                print(f'    {ck}: only {len(cp)} trials of {cp.subject.nunique()} subjects; not tested'); continue
            for q, other in enumerate(['B1', 'M']):
                r = paired_test(cp, 'B4', other, 'ae', np.random.default_rng([SEED, N21_STREAM, 3, ds_i, c_i, q]))
                print(f'    {ck} ({len(cp)} trials, {cp.subject.nunique()} subjects): ' + show('B4', other, r))
                new_tests.append(dict(family='exploratory', source='N21a(iii)', dataset=ds, test=f'B4 vs {other} at {ck}, before first high rating',
                                      p=r['p'], effect=r['mean_diff'], ci_lo=r['mean_diff_lo'], ci_hi=r['mean_diff_hi'], n_trials=len(cp)))
        # (ii) B4 without high ratings
        wc_ = D['w'].copy(); wc_.loc[wc_['rep_obs'] >= hi_, 'rep_obs'] = np.nan
        print(f"  (ii) B4c: {int((D['w']['rep_obs'] >= hi_).sum())} rating events of {hi_:g} or more removed "
              f"({int(D['w']['rep_obs'].notna().sum())} events in all)")
        mp = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz')
        s0 = D['subjects'][0]
        _, chk = run_fold_b4(ds, D['cfg'], 0, s0, D['pool'], D['w'], D['muscles'], D['rows'], D['conf_of'][s0])
        jn = tkey(chk).merge(tkey(mp)[['subject', 'task', 'tk', 'pt_B4', 'lo_B4', 'hi_B4']], on=['subject', 'task', 'tk'])
        dmax = float(np.max(np.abs(jn[['pt', 'lo', 'hi']].values - jn[['pt_B4', 'lo_B4', 'hi_B4']].values)))
        ok = len(jn) == len(chk) and dmax < 1e-6
        print(f'      code check (fold 0, no removal): {len(jn)} of {len(chk)} steps matched, largest difference {dmax:.2e} s -> '
              f'{"PASSED" if ok else "FAILED"}')
        assert ok, 'B4 code check failed; results not used'
        stamp = STAMP + f'|b4c|{ds}'; done, todo = {}, []
        for k, s in enumerate(D['subjects']):
            fp = f'{PARTS}/b4c_{ds}_fold{k:02d}.pkl'
            if os.path.exists(fp) and pd.read_pickle(fp).get('stamp') == stamp:
                done[k] = pd.read_pickle(fp)['pred']
            else:
                todo.append((k, s))
        jobs = (delayed(run_fold_b4)(ds, D['cfg'], k, s, D['pool'], wc_, D['muscles'], D['rows'], D['conf_of'][s]) for k, s in todo)
        for k, fp_ in Parallel(n_jobs=N_JOBS, return_as='generator_unordered')(jobs):
            pd.to_pickle(dict(stamp=stamp, pred=fp_), f'{PARTS}/b4c_{ds}_fold{k:02d}.pkl'); done[k] = fp_
        b4c = pd.concat([done[k] for k in sorted(done)], ignore_index=True).rename(columns={'pt': 'pt_B4c', 'lo': 'lo_B4c', 'hi': 'hi_B4c'})
        b4c.drop(columns='fold').to_csv(f'{BASE}/results/b4c_predictions_{ds}.csv.gz', index=False, compression='gzip')
        dd = tkey(d).merge(tkey(b4c).drop(columns=['t', 'fold']), on=['subject', 'task', 'tk'], how='inner', validate='one_to_one')
        assert len(dd) == len(d), f'{ds}: B4c does not cover the primary steps'
        cov = ((dd.remaining_s >= dd.lo_B4c) & (dd.remaining_s <= dd.hi_B4c)).mean()
        maes = {ck: {m: float(np.abs((cp := checkpoint_rows(dd, ck))[f'pt_{m}'] - cp['remaining_s']).groupby(cp['subject']).mean().mean())
                     for m in ['B4c', 'B4', 'B1', 'M']} for ck in ['frac_0.3', 'frac_0.5', 'frac_0.7', 'frac_0.9']}
        print(f'      {len(todo)} folds computed, {len(D["subjects"]) - len(todo)} resumed | coverage of B4c over all steps {cov:.3f}')
        for ck, v in maes.items():
            print(f'      {ck}: MAE (s) ' + ', '.join(f'{m} {x:.1f}' for m, x in v.items()))
        for c_i, ck in enumerate(['frac_0.3', 'frac_0.7']):
            cp = checkpoint_rows(dd, ck)
            for q, other in enumerate(['B1', 'M', 'B4']):
                r = paired_test(cp, 'B4c', other, 'ae', np.random.default_rng([SEED, N21_STREAM, 2, ds_i, c_i, q]))
                print(f'      {ck}: ' + show('B4c', other, r))
                new_tests.append(dict(family='exploratory', source='N21a(ii)', dataset=ds, test=f'B4c vs {other} at {ck}', p=r['p'],
                                      effect=r['mean_diff'], ci_lo=r['mean_diff_lo'], ci_hi=r['mean_diff_hi'], coverage_B4c=cov))
        cw = warnings_table(dd, lambda g: first_time(g, g['pt_B4c'].values, W_WARN))
        r1, r2 = timely_test(cw, b1w), timely_test(cw, b4w)
        print(f"      warnings, point rule 15 s: B4c timely {r1['timely_a']:.2f}, premature {(cw.cat == 'premature').mean():.2f}, missed "
              f"{(cw.cat == 'missed').mean():.2f} | vs B1 {r1['diff']:+.2f}, p = {r1['p']:.4f} | vs B4 {r2['diff']:+.2f}, p = {r2['p']:.4f}")
        new_tests.append(dict(family='exploratory', source='N21a(ii)', dataset=ds, test='B4c vs B1, timely share', p=r1['p'], effect=r1['diff']))

    pd.DataFrame(rule_rows).to_csv(f'{BASE}/results/n21a_rules.csv', index=False)

    # ============================================================ N21b
    print('\n' + '=' * 100 + '\nN21b  Wider tuning grid on Rotation (point predictions at 30% and 70%; hindsight choice)\n' + '=' * 100)
    D = data['rotation']; cfg = D['cfg']
    # code check: primary keys and settings reproduce the primary M and M0 at the checkpoint steps of fold 0
    s0 = D['subjects'][0]; c0 = D['conf_of'][s0]
    mp = tkey(pd.read_csv(f'{BASE}/results/m_predictions_rotation.csv.gz'))
    def primary_cp(m, mi):
        train_subj = np.array(sorted(set(D['pool']['subject'].unique()) - {s0}))
        perm = np.random.default_rng([SEED, 0]).permutation(train_subj)
        fit_s = set(perm[:int(round(FIT_SHARE * len(perm)))])
        fit = Fitted(cfg, D['pool'][D['pool']['subject'].isin(fit_s)], D['w'][D['w']['subject'].isin(fit_s)], D['muscles'])
        wt = list(D['w'][D['w']['subject'] == s0].groupby(['subject', 'task'], sort=True))
        return tkey(pd.DataFrame(predict_cp(fit, m, c0[m], D['rows'], wt, [SEED, 0, 2, 0, mi, 1])))
    for mi, m in [(0, 'M'), (2, 'M0')]:
        o = primary_cp(m, mi).merge(mp[['subject', 'task', 'tk', f'pt_{m}']], on=['subject', 'task', 'tk'])
        dmax = float(np.max(np.abs(o['pt'] - o[f'pt_{m}'])))
        ok = len(o) > 0 and dmax < 1e-6
        print(f'  code check ({m}, fold 0, primary setting and stream): {len(o)} checkpoint steps, largest difference {dmax:.2e} s -> '
              f'{"PASSED" if ok else "FAILED"}')
        assert ok, 'grid code check failed; results not used'
    settings = [('M', dict(R=R, feats=f, kappa=kp)) for R in GRID_R for f in GRID_FEATS for kp in GRID_KAPPA] + \
               [('M0', dict(R=R)) for R in GRID_R]
    preds = {}
    t1 = time.time(); n_new = 0
    for s_i, (m, conf) in enumerate(settings):
        name = f"{m}|R={conf['R']}" + (f"|{conf['feats']}|k={conf['kappa']}" if m == 'M' else '')
        fp = f'{PARTS}/grid_{s_i:03d}.pkl'
        if os.path.exists(fp) and pd.read_pickle(fp).get('stamp') == STAMP + name:
            preds[name] = pd.read_pickle(fp)['pred']; continue
        jobs = (delayed(grid_fold)(cfg, k, s, D['pool'], D['w'], D['muscles'], D['rows'], m, conf, [SEED, N21_STREAM, 1, s_i])
                for k, s in enumerate(D['subjects']))
        res = pd.DataFrame([r for part in Parallel(n_jobs=N_JOBS)(jobs) for r in part])
        pd.to_pickle(dict(stamp=STAMP + name, pred=res), fp); preds[name] = res; n_new += 1
        if n_new % 10 == 0:
            print(f'    {s_i + 1} of {len(settings)} settings done | {(time.time() - t1) / 60:.1f} min', flush=True)
    print(f'  {n_new} settings computed, {len(settings) - n_new} resumed | {(time.time() - t1) / 60:.1f} min')
    base = load('rotation')
    cps = {f: tkey(checkpoint_rows(base, f'frac_{f}')) for f in (0.3, 0.7)}
    grid_rows = []
    for name, p in preds.items():
        p = tkey(p); r = dict(setting=name, method=name.split('|')[0])
        for f in (0.3, 0.7):
            j = cps[f].merge(p[p.frac == f][['subject', 'task', 'tk', 'pt']], on=['subject', 'task', 'tk'], how='inner')
            assert len(j) == len(cps[f]), f'grid setting {name}: checkpoint steps missing'
            r[f'mae_{int(f * 100)}'] = float(np.abs(j['pt'] - j['remaining_s']).groupby(j['subject']).mean().mean())
        grid_rows.append(r)
    grid = pd.DataFrame(grid_rows); grid.to_csv(f'{BASE}/results/n21b_grid.csv', index=False)
    gm = grid[grid.method == 'M'].sort_values('mae_30'); g0 = grid[grid.method == 'M0'].sort_values('mae_30')
    print('  ten best M settings by MAE at 30% (s):')
    print(gm.head(10)[['setting', 'mae_30', 'mae_70']].round(2).to_string(index=False))
    print('  M0 by R:'); print(g0[['setting', 'mae_30', 'mae_70']].round(2).to_string(index=False))
    bestM, best0 = gm.iloc[0]['setting'], g0.iloc[0]['setting']
    print(f'  hindsight-best M: {bestM}; hindsight-best M0: {best0}; primary B1 at 30% '
          f"{float(np.abs(cps[0.3]['pt_B1'] - cps[0.3]['remaining_s']).groupby(cps[0.3]['subject']).mean().mean()):.2f} s")
    bnd = [x for x in [bestM, best0] if ('R=0.0135' in x or 'R=0.0005' in x or 'k=128' in x or 'k=1|' in x or x.endswith('k=1'))]
    print('  best settings at the boundary of the wider grid: ' + (', '.join(bnd) if bnd else 'none'))
    for c_i, f in enumerate((0.3, 0.7)):
        cp = cps[f].copy()
        for nm, col in [(bestM, 'Mbest'), (best0, 'M0best')]:
            p = tkey(preds[nm]); p = p[p.frac == f][['subject', 'task', 'tk', 'pt']].rename(columns={'pt': f'pt_{col}'})
            cp = cp.merge(p, on=['subject', 'task', 'tk'], how='inner')
        for q, other in enumerate(['M0best', 'B1']):
            r = paired_test(cp, 'Mbest', other, 'ae', np.random.default_rng([SEED, N21_STREAM, 4, c_i, q]))
            print(f'  {int(f * 100)}%: ' + show('M (best)', other, r))
            new_tests.append(dict(family='exploratory', source='N21b', dataset='rotation', test=f'hindsight-best M vs {other} at frac_{f}',
                                  p=r['p'], effect=r['mean_diff'], ci_lo=r['mean_diff_lo'], ci_hi=r['mean_diff_hi']))

    # ============================================================ N21c
    print('\n' + '=' * 100 + '\nN21c  Interval score, fixed-time checkpoints and per-task results (descriptive)\n' + '=' * 100)
    wk_rows, ft_rows, task_rows = [], [], []
    for ds in DATASETS:
        d = load(ds)
        e5 = tkey(pd.read_csv(f'{BASE}/results/e5_predictions_{ds}.csv.gz'))[['subject', 'task', 'tk', 'pt_E5', 'lo_E5', 'hi_E5']]
        d = tkey(d).merge(e5, on=['subject', 'task', 'tk'], how='inner', validate='one_to_one')
        assert len(d) == len(load(ds))
        for label, cp in [('frac_0.3', checkpoint_rows(d, 'frac_0.3')), ('frac_0.7', checkpoint_rows(d, 'frac_0.7')), ('all steps', d)]:
            r = dict(dataset=ds, where=label)
            for m in ALL_METHODS:
                r[m] = subj_mean(cp, winkler(cp['remaining_s'].values, cp[f'lo_{m}'].values, cp[f'hi_{m}'].values))
            wk_rows.append(r)
        for T_ in FIXED_T:
            rows_ = []
            for (s, k), g in d.groupby(['subject', 'task'], sort=True):
                i = int(np.argmin(np.abs(g['t'].values - T_)))
                if abs(g['t'].values[i] - T_) <= 0.5 and g['T_end'].iloc[0] > T_:
                    rows_.append(g.iloc[i])
            cp = pd.DataFrame(rows_)
            r = dict(dataset=ds, time_s=T_, n_trials=len(cp))
            for m in ALL_METHODS:
                r[m] = subj_mean(cp, np.abs(cp[f'pt_{m}'] - cp['remaining_s']).values) if len(cp) else np.nan
            ft_rows.append(r)
        for ck in ['frac_0.3', 'frac_0.7']:
            cp = checkpoint_rows(d, ck)
            for k, g in cp.groupby('task', sort=True):
                r = dict(dataset=ds, checkpoint=ck, task=k, n_trials=len(g))
                for m in ALL_METHODS:
                    r[m] = float(np.abs(g[f'pt_{m}'] - g['remaining_s']).mean())
                task_rows.append(r)
        for k, g in d.groupby('task', sort=True):
            r = dict(dataset=ds, checkpoint='coverage, all steps', task=k, n_trials=g.groupby(['subject', 'task']).ngroups)
            for m in ALL_METHODS:
                r[m] = float(((g.remaining_s >= g[f'lo_{m}']) & (g.remaining_s <= g[f'hi_{m}'])).mean())
            task_rows.append(r)
    wk, ft, tk_ = pd.DataFrame(wk_rows), pd.DataFrame(ft_rows), pd.DataFrame(task_rows)
    wk.to_csv(f'{BASE}/results/n21c_interval_score.csv', index=False)
    ft.to_csv(f'{BASE}/results/n21c_fixed_time.csv', index=False)
    tk_.to_csv(f'{BASE}/results/n21c_per_task.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print('  interval (Winkler) score, subject-level mean (s; lower is better):'); print(wk.round(1).to_string(index=False))
        print('\n  MAE (s) at fixed times:'); print(ft.round(1).to_string(index=False))
        print('\n  per task, trial-level MAE (s) at 30% and 70%, and coverage over all steps:'); print(tk_.round(2).to_string(index=False))

    # ============================================================ N21d
    print('\n' + '=' * 100 + '\nN21d  Benjamini-Hochberg false discovery rates\n' + '=' * 100)
    allt = []
    st = pd.read_csv(f'{BASE}/results/stats_tests.csv')
    for _, r in st[st.role.isin(['secondary', 'exploratory'])].iterrows():
        allt.append(dict(family=r.role, source='N12', dataset=r.dataset, test=r.test, p=r.p, effect=r.mean_diff))
    for _, r in pd.read_csv(f'{BASE}/results/e4_tests.csv').iterrows():
        allt.append(dict(family='exploratory', source='E4', dataset=r.dataset, test=f'{r.method} vs B1, timely share, {r.rule} rule, {r.threshold_s:g} s',
                         p=r.p, effect=r.timely_minus_B1))
    for _, r in pd.read_csv(f'{BASE}/results/e5_tests.csv').iterrows():
        allt.append(dict(family='exploratory', source='E5', dataset=r.dataset, test=f'{r.comparison} at {r.checkpoint}', p=r.p, effect=r.mean_diff))
    for _, r in pd.read_csv(f'{BASE}/results/transfer_tests.csv').iterrows():
        allt.append(dict(family='exploratory', source='N20', dataset='swifties', test=f'{r.comparison} at {r.checkpoint}', p=r.p, effect=r.mean_diff))
    allt += new_tests
    fd = pd.DataFrame(allt)
    fd['q'] = np.nan
    for fam in fd.family.unique():
        i = fd.family == fam
        fd.loc[i, 'q'] = bh(fd.loc[i, 'p'].values)
    fd['p_below_005'] = fd.p < 0.05; fd['q_below_005'] = fd.q < 0.05
    fd.to_csv(f'{BASE}/results/n21d_fdr.csv', index=False)
    for fam in ['secondary', 'exploratory']:
        f_ = fd[fd.family == fam]
        print(f'  {fam}: {len(f_)} tests, {int(f_.p_below_005.sum())} with p < 0.05, {int(f_.q_below_005.sum())} with q < 0.05')
        with pd.option_context('display.width', 250, 'display.max_colwidth', 80):
            print(f_[f_.p_below_005][['source', 'dataset', 'test', 'effect', 'p', 'q']].sort_values('p').round(4).to_string(index=False))
    pd.DataFrame(new_tests).to_csv(f'{BASE}/results/n21_tests.csv', index=False)
    print(f'\nTotal {(time.time() - t0) / 60:.1f} min')
    print('saved: results/n21a_rules.csv, b4c_predictions_*.csv.gz, n21b_grid.csv, n21c_interval_score.csv, n21c_fixed_time.csv, '
          'n21c_per_task.csv, n21d_fdr.csv, n21_tests.csv')
print(f'\nSaved full output to {LOG_PATH}')
