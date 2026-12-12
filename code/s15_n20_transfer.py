# ===== Step 15: exploratory transfer analysis (Analysis Plan Section 7; addendum version 1.7.13, N20) =====
# Train on Rotation, test on SWIFTIES shoulder tasks with the shared muscles (anterior deltoid = Del, upper trapezius
# = Trap). Transferred methods M_T, B4_T, M0_T and B3_T are fitted and calibrated on Rotation only; M_W2 is M re-run
# within SWIFTIES (primary design) with the same two muscles, as the no-transfer reference.
# Reads  Drive/fatigue_data/features/{rotation,swifties}_*, results/{baselines,m}_predictions_swifties.csv.gz
# Writes Drive/fatigue_data/results/transfer_predictions_swifties.csv.gz, transfer_tests.csv, transfer_obs_slopes.csv
# Log:   Drive/fatigue_data/logs/step15.txt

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
LOG_PATH = f'{BASE}/logs/step15.txt'
PARTS = f'{BASE}/results/transfer_parts'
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

# N20: transfer
SHARED = {'anterior_deltoid': 'Del', 'upper_trapezius': 'Trap'}      # Rotation muscle -> SWIFTIES muscle
if not IN_COLAB and os.environ.get('FE_TRANSFER_MAP'):               # local tests on synthetic data only
    SHARED = json.loads(os.environ['FE_TRANSFER_MAP'])
MUSCLES_T = sorted(SHARED.values())                                  # ['Del', 'Trap']
SHOULDER = ['StSh25', 'StSh45', 'DySh25', 'DySh45']
T_STREAM = 30
CFG_T_ROT = dict(intensity='I_common', i_halfwidth=5.0, types=[], obs_group=['const'])   # Rotation trials (Rule D)
CFG_T_SW = dict(intensity='I_common', i_halfwidth=0.0, types=[], obs_group=['const'])    # SWIFTIES trials (exact)
B3_T_CFG = dict(intensity='I_common', types=[])
STAMP = json.dumps(dict(version='T-v1.7.13', seed=SEED, P=P, ess=ESS_MIN, mh=MH_STEPS, muscles=MUSCLES_T))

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


# ================================================================ N20: transfer helpers
def shared_only(win, mapping):
    """Keep non-feature columns and the shared muscles' feature columns, renamed to the SWIFTIES muscle names."""
    ren = {c: dst + c[len(src):] for src, dst in mapping.items() for c in win.columns if c.startswith(src + '__')}
    return win[[c for c in win.columns if '__' not in c] + list(ren)].rename(columns=ren)

def predict_chunk(fit, method, conf, rows, items, base_key):
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    out = []
    for j, kw in items:
        pt, sp = predict_trials(fit, method, conf, rows, [kw], list(base_key) + [j])
        out.append((j, pt, sp))
    return out

def predict_parallel(fit, method, conf, rows, wins, base_key):
    """predict_trials over many trials in parallel; trial j uses the random-number key base_key + [j, 0]."""
    items = list(enumerate(wins))
    chunks = [items[i::max(4 * N_JOBS, 1)] for i in range(max(4 * N_JOBS, 1))]
    res = Parallel(n_jobs=N_JOBS)(delayed(predict_chunk)(fit, method, conf, rows, c, base_key) for c in chunks if c)
    by_j = {j: (pt, sp) for r in res for j, pt, sp in r}
    return (np.concatenate([by_j[j][0] for j in range(len(wins))]),
            np.concatenate([by_j[j][1] for j in range(len(wins))]))

def tkey(df):
    df = df.copy(); df['tk'] = np.round(df['t'].astype(float) * 1000).astype(np.int64); return df

def first_step_ratio(d, pt_col):
    """Median absolute log ratio of predicted endurance at the first step (t + predicted remaining) to true endurance."""
    f = d.sort_values('t').groupby(['subject', 'task']).first()
    return float(np.median(np.abs(np.log((f['t'] + f[pt_col]) / f['T_end']))))

# ================================================================ main
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Step 15 run at', datetime.datetime.now().isoformat())
    print(f'Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | scipy {scipy.__version__} | '
          f'scikit-learn {sklearn.__version__} | {platform.platform()} | {N_JOBS} CPU cores used')
    t0 = time.time()
    by_subj, glob = primary_settings('swifties')
    print('global settings (selected on Rotation, N10):', json.dumps(glob))

    # ------------------------------------------------------------ data
    trR, winR, musR = prepare('rotation', DATASETS['rotation'])
    trS, winS, musS = prepare('swifties', DATASETS['swifties'])
    missing = [m for m in SHARED if m not in musR] + [m for m in SHARED.values() if m not in musS]
    assert not missing, f'shared muscles not found: {missing}'
    trR['I_common'] = trR['intensity_mid'].astype(float); winR['I_common'] = winR['intensity_mid'].astype(float)
    trS['I_common'] = trS['intensity_actual'].astype(float); winS['I_common'] = winS['intensity_actual'].astype(float)
    poolR = trR[~trR['excluded_entirely'].astype(bool)].copy()
    wR = shared_only(winR[winR['emg_evaluable'].astype(bool)], SHARED).assign(obsgrp='all')
    wS_all = winS[winS['emg_evaluable'].astype(bool)].copy()                       # primary design (M_W2)
    wS = shared_only(wS_all[wS_all['task'].isin(SHOULDER)], {m: m for m in MUSCLES_T}).assign(obsgrp='all')
    rowsR = {k: r for k, r in zip(zip(trR['subject'], trR['task']), trR.to_dict('records'))}
    rowsS = {k: r for k, r in zip(zip(trS['subject'], trS['task']), trS.to_dict('records'))}
    sh = trS[trS['task'].isin(SHOULDER) & trS['emg_evaluable'].astype(bool)]
    print(f"\nTraining: Rotation, {poolR['subject'].nunique()} subjects, {len(poolR)} trials for the priors, "
          f"{wR.groupby(['subject', 'task']).ngroups} EMG-evaluable trials; muscles {SHARED}")
    print(f"Test: SWIFTIES shoulder tasks, {sh['subject'].nunique()} subjects, {len(sh)} EMG-evaluable trials, {len(wS)} steps")
    print(f"Intensity (% of maximum): Rotation midpoints {poolR['I_common'].min():.0f} to {poolR['I_common'].max():.0f} "
          f"(plus or minus 5); SWIFTIES shoulder actual {sh['I_common'].min():.1f} to {sh['I_common'].max():.1f}; "
          f"test trials outside {poolR['I_common'].min() - 5:.0f} to {poolR['I_common'].max() + 5:.0f}: "
          f"{int(((sh['I_common'] < poolR['I_common'].min() - 5) | (sh['I_common'] > poolR['I_common'].max() + 5)).sum())}")
    print(f"Endurance (s), median (range): Rotation {poolR['T_end'].median():.0f} ({poolR['T_end'].min():.0f} to "
          f"{poolR['T_end'].max():.0f}); SWIFTIES shoulder {sh['T_end'].median():.0f} ({sh['T_end'].min():.0f} to {sh['T_end'].max():.0f})")

    # ------------------------------------------------------------ (1) transferred methods, fitted and calibrated on Rotation
    print('\n' + '=' * 100 + '\n(1) Transferred methods: fitted and calibrated on Rotation, applied to SWIFTIES shoulder tasks\n' + '=' * 100)
    subjR = np.array(sorted(poolR['subject'].unique()))
    perm = np.random.default_rng([SEED, T_STREAM]).permutation(subjR)
    n_fit = int(round(FIT_SHARE * len(perm)))
    fit_s, cal_s = set(perm[:n_fit]), set(perm[n_fit:])
    print(f'Rotation split: {len(fit_s)} fitting subjects, {len(cal_s)} calibration subjects')
    w_fit, w_cal = wR[wR['subject'].isin(fit_s)], wR[wR['subject'].isin(cal_s)]
    fitR = Fitted(CFG_T_ROT, poolR[poolR['subject'].isin(fit_s)], w_fit, MUSCLES_T)
    fitS = Fitted(CFG_T_SW, poolR[poolR['subject'].isin(fit_s)], w_fit, MUSCLES_T)
    wc = list(w_cal.groupby(['subject', 'task'], sort=True)); wt = list(wS.groupby(['subject', 'task'], sort=True))
    cal_df = pd.concat([w for _, w in wc]); tst_df = pd.concat([w for _, w in wt])
    pr = fitS.prior(glob['M0']['R'])
    print(f"transferred prior (log F on log intensity, R = {glob['M0']['R']}): intercept {pr.beta[0]:.3f}, slope "
          f"{pr.beta[1]:.3f}, residual SD {pr.sigma:.3f}; T_cap {pr.T_cap:.0f} s; test trials longer than T_cap: "
          f"{int((sh['T_end'] > pr.T_cap).sum())}")
    tr_out = tst_df[['subject', 'task', 't']].copy()
    names = {'M': 'MT', 'B4': 'B4T', 'M0': 'M0T'}
    for mi, method in enumerate(['M', 'B4', 'M0']):
        t1 = time.time(); conf = glob[method]
        for f_ in (fitR, fitS):                                     # fit once here, so that workers reuse the fits
            f_.prior(conf['R']); yc, om = f_.obsmodel(method, conf.get('feats'), conf['R'])
            assert not yc or 'all' in om, 'pooled observation model missing'
        pc, sc = predict_parallel(fitR, method, conf, rowsR, wc, [SEED, T_STREAM, mi, 0])
        pt, st = predict_parallel(fitS, method, conf, rowsS, wt, [SEED, T_STREAM, mi, 1])
        qs = conformal_quantiles(cal_df['t'].values.astype(float), cal_df['remaining_s'].values, pc, sc)
        lo, hi = intervals(tst_df['t'].values.astype(float), pt, st, qs)
        n = names[method]
        tr_out[f'pt_{n}'], tr_out[f'lo_{n}'], tr_out[f'hi_{n}'] = pt, lo, hi
        print(f'  {n}: {len(wc)} calibration trials, {len(wt)} test trials | {(time.time() - t1) / 60:.1f} min')
    # B3_T
    t1 = time.time()
    feat_cols = sorted(f'{m}__{f}' for m in MUSCLES_T for f in ['rel_rms', 'mnf', 'mdf', 'log_fi'])
    srt = lambda w: w.sort_values(['subject', 'task', 't']).reset_index(drop=True)
    wf_, wc_, wt_ = srt(w_fit), srt(cal_df), srt(tst_df)
    assert (wt_[['subject', 'task', 't']].values == tst_df[['subject', 'task', 't']].values).all()
    b3 = HistGradientBoostingRegressor(**B3_PARAMS).fit(b3_matrix(wf_, B3_T_CFG, feat_cols, {}), L1(wf_['remaining_s'].values))
    pcb = np.maximum(np.exp(b3.predict(b3_matrix(wc_, B3_T_CFG, feat_cols, {}))) - 1.0, 0.0)
    ptb = np.maximum(np.exp(b3.predict(b3_matrix(wt_, B3_T_CFG, feat_cols, {}))) - 1.0, 0.0)
    qs = conformal_quantiles(wc_['t'].values.astype(float), wc_['remaining_s'].values, pcb, np.ones_like(pcb))
    lo, hi = intervals(wt_['t'].values.astype(float), ptb, np.ones_like(ptb), qs)
    tr_out['pt_B3T'], tr_out['lo_B3T'], tr_out['hi_B3T'] = ptb, lo, hi
    print(f'  B3T: {len(feat_cols)} EMG features | {(time.time() - t1) / 60:.1f} min')

    # ------------------------------------------------------------ (2) M_W2: within SWIFTIES, primary design, two muscles
    print('\n' + '=' * 100 + '\n(2) M_W2: M within SWIFTIES (primary folds, settings and streams), two shared muscles\n' + '=' * 100)
    cfgS = DATASETS['swifties']
    poolS = trS[~trS['excluded_entirely'].astype(bool)].copy()
    subjects = sorted(wS_all['subject'].unique())
    mp = pd.read_csv(f'{BASE}/results/m_predictions_swifties.csv.gz')
    _, chk = run_fold_m('swifties', cfgS, 0, subjects[0], poolS, wS_all, musS, rowsS, glob)
    j = chk.merge(mp[['subject', 'task', 't', 'pt_M', 'lo_M', 'hi_M']], on=['subject', 'task', 't'])
    dmax = float(np.max(np.abs(j[['pt', 'lo', 'hi']].values - j[['pt_M', 'lo_M', 'hi_M']].values)))
    ok = len(j) == len(chk) and dmax < 1e-6
    print(f'  code check (fold 0, all {len(musS)} primary muscles): {len(j)} of {len(chk)} steps matched, largest difference '
          f'{dmax:.2e} s -> {"PASSED" if ok else "FAILED"}')
    assert ok, 'M_W2 code check failed; results not used'
    done, todo = {}, []
    for k, s in enumerate(subjects):
        fp = f'{PARTS}/mw2_fold{k:02d}.pkl'
        if os.path.exists(fp):
            part = pd.read_pickle(fp)
            if part.get('stamp') == STAMP:
                done[k] = part['pred']; continue
        todo.append((k, s))
    t1 = time.time()
    jobs = (delayed(run_fold_m)('swifties', cfgS, k, s, poolS, wS_all, MUSCLES_T, rowsS, glob) for k, s in todo)
    for k, fp_ in Parallel(n_jobs=N_JOBS, return_as='generator_unordered')(jobs):
        pd.to_pickle(dict(stamp=STAMP, pred=fp_), f'{PARTS}/mw2_fold{k:02d}.pkl'); done[k] = fp_
    mw2 = pd.concat([done[k] for k in sorted(done)], ignore_index=True)
    mw2 = mw2[mw2['task'].isin(SHOULDER)].drop(columns='fold').rename(columns={'pt': 'pt_MW2', 'lo': 'lo_MW2', 'hi': 'hi_MW2'})
    print(f'  {len(todo)} folds computed, {len(subjects) - len(todo)} resumed | {(time.time() - t1) / 60:.1f} min')

    # ------------------------------------------------------------ (3) evaluation on the primary SWIFTIES shoulder steps
    print('\n' + '=' * 100 + '\n(3) Results on SWIFTIES shoulder trials (exploratory)\n' + '=' * 100)
    pred = tkey(tr_out).merge(tkey(mw2).drop(columns='t'), on=['subject', 'task', 'tk'], how='inner', validate='one_to_one')
    assert len(pred) == len(tr_out) == len(mw2), 'transfer and M_W2 predictions do not cover the same steps'
    pred.drop(columns='tk').to_csv(f'{BASE}/results/transfer_predictions_swifties.csv.gz', index=False, compression='gzip')
    prim = load('swifties'); prim = prim[prim['task'].isin(SHOULDER)]
    d = tkey(prim).merge(pred.drop(columns='t'), on=['subject', 'task', 'tk'], how='inner', validate='one_to_one')
    assert len(d) == len(prim) == len(pred), 'transfer predictions do not cover the primary shoulder test steps'
    TM = ['MT', 'B4T', 'M0T', 'B3T', 'MW2']; CTX = ['B1', 'M0', 'M', 'B4', 'B3']
    print(f'  {d.subject.nunique()} subjects, {d.groupby(["subject", "task"]).ngroups} trials, {len(d)} steps')
    print('  coverage of the 90% intervals over all steps (95% CI, transferred and M_W2):')
    covs = {}
    for c_i, m in enumerate(TM):
        cv = coverage_test(d, m, np.random.default_rng([SEED, T_STREAM, 9, c_i])); covs[m] = cv
        print(f"    {m:4s} {cv['coverage']:.3f} ({cv['ci_lo']:.3f} to {cv['ci_hi']:.3f}); subjects at 0.80 or more "
              f"{cv['share_subjects_cov_ge_080']:.0%}")
    print('    primary, same trials: ' + ', '.join(
        f"{m} {((d.remaining_s >= d[f'lo_{m}']) & (d.remaining_s <= d[f'hi_{m}'])).mean():.3f}" for m in CTX))
    print('  mean interval width over all steps (s): ' + ', '.join(f"{m} {(d[f'hi_{m}'] - d[f'lo_{m}']).mean():.1f}" for m in TM + CTX))
    print(f"  endurance predicted at the first step, median absolute log ratio to the truth: M0T "
          f"{first_step_ratio(d, 'pt_M0T'):.3f}, primary M0 {first_step_ratio(d, 'pt_M0'):.3f}, primary B1 {first_step_ratio(d, 'pt_B1'):.3f}")
    tests = []
    pairs = [('MT', 'M0T'), ('B3T', 'M0T'), ('B4T', 'M0T'), ('MT', 'MW2')]
    for c_i, ck in enumerate(['frac_0.3', 'frac_0.7']):
        cp = checkpoint_rows(d, ck)
        mae = {m: float(np.abs(cp[f'pt_{m}'] - cp['remaining_s']).groupby(cp['subject']).mean().mean()) for m in TM + CTX}
        print(f"\n  {ck} ({len(cp)} trials): subject-level MAE (s): " + ', '.join(f'{m} {mae[m]:.1f}' for m in TM) +
              ' | primary, same trials: ' + ', '.join(f'{m} {mae[m]:.1f}' for m in CTX))
        for q, (a, b_) in enumerate(pairs):
            r = paired_test(cp, a, b_, 'ae', np.random.default_rng([SEED, T_STREAM, c_i, q]))
            tests.append(dict(checkpoint=ck, comparison=f'{a} vs {b_}', **r,
                              **{f'coverage_{m}': covs[m]['coverage'] for m in TM},
                              **{f'coverage_{m}_lo': covs[m]['ci_lo'] for m in TM},
                              **{f'coverage_{m}_hi': covs[m]['ci_hi'] for m in TM},
                              **{f'MAE_{m}': v for m, v in mae.items()}))
            print(f"    {a} vs {b_}: mean difference {r['mean_diff']:+.2f} s (95% CI {r['mean_diff_lo']:+.2f} to "
                  f"{r['mean_diff_hi']:+.2f}) | better in {r['subjects_a_better']}/{r['n_subjects']} | p = {r['p']:.4f}")
    pd.DataFrame(tests).to_csv(f'{BASE}/results/transfer_tests.csv', index=False)

    # ------------------------------------------------------------ (4) observation models: Rotation against SWIFTIES shoulder
    print('\n' + '=' * 100 + '\n(4) Observation models fitted on all Rotation trials and on all SWIFTIES shoulder trials (descriptive)\n' + '=' * 100)
    R_ = glob['M']['R']; yc = ycols_for('M', glob['M']['feats'], MUSCLES_T)
    rows = []
    for name, w in [('Rotation', wR), ('SWIFTIES shoulder', wS)]:
        beta, muc, s2, tau2 = fit_obs(w, yc, R_, 'obsgrp')['all']
        for c, b_, m_, s_, t_ in zip(yc, beta, muc, s2, tau2):
            rows.append(dict(data=name, channel=c, beta=b_, mu_c=m_, tau=np.sqrt(t_), s=np.sqrt(s_), beta_over_s=b_ / np.sqrt(s_)))
    sl = pd.DataFrame(rows)
    rot, swi = sl[sl.data == 'Rotation'].set_index('channel'), sl[sl.data == 'SWIFTIES shoulder'].set_index('channel')
    sl['level_offset_z'] = sl['channel'].map((swi['mu_c'] - rot['mu_c']) / rot['tau'])
    sl.to_csv(f'{BASE}/results/transfer_obs_slopes.csv', index=False)
    print('  beta: change of the feature from the start to exhaustion; mu_c, tau: mean and SD of the trial intercepts; s: window noise;')
    print('  beta/s: signal to noise per window; level offset: (SWIFTIES mu_c - Rotation mu_c) / Rotation tau, the shift in a')
    print('  feature\'s starting level that the transferred model must read as noise or as fatigue progress')
    print(sl.pivot(index='channel', columns='data', values=['beta', 'mu_c', 'tau', 's', 'beta_over_s']).round(3).to_string())
    print('  level offset (SD of Rotation intercepts): ' + ', '.join(f'{c} {v:+.2f}' for c, v in
                                                            ((swi['mu_c'] - rot['mu_c']) / rot['tau']).items()))
    print(f'\nTotal {(time.time() - t0) / 60:.1f} min')
    print('saved: results/transfer_predictions_swifties.csv.gz, transfer_tests.csv, transfer_obs_slopes.csv')
print(f'\nSaved full output to {LOG_PATH}')
