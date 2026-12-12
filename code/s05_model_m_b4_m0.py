# ===== Step 5: Proposed method M (three-compartment model + particle filter on sEMG), B4 (same model on self-report),
#        and M0 (same model, no observations), leave-one-subject-out with nested tuning and split-conformal intervals =====
# Analysis Plan v1.5, Section 6 and notes N8 to N11 (written before this code was run on real data). Folds and fit/calibration splits are identical to Step 4.
# Reads  Drive/fatigue_data/features/{dataset}_trials.csv, {dataset}_windows.csv.gz,
#        Drive/fatigue_data/results/baselines_predictions_{dataset}.csv.gz (B1 only, for the comparison table)
# Writes Drive/fatigue_data/results/m_predictions_{dataset}.csv.gz, m_checkpoints.csv, m_summary.csv, m_tuning.csv
# Log:   Drive/fatigue_data/logs/model_m.txt

import os, re, sys, json, time, datetime, platform, contextlib, traceback, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from joblib import Parallel, delayed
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
LOG_PATH = f'{BASE}/logs/model_m.txt'
PARTS = f'{BASE}/results/m_parts'      # finished folds are saved here, so an interrupted run resumes
os.makedirs(PARTS, exist_ok=True)
N_JOBS = os.cpu_count() or 1

SEED = 20261202
ALPHA, FIT_SHARE, N_BINS, MIN_BIN, SPREAD_FLOOR = 0.10, 0.70, 10, 30, 0.05     # as Step 4 (N6)
FRACS = [round(0.1 * k, 1) for k in range(1, 10)]
FIXED_T = [10, 20, 30, 60]
P, ESS_MIN, MH_STEPS = 2000, 1000, 2                                          # Section 6, N9
TUNE_FRACS = [0.2, 0.3, 0.4]                                                   # N10
GRID_R = [0.0005, 0.0015, 0.0045]                                              # N10, per second
GRID_FEATS = ['spec', 'spec_amp', 'all']                                       # N8
GRID_KAPPA_EMG = [2, 8, 32]                                                    # N9
GRID_KAPPA_REP = [1, 4, 16]                                                    # N9
DATASETS = {
    'rotation':  dict(intensity='intensity_mid', i_halfwidth=5.0, types=['direction'], obs_group=['direction'],
                      rep_val='borg', rep_time='t_borg', rep_event='new_time'),
    'swifties':  dict(intensity='intensity_actual', i_halfwidth=0.0, types=['joint', 'mode'], obs_group=['joint', 'mode'],
                      rep_val='borg', rep_time='t_borg', rep_event='new_time'),
    'cerqueira': dict(intensity=None, i_halfwidth=0.0, types=['task'], obs_group=['agonist'],
                      rep_val='level', rep_time='t_lab', rep_event='value_change'),
}
FEATSETS = {'spec': ['mnf', 'log_fi'], 'spec_amp': ['mnf', 'log_fi', 'log_rel_rms'],
            'all': ['mnf', 'mdf', 'log_fi', 'log_rel_rms']}

STAMP = json.dumps(dict(version='M-v1.5', seed=SEED, P=P, ess=ESS_MIN, mh=MH_STEPS, tune=TUNE_FRACS, R=GRID_R,
                        feats=GRID_FEATS, fs=FEATSETS, ke=GRID_KAPPA_EMG, kr=GRID_KAPPA_REP, ds=DATASETS))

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

def wquant(x, w, qs):
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    c /= w.sum()
    return np.interp(qs, c, x)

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

def configs(method):
    if method == 'M':
        return [dict(R=R, feats=f, kappa=k) for R in GRID_R for f in GRID_FEATS for k in GRID_KAPPA_EMG]
    if method == 'B4':
        return [dict(R=R, kappa=k) for R in GRID_R for k in GRID_KAPPA_REP]
    return [dict(R=R) for R in GRID_R]

def inner_errors(cfg, tr_pool_all, w_ev_all, muscles, subjects, trial_rows, rng_key, h_i):
    """Inner held-out subject h: subject-level MAE (s) averaged over the tuning checkpoints, for every setting."""
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    h = subjects[h_i]
    keep = [s_ for s_ in subjects if s_ != h]
    fit = Fitted(cfg, tr_pool_all[tr_pool_all['subject'].isin(keep)], w_ev_all[w_ev_all['subject'].isin(keep)], muscles)
    wins = list(w_ev_all[w_ev_all['subject'] == h].groupby(['subject', 'task'], sort=True))
    res = {}
    for mi, m in enumerate(['M', 'B4', 'M0']):
        for ci, conf in enumerate(configs(m)):
            pt, _ = predict_trials(fit, m, conf, trial_rows, wins, list(rng_key) + [h_i, ci, mi], t_stop_frac=max(TUNE_FRACS))
            sub_err, off = [], 0
            for key, w in wins:
                T = w['T_end'].iloc[0]; tt = w['t'].values; p_ = pt[off:off + len(w)]; off += len(w)
                e = []
                for f in TUNE_FRACS:
                    i = int(np.argmin(np.abs(tt - f * T)))
                    if abs(tt[i] - f * T) <= 1.0 and not np.isnan(p_[i]):
                        e.append(abs(p_[i] - (T - tt[i])))
                if e: sub_err.append(np.mean(e))
            res[(m, ci)] = float(np.mean(sub_err)) if sub_err else np.nan
    return res

def tune(cfg, tr_pool_all, w_ev_all, muscles, subjects, trial_rows, rng_key, n_jobs=1):
    """Inner leave-one-subject-out over the given subjects; criterion = subject-level MAE (s) averaged over
    the 20, 30 and 40% checkpoints (N10). Returns chosen setting per method and the full score table."""
    args = (cfg, tr_pool_all, w_ev_all, muscles, subjects, trial_rows, rng_key)
    if n_jobs == 1:
        per = [inner_errors(*args, h_i) for h_i in range(len(subjects))]
    else:
        per = Parallel(n_jobs=n_jobs)(delayed(inner_errors)(*args, h_i) for h_i in range(len(subjects)))
    chosen, table = {}, []
    for m in ['M', 'B4', 'M0']:
        scores = []
        for ci in range(len(configs(m))):
            v = [r[(m, ci)] for r in per if not np.isnan(r[(m, ci)])]
            scores.append(float(np.mean(v)) if v else np.inf)
        best = int(np.argmin(scores))
        chosen[m] = configs(m)[best]
        for ci, sc in enumerate(scores):
            table.append(dict(method=m, config=json.dumps(configs(m)[ci]), criterion_s=sc, selected=ci == best))
    return chosen, table

def run_fold(ds, ds_i, cfg, k, s_test, subjects, pool, w_ev, muscles, trial_rows, global_conf):
    """One outer fold: (Rotation) nested tuning, fit on fitting subjects, calibrate on calibration subjects, test."""
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    train_subj = np.array(sorted(set(pool['subject'].unique()) - {s_test}))
    perm = np.random.default_rng([SEED, k]).permutation(train_subj)
    n_fit = int(round(FIT_SHARE * len(perm)))
    fit_s, cal_s = set(perm[:n_fit]), set(perm[n_fit:])
    assert s_test not in fit_s and s_test not in cal_s and not (fit_s & cal_s)
    tab = []
    if ds == 'rotation':
        inner = sorted(s_ for s_ in fit_s if s_ in set(subjects))
        conf, tab = tune(cfg, pool[pool['subject'].isin(fit_s)], w_ev[w_ev['subject'].isin(fit_s)], muscles,
                         inner, trial_rows, [SEED, ds_i, 1, k])
        for r in tab: r.update(dataset=ds, fold=k)
    else:
        conf = global_conf
    fit = Fitted(cfg, pool[pool['subject'].isin(fit_s)], w_ev[w_ev['subject'].isin(fit_s)], muscles)
    wc = list(w_ev[w_ev['subject'].isin(cal_s)].groupby(['subject', 'task'], sort=True))
    wt = list(w_ev[w_ev['subject'] == s_test].groupby(['subject', 'task'], sort=True))
    cal_df = pd.concat([w for _, w in wc]); tst_df = pd.concat([w for _, w in wt])
    fold_pred = tst_df[['subject', 'task', 't', 'T_end', 'remaining_s', 'elapsed_frac']].copy()
    fold_pred['fold'] = k
    for mi, m in enumerate(METHODS):
        pc, sc = predict_trials(fit, m, conf[m], trial_rows, wc, [SEED, ds_i, 2, k, mi, 0])
        pt, st = predict_trials(fit, m, conf[m], trial_rows, wt, [SEED, ds_i, 2, k, mi, 1])
        qs = conformal_quantiles(cal_df['t'].values.astype(float), cal_df['remaining_s'].values, pc, sc)
        lo, hi = intervals(tst_df['t'].values.astype(float), pt, st, qs)
        fold_pred[f'pt_{m}'], fold_pred[f'lo_{m}'], fold_pred[f'hi_{m}'] = pt, lo, hi
        fold_pred[f'spread_{m}'] = st
    fold_pred['config'] = json.dumps(conf)
    return k, fold_pred, tab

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

def checkpoints(pred):
    rows, keep = [], [k for k in pred.columns if k.startswith(('pt_', 'lo_', 'hi_'))]
    for (subj, task), g in pred.groupby(['subject', 'task'], sort=False):
        T, tt = g['T_end'].iloc[0], g['t'].values
        targets = [(f'frac_{f:.1f}', f * T, 1.0) for f in FRACS] + [(f'time_{ft}s', float(ft), 0.5) for ft in FIXED_T if T > ft]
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
                            coverage_subject_min=subj['cov'].min(), width_mean_s=d['w'].mean(), winkler_mean=d['wk'].mean()))
    return pd.DataFrame(out)

# ================================================================ main
METHODS = ['M', 'B4', 'M0']
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Model M run at', datetime.datetime.now().isoformat())
    print('Settings:', json.dumps(dict(seed=SEED, P=P, ess_min=ESS_MIN, mh_steps=MH_STEPS, tune_fracs=TUNE_FRACS,
                                       grid_R=GRID_R, grid_feats=GRID_FEATS, featsets=FEATSETS,
                                       grid_kappa_emg=GRID_KAPPA_EMG, grid_kappa_rep=GRID_KAPPA_REP)))
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '|', platform.platform(),
          f'| {N_JOBS} CPU cores used')
    all_cp, all_sum, tuning_rows = [], [], []
    global_conf = None
    for ds_i, (ds, cfg) in enumerate(DATASETS.items()):
        try:
            t0 = time.time()
            print('\n' + '=' * 100 + f'\n{ds.upper()}\n' + '=' * 100)
            trials, win, muscles = prepare(ds, cfg)
            trials['key'] = list(zip(trials['subject'], trials['task']))
            trial_rows = {k: r for k, r in zip(trials['key'], trials.to_dict('records'))}
            pool = trials[~trials['excluded_entirely'].astype(bool)].copy()
            w_ev = win[win['emg_evaluable'].astype(bool)].copy()
            subjects = sorted(w_ev['subject'].unique())
            print(f'  muscles {muscles} | EMG-evaluable windows {len(w_ev)} | test subjects {len(subjects)} | '
                  f'self-report events {int(w_ev["rep_obs"].notna().sum())}')
            if ds == 'rotation':
                gpath = f'{PARTS}/rotation_global.json'
                saved = json.load(open(gpath)) if os.path.exists(gpath) else None
                if saved and saved.get('stamp') == STAMP:
                    global_conf, tab = saved['conf'], saved['table']
                    print('  global tuning loaded from a previous run with identical settings')
                else:
                    print(f'  global tuning on all Rotation subjects (used unchanged for SWIFTIES and Cerqueira, N10), '
                          f'{N_JOBS} parallel workers ...', flush=True)
                    global_conf, tab = tune(cfg, pool, w_ev, muscles, subjects, trial_rows, [SEED, ds_i, 1, 999], N_JOBS)
                    for r in tab: r.update(dataset=ds, fold='global')
                    json.dump(dict(stamp=STAMP, conf=global_conf, table=tab), open(gpath, 'w'))
                tuning_rows += tab
                print('  global selection:', json.dumps(global_conf), f'({(time.time() - t0) / 60:.1f} min)', flush=True)
            done, todo = {}, []
            for k, s_test in enumerate(subjects):
                fp = f'{PARTS}/{ds}_fold{k:02d}.pkl'
                if os.path.exists(fp):
                    part = pd.read_pickle(fp)
                    if part.get('stamp') == STAMP:
                        done[k] = part; continue
                todo.append((k, s_test))
            if done:
                print(f'  {len(done)} folds loaded from a previous run with identical settings', flush=True)
            jobs = (delayed(run_fold)(ds, ds_i, cfg, k, s_test, subjects, pool, w_ev, muscles, trial_rows, global_conf)
                    for k, s_test in todo)
            for k, fold_pred, tab in Parallel(n_jobs=N_JOBS, return_as='generator_unordered')(jobs):
                part = dict(stamp=STAMP, pred=fold_pred, tab=tab)
                pd.to_pickle(part, f'{PARTS}/{ds}_fold{k:02d}.pkl')
                done[k] = part
                print(f'  fold {len(done)}/{len(subjects)} done ({(time.time() - t0) / 60:.1f} min)', flush=True)
            preds = [done[k]['pred'] for k in sorted(done)]
            for k in sorted(done):
                tuning_rows += done[k]['tab']
            pred = pd.concat(preds, ignore_index=True)
            pred.to_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz', index=False, compression='gzip')
            if ds == 'rotation':
                sel = pd.Series([json.dumps(json.loads(c)['M']) for c in pred.groupby('fold')['config'].first()])
                print('\n  M configuration selected per outer fold (count):')
                print(sel.value_counts().to_string())
            show_methods = list(METHODS)
            bp = f'{BASE}/results/baselines_predictions_{ds}.csv.gz'
            if os.path.exists(bp):
                b = pd.read_csv(bp)[['subject', 'task', 't', 'pt_B1', 'lo_B1', 'hi_B1']]
                pred = pred.merge(b, on=['subject', 'task', 't'], how='left', validate='one_to_one')
                show_methods.append('B1')
            cp = checkpoints(pred); cp.insert(0, 'dataset', ds)
            sm = summarise(cp, show_methods); sm.insert(0, 'dataset', ds)
            all_cp.append(cp); all_sum.append(sm[sm.method.isin(METHODS)])
            show = sm[sm.checkpoint.isin(['frac_0.1', 'frac_0.3', 'frac_0.5', 'frac_0.7', 'frac_0.9'])]
            with pd.option_context('display.width', 250, 'display.max_columns', 20):
                print('\n  Subject-level MAE of remaining time (s):')
                print(show.pivot(index='method', columns='checkpoint', values='MAE_s_subject_mean').round(1).to_string())
                print('\n  Subject-level MAE of log remaining time:')
                print(show.pivot(index='method', columns='checkpoint', values='MAE_log_subject_mean').round(3).to_string())
                print('\n  Coverage of 90% intervals (pooled):')
                print(show.pivot(index='method', columns='checkpoint', values='coverage_pooled').round(3).to_string())
                print('\n  Mean interval width (s):')
                print(show.pivot(index='method', columns='checkpoint', values='width_mean_s').round(1).to_string())
            print('  Overall pooled coverage across all test steps: ' + ', '.join(
                f'{m} {((pred.remaining_s >= pred[f"lo_{m}"]) & (pred.remaining_s <= pred[f"hi_{m}"])).mean():.3f}'
                for m in show_methods))
            print(f'  runtime {(time.time() - t0) / 60:.1f} min')
        except Exception:
            traceback.print_exc(file=sys.stdout)
    if all_cp:
        pd.concat(all_cp).to_csv(f'{BASE}/results/m_checkpoints.csv', index=False)
        pd.concat(all_sum).to_csv(f'{BASE}/results/m_summary.csv', index=False)
        pd.DataFrame(tuning_rows).to_csv(f'{BASE}/results/m_tuning.csv', index=False)
        print('\nsaved: results/m_predictions_{dataset}.csv.gz, m_checkpoints.csv, m_summary.csv, m_tuning.csv')
print(f'\nSaved full output to {LOG_PATH}')
