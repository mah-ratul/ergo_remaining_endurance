# ===== Step 12: (A) raw-file check for S7, (B) sensitivity analysis S4, (C) re-rounding test of D1 =====
# Analysis Plan v1.7.6 addendum, N15 to N17 (written before this code was run on real data).
# (A) lists the MVC recordings available in each dataset, so that S7 can be specified before it is run.
# (B) S4: SWIFTIES Borg ratings removed by Rules B and B2 are corrected or restored, and B4 is re-run.
# (C) D1: SWIFTIES EMG re-rounded to coarser steps; change in every feature, by amplitude in rounding steps.
# Reads  Drive/fatigue_data/raw/*, features/swifties_*, results/{baselines,m}_predictions_swifties.csv.gz
# Writes Drive/fatigue_data/results/s4_*.csv(.gz), d1_rerounding.csv, logs/mvc_inventory.csv
# Log:   Drive/fatigue_data/logs/step12.txt

import os, re, io, sys, json, time, zipfile, hashlib, datetime, platform, contextlib, traceback, warnings
import numpy as np, pandas as pd
import scipy
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi, welch
from scipy.stats import norm, wilcoxon, rankdata
from joblib import Parallel, delayed
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
    ROT_LOCAL, SW_LOCAL = '/content/data/rotation', '/content/data/swifties'
else:
    BASE = os.environ.get('FE_BASE', './base')
    ROT_LOCAL = os.environ.get('FE_ROT_LOCAL', './rotation')
    SW_LOCAL = os.environ.get('FE_SW_LOCAL', './swifties')
LOG_PATH = f'{BASE}/logs/step12.txt'
PARTS = f'{BASE}/results/s4_parts'
os.makedirs(PARTS, exist_ok=True)
N_JOBS = os.cpu_count() or 1
ROT_ZIP, SW_ZIP, CQ_ZIP = f'{BASE}/raw/WSD4FEDSRM.zip', f'{BASE}/raw/SWIFTIES_EMG_and_SubjectData.zip', \
                          f'{BASE}/raw/Cerqueira_sEMG_data.zip'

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
DS_INDEX = {ds: i for i, ds in enumerate(DATASETS)}
N_BOOT = 10000
SW_TASKS = ['StSh25', 'StSh45', 'DySh25', 'DySh45', 'StEl25', 'StEl45', 'DyEl25', 'DyEl45']
SW_MUSCLES = ['Del', 'Trap', 'Bicep', 'Tricep']
SIG = dict(fs=1000.0, band=(20.0, 400.0), order=4, notch_base=50.0, notch_q=30.0, win_s=2.0, step_s=1.0,
           baseline_s=5.0, nperseg=512, noverlap=256)                       # Section 5 (frozen), SWIFTIES
SW_STEP = 0.0001                                                             # stored resolution of SWIFTIES EMG
D1_FACTORS = [3, 10, 30]                                                     # N17: coarser steps, multiples of SW_STEP
D1_BINS = [0, 3, 10, 30, np.inf]                                             # N17: RMS in units of the coarser step
STAMP = json.dumps(dict(version='S4-v1.7.6', seed=SEED, P=P, ess=ESS_MIN, mh=MH_STEPS, ds=DATASETS))

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x); st.flush()
    def flush(self):
        for st in self.s: st.flush()

def md5(path, chunk=2 ** 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

def sub_label(x):
    return f"Sub{int(float(str(x).strip().replace('Sub', '')))}"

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


# ================================================================ signal processing (identical to the feature extraction)
def design_filters(fs, band, order, notch_base, q):
    sos = [butter(order, band, btype='bandpass', fs=fs, output='sos')]
    f = notch_base
    while f < band[1]:
        b, a = iirnotch(f, q, fs=fs)
        sos.append(tf2sos(b, a))
        f += notch_base
    return np.vstack(sos)

def causal_filter(x, sos):
    zi = sosfilt_zi(sos) * x[0]
    y, _ = sosfilt(sos, x, zi=zi)
    return y

def window_features(y, fs, win_s, step_s, baseline_s, band, nperseg, noverlap):
    W, S = int(round(win_s * fs)), int(round(step_s * fs))
    n_win = (len(y) - W) // S + 1
    if n_win <= 0:
        return None
    idx = np.arange(W)[None, :] + S * np.arange(n_win)[:, None]
    seg = y[idx]
    t_end = (W + S * np.arange(n_win)) / fs
    rms = np.sqrt(np.mean(seg ** 2, axis=1))
    csq = np.concatenate([[0.0], np.cumsum(y ** 2)])
    nb = np.minimum(np.round(np.minimum(t_end, baseline_s) * fs).astype(int), len(y))
    base = np.sqrt(csq[nb] / nb)
    rel_rms = rms / np.where(base > 0, base, np.nan)
    f, Pw = welch(seg, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=-1)
    m = (f >= band[0]) & (f <= band[1])
    f, Pw = f[m], Pw[:, m]
    tot = Pw.sum(axis=1)
    mnf = (Pw * f).sum(axis=1) / tot
    cum = np.cumsum(Pw, axis=1)
    mdf = f[np.argmax(cum >= 0.5 * tot[:, None], axis=1)]
    fi = (Pw * f ** -1.0).sum(axis=1) / (Pw * f ** 5.0).sum(axis=1)
    return dict(t=t_end, rms=rms, rel_rms=rel_rms, mnf=mnf, mdf=mdf, log_fi=np.log10(fi))

# ================================================================ S4 (N16)
def clean_flags(vals):
    """Rules B and B2 exactly as in the feature extraction; returns the indices each rule removed."""
    v = np.array(vals, dtype=float).copy(); rb, rb2 = [], []
    for i, x in enumerate(v):
        if np.isfinite(x) and not (6 <= x <= 20):
            rb.append(i); v[i] = np.nan
    fin = np.where(np.isfinite(v))[0]
    for k in range(1, len(fin) - 1):
        a, b, c = v[fin[k - 1]], v[fin[k]], v[fin[k + 1]]
        if a - b > 3 and c >= a:
            rb2.append(fin[k]); v[fin[k]] = np.nan
    return rb, rb2

def s4_candidates(x):
    """Intended values for a rating outside 6 to 20: delete one digit, or divide by 10 (N16)."""
    c = set()
    if np.isfinite(x) and x > 20 and float(x).is_integer():
        s = str(int(x))
        for i in range(len(s)):
            if s[:i] + s[i + 1:]:
                c.add(float(s[:i] + s[i + 1:]))
        c.add(x / 10.0)
    return sorted(v for v in c if 6 <= v <= 20 and float(v).is_integer())

def s4_values(times, vals):
    """Rule B values: corrected to the value divided by 10 when that lies between the neighbouring valid ratings (plus
    or minus 1), otherwise to the only digit-deletion candidate that does; otherwise left missing. Rule B2 values: restored to the reported value. Returns values and a change log."""
    v = np.array(vals, dtype=float)
    rb, rb2 = clean_flags(v)
    out = v.copy(); log = []
    ok = np.array([np.isfinite(x) and 6 <= x <= 20 for x in v])
    for i in rb:
        prev = next((v[j] for j in range(i - 1, -1, -1) if ok[j]), 6.0)
        nxt = next((v[j] for j in range(i + 1, len(v)) if ok[j]), 20.0)
        lo, hi = min(prev, nxt) - 1, max(prev, nxt) + 1
        good = [c for c in s4_candidates(v[i]) if lo <= c <= hi]
        if v[i] / 10.0 in good:                           # an extra trailing digit 0 (e.g. 130 for 13) is preferred
            out[i] = v[i] / 10.0
        else:
            out[i] = good[0] if len(good) == 1 else np.nan
        log.append(dict(time_s=times[i], reported=v[i], rule='B', s4_value=out[i], candidates=json.dumps(s4_candidates(v[i])),
                        previous=prev, next=nxt))
    for i in rb2:
        out[i] = v[i]
        log.append(dict(time_s=times[i], reported=v[i], rule='B2', s4_value=v[i], candidates='[]', previous=np.nan, next=np.nan))
    return out, log

def rep_obs_column(win, cfg):
    v, tr_ = win[cfg['rep_val']].astype(float), win[cfg['rep_time']].astype(float)
    key = win['subject'] + '|' + win['task']
    first = key != key.shift()
    ev = v.notna() & (first | (tr_ != tr_.shift()))
    return np.where(ev, v, np.nan)

def run_fold_b4(ds, cfg, k, s_test, pool, w_ev, muscles, trial_rows, conf):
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
    pc, sc = predict_trials(fit, 'B4', conf['B4'], trial_rows, wc, [SEED, ds_i, 2, k, 1, 0])   # B4 stream of Step 5
    pt, st = predict_trials(fit, 'B4', conf['B4'], trial_rows, wt, [SEED, ds_i, 2, k, 1, 1])
    lo, hi = intervals(tst_df['t'].values.astype(float), pt, st,
                       conformal_quantiles(cal_df['t'].values.astype(float), cal_df['remaining_s'].values, pc, sc))
    out = tst_df[['subject', 'task', 't', 'T_end', 'remaining_s']].copy()
    out['pt_B4s4'], out['lo_B4s4'], out['hi_B4s4'], out['fold'] = pt, lo, hi, k
    return k, out

# ================================================================ main
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Step 12 run at', datetime.datetime.now().isoformat())
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '| scipy',
          scipy.__version__, '|', platform.platform(), f'| {N_JOBS} CPU cores used')

    # ------------------------------------------------------------ (A) MVC inventory
    print('\n' + '=' * 100 + '\n(A) MVC recordings available in each dataset (for specifying S7)\n' + '=' * 100)
    inv = []
    pat = re.compile(r'mvc|mvic|max', re.I)
    def describe(name, raw, source):
        row = dict(source=source, path=name, bytes=len(raw))
        try:
            df = pd.read_csv(io.BytesIO(raw), nrows=200000)
            row.update(columns=json.dumps([str(c) for c in df.columns][:12]), n_rows=len(df))
            tcol = next((c for c in df.columns if str(c).strip().lower() in ('time', 't', 'time_s', 'timestamp')), None)
            if tcol is not None and len(df) > 10:
                dt = np.diff(pd.to_numeric(df[tcol], errors='coerce').values[:1000])
                row['median_dt'] = float(np.nanmedian(dt))
            row['head'] = df.head(2).to_string(index=False).replace('\n', ' || ')[:300]
        except Exception as e:
            row['error'] = str(e)[:120]
        return row
    try:
        try:
            with zipfile.ZipFile(ROT_ZIP) as z:
                names = z.namelist()
                tops = sorted({'/'.join(n.split('/')[:3]) for n in names})
                print(f'  Rotation archive: {len(names)} entries; first-level folders: {tops[:15]}')
                hits = [n for n in names if pat.search(n) and not n.endswith('/')]
                print(f'  Rotation entries matching MVC/MVIC/max: {len(hits)}')
                for n in hits[:20]: print('    ', n)
                for n in hits[:3]: inv.append(describe(n, z.read(n), 'rotation'))
                subj = sorted({n for n in names if '/Subject 1/' in n and not n.endswith('/')})
                print(f'  Rotation files of "Subject 1" (all tasks): {len(subj)}; examples: {subj[:12]}')
        except FileNotFoundError:
            print('  Rotation archive not found at', ROT_ZIP)
        try:
            with zipfile.ZipFile(SW_ZIP) as z:
                names = z.namelist()
                hits = [n for n in names if pat.search(n) and not n.endswith('/')]
                print(f'\n  SWIFTIES archive: {len(names)} entries; matching MVC/MVIC/max: {len(hits)}')
                for n in hits[:20]: print('    ', n)
                for n in hits[:3]: inv.append(describe(n, z.read(n), 'swifties'))
                s1 = sorted(n for n in names if re.search(r'/Sub1/', n) and not n.endswith('/'))
                print(f'  SWIFTIES files of Sub1: {s1[:25]}')
                print(f'  SWIFTIES Subject_Data files: {sorted(n for n in names if "Subject_Data/" in n and n.endswith(".csv"))[:25]}')
        except FileNotFoundError:
            print('  SWIFTIES archive not found at', SW_ZIP)
        try:
            with zipfile.ZipFile(CQ_ZIP) as Z:
                inner = sorted(n for n in Z.namelist() if n.endswith('.zip'))
                with zipfile.ZipFile(io.BytesIO(Z.read(inner[0]))) as iz:
                    mv = [n for n in iz.namelist() if '/MVC/' in n and not n.endswith('/')]
                    print(f'\n  Cerqueira {inner[0]}: {len(mv)} MVC files: {mv[:12]}')
                    for n in mv[:3]: inv.append(describe(n, iz.read(n), 'cerqueira'))
        except FileNotFoundError:
            print('  Cerqueira archive not found at', CQ_ZIP)
        inv = pd.DataFrame(inv)
        if len(inv):
            with pd.option_context('display.width', 250, 'display.max_colwidth', 120):
                print('\n  First MVC files of each dataset:')
                print(inv.drop(columns=[c for c in ['head'] if c in inv.columns]).to_string(index=False))
                for _, r in inv.iterrows():
                    print(f"    {r.source} {r.path}: {r.get('head', '')}")
        inv.to_csv(f'{BASE}/logs/mvc_inventory.csv', index=False)
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # ------------------------------------------------------------ SWIFTIES files for (B) and (C)
    try:
        if IN_COLAB and not os.path.exists(f'{SW_LOCAL}/Subject_Data'):
            print('\n  extracting the SWIFTIES derived archive ...', flush=True)
            with zipfile.ZipFile(SW_ZIP) as z:
                z.extractall(SW_LOCAL)
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # ------------------------------------------------------------ (B) S4
    print('\n' + '=' * 100 + '\n(B) S4: SWIFTIES Borg ratings removed by Rules B and B2 corrected or restored; B4 re-run\n' + '=' * 100)
    try:
        t0 = time.time()
        ds, cfg = 'swifties', DATASETS['swifties']
        rows, logs = [], []
        for t in SW_TASKS:
            b = pd.read_csv(f'{SW_LOCAL}/Subject_Data/Borg_RPE/{t}.csv')
            first = b.columns[0]
            num = pd.to_numeric(b[first], errors='coerce')
            rb = b[num.notna()].copy(); rb[first] = num[num.notna()].astype(float)
            for col in [c for c in b.columns if str(c).startswith('Sub')]:
                subj = sub_label(col)
                times = rb[first].tolist(); vals = pd.to_numeric(rb[col], errors='coerce').tolist()
                v, lg = s4_values(times, vals)
                logs += [dict(subject=subj, task=t, **x) for x in lg]
                rows += [dict(subject=subj, task=t, time_s=float(tm), borg=x) for tm, x in zip(times, v) if np.isfinite(x)]
        logs = pd.DataFrame(logs)
        print(f'  ratings handled: {len(logs)} (plan: 7 under Rule B, 1 under Rule B2)')
        with pd.option_context('display.width', 250):
            print(logs.to_string(index=False) if len(logs) else '  none')
        logs.to_csv(f'{BASE}/results/s4_borg_changes.csv', index=False)
        bdf = pd.DataFrame(rows).sort_values('time_s')

        trials, win, muscles = prepare(ds, cfg)
        win = win.drop(columns=['t_borg', 'borg', 'rep_obs'])
        win['t'] = win['t'].astype(float)
        win = pd.merge_asof(win.sort_values('t'), bdf.rename(columns={'time_s': 't_borg'}), left_on='t',
                            right_on='t_borg', by=['subject', 'task'], direction='backward')
        win = win.sort_values(['subject', 'task', 't']).reset_index(drop=True)
        win['rep_obs'] = rep_obs_column(win, cfg)
        affected = set(zip(logs.subject, logs.task)) if len(logs) else set()
        trials['key'] = list(zip(trials['subject'], trials['task']))
        trial_rows = {k: r for k, r in zip(trials['key'], trials.to_dict('records'))}
        pool = trials[~trials['excluded_entirely'].astype(bool)].copy()
        w_ev = win[win['emg_evaluable'].astype(bool)].copy()
        subjects = sorted(w_ev['subject'].unique())
        mp = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz')
        conf = json.loads(mp['config'].iloc[0])
        print(f'  B4 setting (global, from Step 5): {json.dumps(conf["B4"])} | test subjects {len(subjects)} | '
              f'EMG-evaluable trials with a changed rating: {len(affected & set(w_ev.groupby(["subject", "task"]).groups))}')
        done, todo = {}, []
        for k, s in enumerate(subjects):
            fp = f'{PARTS}/{ds}_fold{k:02d}.pkl'
            if os.path.exists(fp):
                part = pd.read_pickle(fp)
                if part.get('stamp') == STAMP:
                    done[k] = part['pred']; continue
            todo.append((k, s))
        jobs = (delayed(run_fold_b4)(ds, cfg, k, s, pool, w_ev, muscles, trial_rows, conf) for k, s in todo)
        for k, fp_ in Parallel(n_jobs=N_JOBS, return_as='generator_unordered')(jobs):
            pd.to_pickle(dict(stamp=STAMP, pred=fp_), f'{PARTS}/{ds}_fold{k:02d}.pkl'); done[k] = fp_
        s4 = pd.concat([done[k] for k in sorted(done)], ignore_index=True)
        s4.to_csv(f'{BASE}/results/s4_predictions_{ds}.csv.gz', index=False, compression='gzip')
        d = load(ds).merge(s4[['subject', 'task', 't', 'pt_B4s4', 'lo_B4s4', 'hi_B4s4']], on=['subject', 'task', 't'],
                           how='inner', validate='one_to_one')
        dif = np.abs(d.pt_B4s4 - d.pt_B4)
        print(f'  B4 predictions changed by more than 0.01 s at {(dif > 0.01).mean():.1%} of test steps; '
              f'largest change {dif.max():.2f} s')
        cov0 = ((d.remaining_s >= d.lo_B4) & (d.remaining_s <= d.hi_B4)).mean()
        cov1 = ((d.remaining_s >= d.lo_B4s4) & (d.remaining_s <= d.hi_B4s4)).mean()
        print(f'  coverage of B4 over all steps: primary {cov0:.3f}, S4 {cov1:.3f} | {(time.time() - t0) / 60:.1f} min')
        res = []
        for c_i, ck in enumerate(['frac_0.3', 'frac_0.7']):
            cp = checkpoint_rows(d, ck)
            mae = {m: float(np.abs(cp[f'pt_{m}'] - cp['remaining_s']).groupby(cp['subject']).mean().mean())
                   for m in ['B4s4', 'B4', 'M', 'B1']}
            print(f'  {ck}: MAE (s) B4 under S4 {mae["B4s4"]:.2f}, B4 primary {mae["B4"]:.2f}, M {mae["M"]:.1f}, B1 {mae["B1"]:.1f}')
            for q, (a, b_) in enumerate([('B4s4', 'B1'), ('B4s4', 'M')]):
                r = paired_test(cp, a, b_, 'ae', np.random.default_rng([SEED, 17, c_i, q]))
                res.append(dict(checkpoint=ck, comparison=f'B4 (S4) vs {b_}', **r))
                print(f"    B4 (S4) vs {b_}: mean difference {r['mean_diff']:+.2f} s (95% CI {r['mean_diff_lo']:+.2f} to "
                      f"{r['mean_diff_hi']:+.2f}) | better in {r['subjects_a_better']}/{r['n_subjects']} | p = {r['p']:.4f}")
        pd.DataFrame(res).to_csv(f'{BASE}/results/s4_tests.csv', index=False)
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # ------------------------------------------------------------ (C) D1 re-rounding test
    print('\n' + '=' * 100 + '\n(C) D1: SWIFTIES EMG re-rounded to coarser steps; change in each feature\n' + '=' * 100)
    try:
        t0 = time.time()
        tr = pd.read_csv(f'{BASE}/features/swifties_trials.csv')
        tr = tr[tr['emg_evaluable'].astype(bool)].sort_values(['subject', 'task'])
        rng = np.random.default_rng([SEED, 16])
        pick = [g.iloc[rng.integers(0, len(g))] for _, g in tr.groupby('subject', sort=True)]
        print(f'  sample: one EMG-evaluable trial per subject, chosen at random with the study seed ({len(pick)} trials)')
        sos = design_filters(SIG['fs'], SIG['band'], SIG['order'], SIG['notch_base'], SIG['notch_q'])
        feat = lambda x: window_features(causal_filter(x, sos), SIG['fs'], SIG['win_s'], SIG['step_s'], SIG['baseline_s'],
                                         SIG['band'], SIG['nperseg'], SIG['noverlap'])
        rows, refs = [], []
        for r in pick:
            df = pd.read_csv(f'{SW_LOCAL}/Sensor_Data/{r.subject}/EMG/{r.task}.csv')
            M = df[SW_MUSCLES].apply(pd.to_numeric, errors='coerce').ffill().fillna(0.0).values
            for j, mu in enumerate(SW_MUSCLES):
                x = M[:, j].astype(float)
                f0 = feat(x)
                n = len(f0['t']); k10 = max(1, n // 10)
                refs.append(dict(muscle=mu, mnf=abs(np.median(f0['mnf'][-k10:]) - np.median(f0['mnf'][:k10])),
                                 mdf=abs(np.median(f0['mdf'][-k10:]) - np.median(f0['mdf'][:k10])),
                                 log_fi=abs(np.median(f0['log_fi'][-k10:]) - np.median(f0['log_fi'][:k10])),
                                 log_rel_rms=abs(np.median(np.log(f0['rel_rms'][-k10:])) - np.median(np.log(f0['rel_rms'][:k10])))))
                for fac in D1_FACTORS:
                    step = fac * SW_STEP
                    fk = feat(np.round(x / step) * step)
                    rows.append(pd.DataFrame(dict(subject=r.subject, task=r.task, muscle=mu, factor=fac,
                                                  rms_steps=f0['rms'] / step,
                                                  d_mnf=np.abs(fk['mnf'] - f0['mnf']), d_mdf=np.abs(fk['mdf'] - f0['mdf']),
                                                  d_log_fi=np.abs(fk['log_fi'] - f0['log_fi']),
                                                  d_log_rel_rms=np.abs(np.log(fk['rel_rms']) - np.log(f0['rel_rms'])))))
        d1 = pd.concat(rows, ignore_index=True)
        d1['rms_bin'] = pd.cut(d1['rms_steps'], D1_BINS, right=False,
                               labels=['below 3 steps', '3 to 10 steps', '10 to 30 steps', '30 steps or more'])
        ref = pd.DataFrame(refs)[['mnf', 'mdf', 'log_fi', 'log_rel_rms']].median()
        summ = d1.groupby('rms_bin', observed=False).agg(windows=('d_mnf', 'size'),
                                         mnf_median=('d_mnf', 'median'), mnf_p95=('d_mnf', lambda s: s.quantile(0.95)),
                                         mdf_median=('d_mdf', 'median'), mdf_p95=('d_mdf', lambda s: s.quantile(0.95)),
                                         log_fi_median=('d_log_fi', 'median'), log_fi_p95=('d_log_fi', lambda s: s.quantile(0.95)),
                                         log_rel_rms_median=('d_log_rel_rms', 'median'),
                                         log_rel_rms_p95=('d_log_rel_rms', lambda s: s.quantile(0.95)))
        with pd.option_context('display.width', 250, 'display.max_columns', 20):
            print('  absolute change in each feature caused by rounding, by window RMS in units of the rounding step '
                  '(all three coarser steps pooled):')
            print(summ.round(4).to_string())
            print('  for comparison, median fatigue-related change within a trial (first 10% to last 10% of windows): '
                  + ', '.join(f'{k} {v:.4g}' for k, v in ref.items()))
        summ.to_csv(f'{BASE}/results/d1_rerounding.csv')
        rot = pd.read_csv(f'{BASE}/features/rotation_windows.csv.gz')
        rot = rot[rot['emg_evaluable'].astype(bool)]
        print('  Rotation exposure: share of EMG-evaluable Rotation windows in each bin (step 0.001 mV), by muscle:')
        for c in sorted(c for c in rot.columns if c.endswith('__rms_mV')):
            sh = pd.cut(rot[c] / 0.001, D1_BINS, right=False).value_counts(normalize=True, sort=False)
            print(f"    {c.split('__')[0]:18s} " + ' | '.join(f'{v:.1%}' for v in sh.values))
        print(f'  {(time.time() - t0) / 60:.1f} min')
    except Exception:
        traceback.print_exc(file=sys.stdout)
    print('\nsaved: logs/mvc_inventory.csv, results/s4_borg_changes.csv, s4_predictions_swifties.csv.gz, s4_tests.csv, '
          'd1_rerounding.csv')
print(f'\nSaved full output to {LOG_PATH}')
