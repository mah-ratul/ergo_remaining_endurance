# ===== Step 13: (0) checks on Step 12, (1) MVC references, (2) sensitivity analysis S7 (MVC-normalized amplitude) =====
# Analysis Plan v1.7.7 addendum, N18 (written after the MVC inventory of Step 12 and before this code was run on real data).
# (0) S4: the rebuilt Borg columns must equal the primary ones outside the corrected trials; where B4 changed.
#     D1: Rotation's own fatigue-related feature changes, as a second yardstick for the re-rounding test.
# (1) One MVC reference per subject and muscle (Cerqueira: per subject, side and muscle) from the MVC recordings.
# (2) S7: amplitude expressed as RMS / MVC instead of RMS / first 5 s; M and B3 re-run with primary settings.
# Reads  Drive/fatigue_data/raw/*.zip, features/*, results/{baselines,m,s4}_predictions_*.csv.gz, d1_rerounding.csv
# Writes Drive/fatigue_data/results/s7_mvc_references.csv, s7_predictions_*.csv.gz, s7_tests.csv, step12_checks.csv
# Log:   Drive/fatigue_data/logs/step13.txt

import os, re, io, sys, json, time, zipfile, datetime, platform, contextlib, traceback, warnings
import numpy as np, pandas as pd
import scipy, sklearn
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi, welch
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
LOG_PATH = f'{BASE}/logs/step13.txt'
PARTS = f'{BASE}/results/s7_parts'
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
DS_INDEX = {ds: i for i, ds in enumerate(DATASETS)}          # as in Step 5, so random numbers match
N_BOOT, SUBJ_COV, COV_TARGET = 10000, 0.80, 0.88
SW_TASKS = ['StSh25', 'StSh45', 'DySh25', 'DySh45', 'StEl25', 'StEl45', 'DyEl25', 'DyEl45']

# Step 4 (B3), unchanged
B3_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                 l2_regularization=1.0, random_state=SEED)
FEAT_RE = re.compile(r'__(rel_rms|mnf|mdf|log_fi)$')
B3_TYPES = {'rotation': dict(intensity='intensity_mid', types=['direction']),
            'swifties': dict(intensity='intensity_actual', types=['joint', 'mode']),
            'cerqueira': dict(intensity=None, types=['task'])}

# N18: MVC references
FILT = {'rotation': dict(fs=1000.0, band=(20.0, 400.0)), 'swifties': dict(fs=1000.0, band=(20.0, 400.0)),
        'cerqueira': dict(fs=1259.26, band=(20.0, 450.0))}           # Section 5; Cerqueira MVC files use their own rate
ORDER, NOTCH_BASE, NOTCH_Q = 4, 50.0, 30.0
MVC_WIN_S, MVC_SKIP_S, MVC_MIN_S = 0.5, 0.5, 1.0                     # moving-RMS window, filter settling, shortest file
RMS_COL = {'rotation': '__rms_mV', 'swifties': '__rms', 'cerqueira': '__rms_V'}
SW_JOINT = {'Del': 'Shoulder', 'Trap': 'Shoulder', 'Bicep': 'Elbow', 'Tricep': 'Elbow'}
CQ_FILE_MUSCLE = {'BICEPS': 'biceps', 'DELTOID_ANTERIOR': 'delt_ant', 'DELTOID_MEDIUS': 'delt_med',
                  'DELTOID_POSTERIOR': 'delt_post'}
if not IN_COLAB and os.environ.get('FE_CQ_MAP'):                     # local tests on synthetic data only
    CQ_FILE_MUSCLE = json.loads(os.environ['FE_CQ_MAP'])
RATIO_FLOOR = 1e-3                                                    # as for relative amplitude in Step 5
STAMP = json.dumps(dict(version='S7-v1.7.7', seed=SEED, P=P, ess=ESS_MIN, mh=MH_STEPS, ds=DATASETS,
                        mvc=[MVC_WIN_S, MVC_SKIP_S, MVC_MIN_S]))

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x); st.flush()
    def flush(self):
        for st in self.s: st.flush()

def sub_label(x):
    return f"Sub{int(float(str(x).strip().replace('Sub', '')))}"

def subj_number(s):
    return int(re.search(r'(\d+)\s*$', str(s)).group(1))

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


# ================================================================ B1 and coverage (Steps 4 and 6, unchanged)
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
            if len(res) < 3:
                res = pooled[pooled > ti] - ti
            cache[key] = (float(np.median(res)) if len(res) else 0.0, 1.0)
        point[i], spread[i] = cache[key]
    return point, spread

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

def b3_inputs(ds):
    """Trials, EMG-evaluable windows (file order, as in Step 4), feature columns, type levels, endpoint pool."""
    cfg = B3_TYPES[ds]
    trials = pd.read_csv(f'{BASE}/features/{ds}_trials.csv')
    win = pd.read_csv(f'{BASE}/features/{ds}_windows.csv.gz')
    for col in cfg['types']:
        if col not in win.columns:
            win = win.merge(trials[['subject', 'task', col]], on=['subject', 'task'], how='left')
    feat_cols = sorted(c for c in win.columns if FEAT_RE.search(c))
    type_levels = {col: sorted(trials[col].astype(str).unique()) for col in cfg['types']}
    pool = trials[~trials['excluded_entirely'].astype(bool)].copy()
    return trials, win[win['emg_evaluable'].astype(bool)].copy(), feat_cols, type_levels, pool

def b3_fold(k, s_test, win_ev, X, pool):
    train_subj = np.array(sorted(set(pool['subject'].unique()) - {s_test}))
    perm = np.random.default_rng([SEED, k]).permutation(train_subj)
    n_fit = int(round(FIT_SHARE * len(perm)))
    fit_s, cal_s = set(perm[:n_fit]), set(perm[n_fit:])
    m_fit, m_cal = win_ev['subject'].isin(fit_s).values, win_ev['subject'].isin(cal_s).values
    m_tst = (win_ev['subject'] == s_test).values
    b3 = HistGradientBoostingRegressor(**B3_PARAMS).fit(X[m_fit], L1(win_ev['remaining_s'].values[m_fit]))
    pc = np.maximum(np.exp(b3.predict(X[m_cal])) - 1.0, 0.0)
    pt = np.maximum(np.exp(b3.predict(X[m_tst])) - 1.0, 0.0)
    qs = conformal_quantiles(win_ev['t'].values[m_cal], win_ev['remaining_s'].values[m_cal], pc, np.ones_like(pc))
    lo, hi = intervals(win_ev['t'].values[m_tst].astype(float), pt, np.ones_like(pt), qs)
    out = win_ev.loc[m_tst, ['subject', 'task', 't']].copy()
    out['pt'], out['lo'], out['hi'] = pt, lo, hi
    return out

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

def uses_amplitude(conf):
    return 'log_rel_rms' in FEATSETS[conf['M']['feats']]

# ================================================================ N18: MVC references
def mvc_rms(x, fs, band):
    """Largest RMS in 0.5-s windows of the band-pass and notch filtered signal (first 0.5 s skipped)."""
    x = np.asarray(x, dtype=float)
    if len(x) < MVC_MIN_S * fs:
        return np.nan
    sos = design_filters(fs, (band[0], min(band[1], 0.45 * fs)), ORDER, NOTCH_BASE, NOTCH_Q)
    y = causal_filter(x, sos)
    W, s0 = int(round(MVC_WIN_S * fs)), int(round(MVC_SKIP_S * fs))
    c = np.concatenate([[0.0], np.cumsum(y ** 2)])
    e = np.sqrt(np.maximum(c[W:] - c[:-W], 0.0) / W)[s0:]
    return float(e.max()) if len(e) else np.nan

def mvc_recordings_rotation(muscles, label_of):
    rows = []
    with zipfile.ZipFile(ROT_ZIP) as z:
        for n in z.namelist():
            parts = n.split('/')
            if n.endswith('/') or 'EMG data' not in parts:
                continue
            i = parts.index('EMG data')
            if i < 2 or i + 1 >= len(parts) or not re.search(r'mvi?c', parts[i - 2], re.I):
                continue
            mu = parts[i + 1][:-4] if parts[i + 1].endswith('.csv') else None
            num = re.search(r'(\d+)\s*$', parts[i - 1])
            if mu not in muscles or num is None or int(num.group(1)) not in label_of:
                continue
            x = pd.to_numeric(pd.read_csv(io.BytesIO(z.read(n))).iloc[:, 0], errors='coerce').ffill().fillna(0.0).values
            rows.append(dict(subject=label_of[int(num.group(1))], side='', muscle=mu, recording=parts[i - 2],
                             fs=FILT['rotation']['fs'], seconds=len(x) / FILT['rotation']['fs'], resampled=False,
                             mvc=mvc_rms(x, FILT['rotation']['fs'], FILT['rotation']['band'])))
    return pd.DataFrame(rows)

def mvc_recordings_swifties(muscles, subjects):
    rows, pat = [], re.compile(r'(?:^|/)Sensor_Data/([^/]+)/EMG/(Elbow|Shoulder)_MVC(\d+)\.csv$', re.I)
    with zipfile.ZipFile(SW_ZIP) as z:
        for n in z.namelist():
            m = pat.search(n)
            if not m or m.group(1) not in subjects:
                continue
            df = pd.read_csv(io.BytesIO(z.read(n)))
            for mu in [c for c in muscles if c in df.columns]:
                x = pd.to_numeric(df[mu], errors='coerce').ffill().fillna(0.0).values
                rows.append(dict(subject=m.group(1), side='', muscle=mu, recording=f'{m.group(2).title()}_MVC{m.group(3)}',
                                 joint=m.group(2).title(), fs=FILT['swifties']['fs'],
                                 seconds=len(x) / FILT['swifties']['fs'], resampled=False,
                                 mvc=mvc_rms(x, FILT['swifties']['fs'], FILT['swifties']['band'])))
    return pd.DataFrame(rows)

def mvc_recordings_cerqueira(muscles, label_of):
    rows = []
    with zipfile.ZipFile(CQ_ZIP) as Z:
        for inner in sorted(n for n in Z.namelist() if n.endswith('.zip')):
            num = re.search(r'subject_(\d+)\.zip$', inner)
            if num is None or int(num.group(1)) not in label_of:
                continue
            with zipfile.ZipFile(io.BytesIO(Z.read(inner))) as iz:
                for n in iz.namelist():
                    m = re.search(r'/MVC/[^/]*_MVC_([LR])_(.+)\.csv$', n, re.I)
                    mu = CQ_FILE_MUSCLE.get(m.group(2).upper()) if m else None
                    if mu not in muscles:
                        continue
                    df = pd.read_csv(iz.open(n))
                    ecol = next((c for c in df.columns[1:] if 'EMG' in str(c) and 'filter' not in str(c).lower()), None)
                    t = pd.to_numeric(df.iloc[:, 0], errors='coerce').values
                    x = pd.to_numeric(df[ecol], errors='coerce').values if ecol else np.full(len(df), np.nan)
                    ok = np.isfinite(t) & np.isfinite(x)
                    t, x = t[ok], x[ok]
                    o = np.argsort(t, kind='stable'); t, x = t[o], x[o]
                    keep = np.concatenate([[True], np.diff(t) > 0]); t, x = t[keep], x[keep]
                    nz = np.flatnonzero(x != 0)                           # leading and trailing padding rows
                    row = dict(subject=label_of[int(num.group(1))], side=m.group(1).upper(), muscle=mu,
                               recording=os.path.basename(n), fs=np.nan, seconds=0.0, irregular_share=np.nan,
                               resampled=False, mvc=np.nan)
                    if len(nz) > 10:
                        t, x = t[nz[0]:nz[-1] + 1], x[nz[0]:nz[-1] + 1]
                        dt = np.diff(t); step = float(np.median(dt)); irr = float(np.mean(np.abs(dt - step) > 0.01 * step))
                        if irr > 0.01:                                    # irregular time base: uniform grid, median step
                            grid = np.arange(t[0], t[-1], step); x = np.interp(grid, t, x); row['resampled'] = True
                        row.update(fs=1.0 / step, seconds=len(x) * step, irregular_share=irr,
                                   mvc=mvc_rms(x, 1.0 / step, FILT['cerqueira']['band']))
                    rows.append(row)
    return pd.DataFrame(rows)

def mvc_references(ds, rec, muscles):
    """One reference per subject (and side) and muscle: the largest value over that subject's MVC recordings.
    SWIFTIES: a muscle needs at least one recording of its own joint, otherwise its reference is missing."""
    out = []
    if len(rec) == 0:
        return pd.DataFrame(columns=['dataset', 'subject', 'side', 'muscle', 'mvc', 'n_recordings', 'max_from',
                                     'max_from_own_joint'])
    rec = rec[np.isfinite(rec['mvc'])]
    for (s, sd, mu), g in rec.groupby(['subject', 'side', 'muscle']):
        if ds == 'swifties' and not (g['joint'] == SW_JOINT.get(mu, '')).any():
            continue
        j = g['mvc'].values.argmax()
        out.append(dict(dataset=ds, subject=s, side=sd, muscle=mu, mvc=float(g['mvc'].iloc[j]), n_recordings=len(g),
                        max_from=g['recording'].iloc[j], max_from_own_joint=(g['joint'].iloc[j] == SW_JOINT.get(mu))
                        if ds == 'swifties' else np.nan))
    return pd.DataFrame(out)

def mvc_ratio(ds, win, trials, ref, muscles):
    """RMS / MVC for every window and muscle (missing where the subject has no reference for that muscle)."""
    if ds == 'cerqueira':
        side_of = dict(zip(zip(trials['subject'], trials['task']), trials['side']))
        side = [side_of.get(k, '') for k in zip(win['subject'], win['task'])]
    else:
        side = [''] * len(win)
    look = {(r.subject, r.side, r.muscle): r.mvc for r in ref.itertuples()}
    keys = list(zip(win['subject'], side))
    return {mu: win[f'{mu}{RMS_COL[ds]}'].astype(float).values / np.array([look.get(k + (mu,), np.nan) for k in keys])
            for mu in muscles}

def apply_s7(win, ratio, with_log):
    for mu, r in ratio.items():
        win[f'{mu}__rel_rms'] = r
        if with_log:
            win[f'{mu}__log_rel_rms'] = np.log(np.clip(r, RATIO_FLOOR, None))
    return win

# ================================================================ (0) checks on Step 12
def clean_borg(times, vals):                                  # feature extraction (Step 2), unchanged
    v = np.array(vals, dtype=float).copy()
    for i, x in enumerate(v):
        if np.isfinite(x) and not (6 <= x <= 20):
            v[i] = np.nan
    fin = np.where(np.isfinite(v))[0]
    for k in range(1, len(fin) - 1):
        a, b, c = v[fin[k - 1]], v[fin[k]], v[fin[k + 1]]
        if a - b > 3 and c >= a:
            v[fin[k]] = np.nan
    return v

def first_last_change(g, cols, frac=0.1):
    k = max(1, len(g) // int(round(1 / frac)))
    return {c: abs(np.nanmedian(g[c].values[-k:]) - np.nanmedian(g[c].values[:k])) for c in cols}

# ================================================================ main
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Step 13 run at', datetime.datetime.now().isoformat())
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '| scipy',
          scipy.__version__, '| scikit-learn', sklearn.__version__, '|', platform.platform(), f'| {N_JOBS} CPU cores used')
    checks = []

    # ------------------------------------------------------------ (0a) S4
    print('\n' + '=' * 100 + '\n(0a) S4 checks: rebuilt Borg columns, and where B4 changed\n' + '=' * 100)
    try:
        win = pd.read_csv(f'{BASE}/features/swifties_windows.csv.gz')
        rows = []
        with zipfile.ZipFile(SW_ZIP) as z:
            for t in SW_TASKS:
                nm = next(n for n in z.namelist() if n.endswith(f'Subject_Data/Borg_RPE/{t}.csv'))
                b = pd.read_csv(io.BytesIO(z.read(nm)))
                first = b.columns[0]
                num = pd.to_numeric(b[first], errors='coerce')
                rb = b[num.notna()].copy(); rb[first] = num[num.notna()].astype(float)
                for col in [c for c in b.columns if str(c).startswith('Sub')]:
                    v = clean_borg(rb[first].tolist(), pd.to_numeric(rb[col], errors='coerce').tolist())
                    rows += [dict(subject=sub_label(col), task=t, time_s=float(tm), borg=x)
                             for tm, x in zip(rb[first].tolist(), v) if np.isfinite(x)]
        bdf = pd.DataFrame(rows).sort_values('time_s')
        w2 = win.drop(columns=['t_borg', 'borg']).copy(); w2['t'] = w2['t'].astype(float)
        w2 = pd.merge_asof(w2.sort_values('t'), bdf.rename(columns={'time_s': 't_borg'}), left_on='t', right_on='t_borg',
                           by=['subject', 'task'], direction='backward').sort_values(['subject', 'task', 't'])
        w1 = win.sort_values(['subject', 'task', 't'])
        same = lambda a, b: np.isclose(a, b, equal_nan=True)
        mism = int((~same(w1['borg'].values.astype(float), w2['borg'].values.astype(float))).sum() +
                   (~same(w1['t_borg'].values.astype(float), w2['t_borg'].values.astype(float))).sum())
        print(f'  rebuilt primary Borg columns against the feature file: {mism} differing values in {len(w1)} windows '
              f'({"PASSED" if mism == 0 else "FAILED"})')
        checks.append(dict(check='S4 rebuilt primary Borg columns, differing values', value=mism))

        chg = pd.read_csv(f'{BASE}/results/s4_borg_changes.csv')
        changed = set(map(tuple, chg.loc[chg['s4_value'].notna(), ['subject', 'task']].values))
        s4 = pd.read_csv(f'{BASE}/results/s4_predictions_swifties.csv.gz')
        mp = pd.read_csv(f'{BASE}/results/m_predictions_swifties.csv.gz', usecols=['subject', 'task', 't', 'pt_B4'])
        d = s4.merge(mp, on=['subject', 'task', 't'], validate='one_to_one')
        d['affected'] = [k in changed for k in zip(d.subject, d.task)]
        d['abs_change'] = np.abs(d['pt_B4s4'] - d['pt_B4'])
        for a, g in d.groupby('affected'):
            lab = 'trials with a changed rating' if a else 'all other trials'
            print(f'  {lab:28s}: {g.groupby(["subject", "task"]).ngroups:3d} trials, {len(g):5d} steps | changed by > 0.01 s '
                  f'{(g.abs_change > 0.01).mean():.1%} | median change {g.abs_change.median():.3f} s | '
                  f'95th percentile {g.abs_change.quantile(0.95):.2f} s | largest {g.abs_change.max():.2f} s')
            checks.append(dict(check=f'S4 B4 change, {lab}, median s', value=float(g.abs_change.median())))
            checks.append(dict(check=f'S4 B4 change, {lab}, 95th percentile s', value=float(g.abs_change.quantile(0.95))))
        top = d.sort_values('abs_change', ascending=False).head(5)
        print('  five largest changes:')
        print(top[['subject', 'task', 't', 'T_end', 'pt_B4', 'pt_B4s4', 'affected']].round(2).to_string(index=False))
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # ------------------------------------------------------------ (0b) D1
    print('\n' + '=' * 100 + "\n(0b) D1: rounding changes against Rotation's own fatigue-related changes\n" + '=' * 100)
    try:
        rot = pd.read_csv(f'{BASE}/features/rotation_windows.csv.gz')
        rot = rot[rot['emg_evaluable'].astype(bool)].sort_values(['subject', 'task', 't'])
        mus = sorted(c[:-5] for c in rot.columns if c.endswith('__mnf'))
        for mu in mus:
            rot[f'{mu}__log_rel_rms'] = np.log(np.clip(rot[f'{mu}__rel_rms'].astype(float), 1e-3, None))
        ch = []
        for _, g in rot.groupby(['subject', 'task'], sort=True):
            for mu in mus:
                r = first_last_change(g, [f'{mu}__{f}' for f in ['mnf', 'mdf', 'log_fi', 'log_rel_rms']])
                ch.append({k.split('__')[1]: v for k, v in r.items()})
        rref = pd.DataFrame(ch).median()
        d1 = pd.read_csv(f'{BASE}/results/d1_rerounding.csv', index_col=0)
        print("  median fatigue-related change within a Rotation trial (first 10% to last 10% of windows): "
              + ', '.join(f'{k} {v:.4g}' for k, v in rref.items()))
        print('  rounding change as a share of that change (median; 95th percentile), by RMS in rounding steps:')
        for b in d1.index:
            print(f'    {b:18s} ' + ' | '.join(f"{f} {d1.loc[b, f + '_median'] / rref[f]:.1%}; {d1.loc[b, f + '_p95'] / rref[f]:.1%}"
                                             for f in ['mnf', 'log_fi', 'log_rel_rms']))
        for f, v in rref.items():
            checks.append(dict(check=f'Rotation fatigue-related change, {f}', value=float(v)))
    except Exception:
        traceback.print_exc(file=sys.stdout)
    pd.DataFrame(checks).to_csv(f'{BASE}/results/step12_checks.csv', index=False)

    # ------------------------------------------------------------ (1) MVC references
    refs, ratios = {}, {}
    print('\n' + '=' * 100 + '\n(1) MVC references (N18)\n' + '=' * 100)
    for ds in DATASETS:
        try:
            trials = pd.read_csv(f'{BASE}/features/{ds}_trials.csv')
            hdr = pd.read_csv(f'{BASE}/features/{ds}_windows.csv.gz', nrows=1)
            muscles = sorted(c[:-5] for c in hdr.columns if c.endswith('__mnf'))
            subjects = sorted(trials['subject'].unique())
            label_of = {subj_number(s): s for s in subjects}
            if ds == 'rotation':
                rec = mvc_recordings_rotation(muscles, label_of)
            elif ds == 'swifties':
                rec = mvc_recordings_swifties(muscles, set(subjects))
            else:
                rec = mvc_recordings_cerqueira(muscles, label_of)
            ref = mvc_references(ds, rec, muscles)
            refs[ds] = ref
            n_rec = rec.groupby('subject')['recording'].nunique()
            print(f'  {ds}: {len(rec)} recording-muscles from {rec["recording"].nunique() if ds != "cerqueira" else len(rec)} '
                  f'{"files" if ds == "cerqueira" else "recording types"}; recordings per subject '
                  f'{n_rec.min()} to {n_rec.max()}; references {len(ref)} for {ref["subject"].nunique()} of {len(subjects)} subjects; '
                  f'recordings unusable (too short or empty): {int((~np.isfinite(rec["mvc"])).sum())}')
            if ds == 'swifties':
                print(f'    largest value from a recording of the muscle\'s own joint: {ref["max_from_own_joint"].mean():.1%}')
            if ds == 'cerqueira':
                print(f'    sampling rates (Hz): {rec["fs"].round(1).value_counts().to_dict()} | resampled to a uniform grid: '
                      f'{int(rec["resampled"].sum())} | duration (s) {rec["seconds"].min():.1f} to {rec["seconds"].max():.1f}')
            exp_keys = {(s, sd, mu) for s, sd in ((trials[['subject', 'side']].drop_duplicates().itertuples(index=False))
                        if ds == 'cerqueira' else ((s, '') for s in subjects)) for mu in muscles}
            miss = sorted(exp_keys - set(zip(ref.subject, ref.side, ref.muscle)))
            print(f'    missing references ({len(miss)}): {miss[:20]}')
            with pd.option_context('display.width', 200):
                print('    MVC reference by muscle (median; min to max over subjects):')
                for mu, g in ref.groupby('muscle'):
                    print(f'      {mu:18s} {g.mvc.median():.4g}; {g.mvc.min():.4g} to {g.mvc.max():.4g}')
        except Exception:
            traceback.print_exc(file=sys.stdout)
    if refs:
        pd.concat(refs.values(), ignore_index=True).to_csv(f'{BASE}/results/s7_mvc_references.csv', index=False)

    # ------------------------------------------------------------ (2) S7
    tests = []
    for ds_i, ds in enumerate(DATASETS):
        if ds not in refs:
            continue
        print('\n' + '=' * 100 + f'\n(2) S7 {ds.upper()}: amplitude as RMS / MVC\n' + '=' * 100)
        try:
            t0 = time.time()
            cfg = DATASETS[ds]
            trials, win, muscles = prepare(ds, cfg)
            ratio = mvc_ratio(ds, win, trials, refs[ds], muscles)
            # validity description: relative amplitude early in each trial (windows ending at 5 s or earlier)
            early = win['t'].astype(float) <= 5.0 + 1e-9
            ev_mask = win['emg_evaluable'].astype(bool).values
            print('  RMS / MVC in the first 5 s of EMG-evaluable trials (trial means; median, 95th percentile, share above 1):')
            for mu in muscles:
                r = pd.Series(ratio[mu][early & ev_mask]).groupby([win.loc[early & ev_mask, 'subject'].values,
                                                                   win.loc[early & ev_mask, 'task'].values]).mean()
                extra = ''
                if cfg['intensity']:
                    ti = trials.set_index(['subject', 'task'])[cfg['intensity']]
                    x = ti.reindex(r.index).values.astype(float); ok = np.isfinite(x) & np.isfinite(r.values)
                    if ok.sum() > 5:
                        extra = f' | Spearman with intensity {spearmanr(x[ok], r.values[ok])[0]:+.2f}'
                print(f'    {mu:18s} {np.nanmedian(r):.3f}, {np.nanquantile(r, 0.95):.3f}, {np.nanmean(r > 1):.1%} '
                      f'({int(np.isnan(r).sum())} trials without a reference){extra}')
            clipped = np.mean([np.nanmean(ratio[mu][ev_mask] < RATIO_FLOOR) for mu in muscles])
            print(f'  windows with RMS / MVC below the floor of {RATIO_FLOOR}: {clipped:.2%}')

            trials['key'] = list(zip(trials['subject'], trials['task']))
            trial_rows = {k: r for k, r in zip(trials['key'], trials.to_dict('records'))}
            pool = trials[~trials['excluded_entirely'].astype(bool)].copy()
            w_prim = win[ev_mask].copy()
            w_s7 = apply_s7(win.copy(), ratio, with_log=True)[ev_mask].copy()
            subjects = sorted(w_prim['subject'].unique())
            by_subj, glob = primary_settings(ds)
            conf_of = {s: (by_subj.get(s, glob) if ds == 'rotation' else glob) for s in subjects}
            amp = [k for k, s in enumerate(subjects) if uses_amplitude(conf_of[s])]
            print(f'  M settings: ' + (f'{len(amp)} of {len(subjects)} folds use the amplitude channel'
                  if ds == 'rotation' else f'global {json.dumps(glob["M"])}') + '; folds without it keep the primary M')
            mp = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz')

            # code check (Rotation): primary features through this code must reproduce Step 5
            if ds == 'rotation' and amp:
                k = amp[0]
                _, chk = run_fold_m(ds, cfg, k, subjects[k], pool, w_prim, muscles, trial_rows, conf_of[subjects[k]])
                j = chk.merge(mp[['subject', 'task', 't', 'pt_M', 'lo_M', 'hi_M']], on=['subject', 'task', 't'])
                dmax = float(np.max(np.abs(j[['pt', 'lo', 'hi']].values - j[['pt_M', 'lo_M', 'hi_M']].values)))
                print(f'  code check, M (fold {k}, primary features): {len(j)} of {len(chk)} steps matched, largest difference '
                      f'{dmax:.2e} s -> {"PASSED" if len(j) == len(chk) and dmax < 1e-6 else "FAILED"}')

            done, todo = {}, []
            for k, s in enumerate(subjects):
                if k not in amp:
                    done[k] = mp.loc[mp['subject'] == s, ['subject', 'task', 't', 'pt_M', 'lo_M', 'hi_M']].rename(
                        columns={'pt_M': 'pt', 'lo_M': 'lo', 'hi_M': 'hi'}).assign(fold=k)
                    continue
                fp = f'{PARTS}/{ds}_fold{k:02d}.pkl'
                if os.path.exists(fp):
                    part = pd.read_pickle(fp)
                    if part.get('stamp') == STAMP:
                        done[k] = part['pred']; continue
                todo.append((k, s))
            jobs = (delayed(run_fold_m)(ds, cfg, k, s, pool, w_s7, muscles, trial_rows, conf_of[s]) for k, s in todo)
            for k, fp_ in Parallel(n_jobs=N_JOBS, return_as='generator_unordered')(jobs):
                pd.to_pickle(dict(stamp=STAMP, pred=fp_), f'{PARTS}/{ds}_fold{k:02d}.pkl'); done[k] = fp_
            m7 = pd.concat([done[k] for k in sorted(done)], ignore_index=True)
            print(f'  M re-run: {len(todo)} folds computed, {len(amp) - len(todo)} resumed | {(time.time() - t0) / 60:.1f} min')

            # B3 (Step 4 code and row order), primary features for a code check, then S7 features
            t1 = time.time()
            btr, bwin, feat_cols, type_levels, bpool = b3_inputs(ds)
            bsub = sorted(bwin['subject'].unique())
            bp = pd.read_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz')
            chk = b3_fold(0, bsub[0], bwin, b3_matrix(bwin, B3_TYPES[ds], feat_cols, type_levels), bpool)
            j = chk.merge(bp[['subject', 'task', 't', 'pt_B3', 'lo_B3', 'hi_B3']], on=['subject', 'task', 't'])
            dmax = float(np.max(np.abs(j[['pt', 'lo', 'hi']].values - j[['pt_B3', 'lo_B3', 'hi_B3']].values)))
            print(f'  code check, B3 (fold 0, primary features): {len(j)} of {len(chk)} steps matched, largest difference '
                  f'{dmax:.2e} s -> {"PASSED" if len(j) == len(chk) and dmax < 1e-6 else "FAILED"}')
            bwin7 = apply_s7(bwin.copy(), mvc_ratio(ds, bwin, btr, refs[ds], muscles), with_log=False)
            X7 = b3_matrix(bwin7, B3_TYPES[ds], feat_cols, type_levels)
            b7 = pd.concat([b3_fold(k, s, bwin7, X7, bpool) for k, s in enumerate(bsub)], ignore_index=True)
            print(f'  B3 re-run: {len(bsub)} folds | {(time.time() - t1) / 60:.1f} min')

            s7 = m7.rename(columns={'pt': 'pt_Ms7', 'lo': 'lo_Ms7', 'hi': 'hi_Ms7'}).drop(columns='fold').merge(
                b7.rename(columns={'pt': 'pt_B3s7', 'lo': 'lo_B3s7', 'hi': 'hi_B3s7'}), on=['subject', 'task', 't'],
                how='outer', validate='one_to_one')
            s7.to_csv(f'{BASE}/results/s7_predictions_{ds}.csv.gz', index=False, compression='gzip')
            d = load(ds).merge(s7, on=['subject', 'task', 't'], how='inner', validate='one_to_one')
            assert len(d) == len(load(ds)), 'S7 predictions do not cover the primary test steps'
            dm = np.abs(d['pt_Ms7'] - d['pt_M']); db = np.abs(d['pt_B3s7'] - d['pt_B3'])
            print(f'  steps changed by more than 0.01 s: M {(dm > 0.01).mean():.1%}, B3 {(db > 0.01).mean():.1%}')
            covs = {m: float(((d.remaining_s >= d[f'lo_{m}']) & (d.remaining_s <= d[f'hi_{m}'])).mean())
                    for m in ['Ms7', 'M', 'B3s7', 'B3']}
            cv = coverage_test(d, 'Ms7', np.random.default_rng([SEED, 19, ds_i, 9]))
            print(f"  coverage over all steps: M under S7 {cv['coverage']:.3f} (95% CI {cv['ci_lo']:.3f} to {cv['ci_hi']:.3f}), "
                  f"M primary {covs['M']:.3f}, B3 under S7 {covs['B3s7']:.3f}, B3 primary {covs['B3']:.3f}")
            for c_i, ck in enumerate(['frac_0.3', 'frac_0.7']):
                cp = checkpoint_rows(d, ck)
                mae = {m: float(np.abs(cp[f'pt_{m}'] - cp['remaining_s']).groupby(cp['subject']).mean().mean())
                       for m in ['Ms7', 'M', 'B3s7', 'B3', 'B1', 'M0', 'B4']}
                print(f'  {ck}: MAE (s) M under S7 {mae["Ms7"]:.2f}, M {mae["M"]:.2f}, B3 under S7 {mae["B3s7"]:.2f}, '
                      f'B3 {mae["B3"]:.2f} | unchanged: B1 {mae["B1"]:.1f}, M0 {mae["M0"]:.1f}, B4 {mae["B4"]:.1f}')
                pairs = [('Ms7', 'M'), ('B3s7', 'B3')] + ([('Ms7', 'B1')] if ck == 'frac_0.3' else [])
                for q, (a, b_) in enumerate(pairs):
                    r = paired_test(cp, a, b_, 'ae', np.random.default_rng([SEED, 19, ds_i, c_i, q]))
                    name = {'Ms7': 'M under S7', 'B3s7': 'B3 under S7'}[a] + ' vs ' + {'M': 'M primary', 'B3': 'B3 primary',
                                                                                     'B1': 'B1'}[b_]
                    tests.append(dict(dataset=ds, checkpoint=ck, comparison=name, **r,
                                      coverage_Ms7=cv['coverage'], coverage_Ms7_lo=cv['ci_lo'], coverage_Ms7_hi=cv['ci_hi'],
                                      **{f'coverage_pooled_{m}': v for m, v in covs.items()},
                                      **{f'MAE_{m}': v for m, v in mae.items()}))
                    print(f"    {name}: mean difference {r['mean_diff']:+.2f} s (95% CI {r['mean_diff_lo']:+.2f} to "
                          f"{r['mean_diff_hi']:+.2f}) | better in {r['subjects_a_better']}/{r['n_subjects']} | p = {r['p']:.4f}")
            print(f'  {(time.time() - t0) / 60:.1f} min')
        except Exception:
            traceback.print_exc(file=sys.stdout)
    pd.DataFrame(tests).to_csv(f'{BASE}/results/s7_tests.csv', index=False)
    print('\nsaved: results/step12_checks.csv, s7_mvc_references.csv, s7_predictions_*.csv.gz, s7_tests.csv')
print(f'\nSaved full output to {LOG_PATH}')
