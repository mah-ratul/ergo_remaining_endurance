# ===== Step 1: Rotation feature extraction (Analysis Plan v1.0, Sections 4 and 5) =====
# Produces, in Drive/fatigue_data/features/:
#   rotation_trials.csv    one row per trial: endpoint, intensity, order, exclusion flags, sensitivity endpoints
#   rotation_windows.csv.gz one row per 1-s step: EMG features per muscle, time, remaining time, Borg so far
# Log: Drive/fatigue_data/logs/fe_rotation.txt

import os, re, sys, json, zipfile, hashlib, datetime, platform, subprocess, contextlib, traceback
import numpy as np, pandas as pd
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi, welch
from scipy.stats import spearmanr

IN_COLAB = 'google.colab' in sys.modules or os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
    ROT_LOCAL = '/content/data/rotation'
else:                                   # local test mode
    BASE = os.environ.get('FE_BASE', './base')
    ROT_LOCAL = os.environ.get('FE_ROT_LOCAL', './rotation')
for sub in ['features', 'logs']:
    os.makedirs(f'{BASE}/{sub}', exist_ok=True)
LOG_PATH = f'{BASE}/logs/fe_rotation.txt'

# ---------------------------------------------------------------- frozen settings (plan Section 5)
CFG = dict(
    seed=20261202, fs=1000.0, band=(20.0, 400.0), band_order=4, notch_base=50.0, notch_q=30.0,
    win_s=2.0, step_s=1.0, baseline_s=5.0, welch_nperseg=512, welch_noverlap=256,
    quant_step_mV=0.001, lowres_rms_steps=10,
    rule_A_gap_s=2.0,
    exclude_entirely=[('subject_27', 'task3_55i')],
    muscles=['anterior_deltoid', 'infraspinatus', 'latissimus_dorsi', 'pectoralis_major',
             'posterior_deltoid', 'upper_trapezius'],
)
ROT_MD5 = '1e5d9db1a0e3a53a4ef27bcd4464b60a'
TASK_OF_FOLDER = {
    '30-40_ internal rotation': 'task1_35i', '40-50_ internal rotation': 'task2_45i',
    '50-60_ internal rotation': 'task3_55i', '30-40_ external rotation': 'task4_35e',
    '40-50_ external rotation': 'task5_45e', '50-60_ external rotation': 'task6_55e',
}
FOLDER_OF_TASK = {v: k for k, v in TASK_OF_FOLDER.items()}
GROUP_ORDER = {   # execution order (README/description.txt of the dataset)
    1: ['task1_35i', 'task2_45i', 'task3_55i', 'task4_35e', 'task5_45e', 'task6_55e'],
    2: ['task6_55e', 'task5_45e', 'task4_35e', 'task3_55i', 'task2_45i', 'task1_35i'],
    3: ['task3_55i', 'task6_55e', 'task2_45i', 'task5_45e', 'task1_35i', 'task4_35e'],
}

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x)
    def flush(self):
        for st in self.s: st.flush()

def md5(path, chunk=2**20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

# ---------------------------------------------------------------- signal processing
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
    """y: filtered signal of one muscle. Returns arrays over windows ending at t = win_s, win_s+step_s, ...
    All quantities at time t use samples up to t only."""
    W, S = int(round(win_s * fs)), int(round(step_s * fs))
    n_win = (len(y) - W) // S + 1
    if n_win <= 0:
        return None
    idx = np.arange(W)[None, :] + S * np.arange(n_win)[:, None]
    seg = y[idx]                                                    # (n_win, W)
    t_end = (W + S * np.arange(n_win)) / fs
    rms = np.sqrt(np.mean(seg ** 2, axis=1))
    # baseline RMS over [0, min(t, baseline_s)]: expanding until 5 s, then fixed
    csq = np.concatenate([[0.0], np.cumsum(y ** 2)])
    nb = np.minimum(np.round(np.minimum(t_end, baseline_s) * fs).astype(int), len(y))
    base = np.sqrt(csq[nb] / nb)
    rel_rms = rms / np.where(base > 0, base, np.nan)
    f, P = welch(seg, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=-1)
    m = (f >= band[0]) & (f <= band[1])
    f, P = f[m], P[:, m]
    tot = P.sum(axis=1)
    mnf = (P * f).sum(axis=1) / tot
    cum = np.cumsum(P, axis=1)
    mdf = f[np.argmax(cum >= 0.5 * tot[:, None], axis=1)]
    fi = (P * f ** -1.0).sum(axis=1) / (P * f ** 5.0).sum(axis=1)
    return dict(t=t_end, rms=rms, rel_rms=rel_rms, mnf=mnf, mdf=mdf, log_fi=np.log10(fi))

# ---------------------------------------------------------------- labels
def clean_borg(times, vals):
    """Plan Rules B and B2. Returns cleaned values and a list of (time, value, rule)."""
    v = np.array(vals, dtype=float).copy()
    log = []
    for i, x in enumerate(v):
        if np.isfinite(x) and not (6 <= x <= 20):
            log.append((times[i], x, 'B')); v[i] = np.nan
    fin = np.where(np.isfinite(v))[0]
    for k in range(1, len(fin) - 1):
        a, b, c = v[fin[k - 1]], v[fin[k]], v[fin[k + 1]]
        if a - b > 3 and c >= a:
            log.append((times[fin[k]], b, 'B2')); v[fin[k]] = np.nan
    return v, log

# ---------------------------------------------------------------- main
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Rotation feature extraction run at', datetime.datetime.now().isoformat())
    print('Settings:', json.dumps(CFG))
    import scipy
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__,
          '| scipy', scipy.__version__, '|', platform.platform())
    try:
        if IN_COLAB:
            zpath = f'{BASE}/raw/WSD4FEDSRM.zip'
            assert md5(zpath) == ROT_MD5, 'Rotation checksum mismatch'
            if not os.path.exists(f'{ROT_LOCAL}/WSD4FEDSRM'):
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(ROT_LOCAL)
        ROOT = f'{ROT_LOCAL}/WSD4FEDSRM'

        # ---- trial table
        borg = pd.read_csv(f'{ROOT}/Borg data/borg_data.csv')
        borg.columns = [c.strip() for c in borg.columns]
        borg['subject'] = borg['subject'].ffill()
        tcols = [c for c in borg.columns if re.fullmatch(r'\d+_sec', c)]
        demo = pd.read_csv(f'{ROOT}/Demographic and antropometric data/demographic.csv')
        demo.columns = [c.strip() for c in demo.columns]
        group_of = dict(zip(demo['subject'].str.strip(), demo['group'].astype(int)))
        act_path = f'{BASE}/logs/rotation_activity_windows.csv'
        act = pd.read_csv(act_path) if os.path.exists(act_path) else None
        if act is None:
            print('  WARNING: rotation_activity_windows.csv not found; S1 endpoint left empty')

        trials, borg_rows, clean_log = [], [], []
        for _, r in borg.iterrows():
            subj, task = r['subject'].strip(), r['task_order'].strip()
            times = [0] + [int(c.split('_')[0]) for c in tcols]
            vals = [r['before_task']] + [r[c] for c in tcols]
            v, lg = clean_borg(times, vals)
            clean_log += [(subj, task) + x for x in lg]
            for tm, x in zip(times, v):
                if np.isfinite(x):
                    borg_rows.append(dict(subject=subj, task=task, time_s=tm, borg=x))
            reach19 = next((tm for tm, x in zip(times, v) if np.isfinite(x) and x >= 19), np.nan)
            T = float(r['length_of_trial_(sec)'])
            mid = {'35': 35.0, '45': 45.0, '55': 55.0}[task.split('_')[1][:2]]
            grp = group_of.get(subj)
            s1 = np.nan
            if act is not None:
                m = act[(act.subject == subj) & (act.task == task)]
                s1 = float(m['offset_s'].iloc[0]) if len(m) else np.nan
            trials.append(dict(dataset='rotation', subject=subj, task=task,
                               direction='IR' if task.endswith('i') else 'ER',
                               intensity_mid=mid, intensity_lo=mid - 5, intensity_hi=mid + 5,
                               group=grp, order_in_session=(GROUP_ORDER[grp].index(task) + 1) if grp else np.nan,
                               T_end=T, T_end_S1_offset=s1, T_end_S2_borg19=reach19))
        trials = pd.DataFrame(trials)
        print(f'\n  trials: {len(trials)}; Borg values changed by cleaning: {len(clean_log)}')
        for x in clean_log:
            print('    ', x)

        # ---- EMG features
        sos = design_filters(CFG['fs'], CFG['band'], CFG['band_order'], CFG['notch_base'], CFG['notch_q'])
        lowres_thr = CFG['lowres_rms_steps'] * CFG['quant_step_mV']
        win_tables, emg_end = [], {}
        for i, tr in trials.iterrows():
            d = f'{ROOT}/EMG, IMU, and PPG data/{FOLDER_OF_TASK[tr.task]}/Subject {tr.subject.split("_")[1]}/EMG data'
            feats, n_samp = {}, None
            for mu in CFG['muscles']:
                x = pd.read_csv(f'{d}/{mu}.csv').iloc[:, 0].values.astype(float)
                n_samp = len(x) if n_samp is None else min(n_samp, len(x))
                y = causal_filter(x, sos)
                feats[mu] = window_features(y, CFG['fs'], CFG['win_s'], CFG['step_s'], CFG['baseline_s'],
                                            CFG['band'], CFG['welch_nperseg'], CFG['welch_noverlap'])
            emg_end[(tr.subject, tr.task)] = n_samp / CFG['fs']
            n = min(len(f['t']) for f in feats.values())
            w = pd.DataFrame({'subject': tr.subject, 'task': tr.task, 't': feats[CFG['muscles'][0]]['t'][:n]})
            lowres_any = np.zeros(n, dtype=bool)
            for mu, f in feats.items():
                for k in ['rel_rms', 'mnf', 'mdf', 'log_fi']:
                    w[f'{mu}__{k}'] = f[k][:n]
                w[f'{mu}__rms_mV'] = f['rms'][:n]
                lowres_any |= f['rms'][:n] < lowres_thr
            w['lowres_any_muscle'] = lowres_any
            win_tables.append(w)
            if (i + 1) % 24 == 0:
                print(f'  processed {i + 1}/{len(trials)} trials')
        trials['emg_end_s'] = [emg_end[(s, t)] for s, t in zip(trials.subject, trials.task)]
        trials['excluded_entirely'] = [(s, t) in CFG['exclude_entirely'] for s, t in zip(trials.subject, trials.task)]
        trials['ruleA_truncated'] = (trials['emg_end_s'] < trials['T_end'] - CFG['rule_A_gap_s'])
        trials['emg_evaluable'] = ~trials['excluded_entirely'] & ~trials['ruleA_truncated']

        win = pd.concat(win_tables, ignore_index=True)
        win = win.merge(trials[['subject', 'task', 'T_end', 'intensity_mid', 'direction', 'emg_evaluable',
                                'excluded_entirely', 'ruleA_truncated']], on=['subject', 'task'])
        win = win[win['t'] <= win['T_end']].copy()          # windows after exhaustion are not prediction points
        win['remaining_s'] = win['T_end'] - win['t']
        win['elapsed_frac'] = win['t'] / win['T_end']        # evaluation use only, never a model input
        # last Borg rating available at time t (causal)
        bdf = pd.DataFrame(borg_rows)
        bdf['time_s'] = bdf['time_s'].astype(float)
        bdf = bdf.sort_values('time_s')
        win['t'] = win['t'].astype(float)
        win = win.sort_values('t')
        win = pd.merge_asof(win, bdf.rename(columns={'time_s': 't_borg'}), left_on='t', right_on='t_borg',
                            by=['subject', 'task'], direction='backward')
        win = win.sort_values(['subject', 'task', 't']).reset_index(drop=True)

        # ---- sample summary (must match plan Section 4)
        print('\n  SAMPLE CHECK (plan: 204 trials, 1 excluded entirely, 3 Rule A, 200 EMG-evaluable)')
        print('   trials:', len(trials), '| excluded entirely:', int(trials.excluded_entirely.sum()),
              '| Rule A:', int((trials.ruleA_truncated & ~trials.excluded_entirely).sum()),
              '| EMG-evaluable:', int(trials.emg_evaluable.sum()))
        print('   Rule A trials:', trials.loc[trials.ruleA_truncated & ~trials.excluded_entirely,
                                              ['subject', 'task']].values.tolist())
        print('   windows:', len(win), '| in EMG-evaluable trials:', int(win.emg_evaluable.sum()))
        print('   low-resolution windows (any muscle RMS < 10 steps): '
              f'{win.loc[win.emg_evaluable, "lowres_any_muscle"].mean():.3f}')
        for mu in CFG['muscles']:
            print(f'     {mu}: share of windows with RMS < 10 steps '
                  f'{(win.loc[win.emg_evaluable, f"{mu}__rms_mV"] < lowres_thr).mean():.3f}')

        # ---- physiological sanity check: within-trial trends against time
        print('\n  SANITY CHECK: median within-trial Spearman correlation with elapsed time '
              '(expected: rel_rms > 0, mnf < 0, mdf < 0, log_fi > 0)')
        ev = win[win.emg_evaluable]
        for mu in CFG['muscles']:
            res = {}
            for k in ['rel_rms', 'mnf', 'mdf', 'log_fi']:
                rhos = [spearmanr(g['t'], g[f'{mu}__{k}']).correlation for _, g in ev.groupby(['subject', 'task'])
                        if len(g) >= 10 and g[f'{mu}__{k}'].notna().sum() >= 10]
                rhos = np.array(rhos)
                res[k] = f'{np.nanmedian(rhos):+.2f} ({np.nanmean(rhos > 0):.0%} positive)'
            print(f'    {mu:18s} ' + ' | '.join(f'{k}: {v}' for k, v in res.items()))

        trials.to_csv(f'{BASE}/features/rotation_trials.csv', index=False)
        win.to_csv(f'{BASE}/features/rotation_windows.csv.gz', index=False, compression='gzip')
        print(f'\n  saved: features/rotation_trials.csv ({len(trials)} rows), '
              f'features/rotation_windows.csv.gz ({len(win)} rows, {win.shape[1]} columns)')
    except Exception:
        traceback.print_exc(file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
