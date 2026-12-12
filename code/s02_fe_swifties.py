# ===== Step 2: SWIFTIES feature extraction (Analysis Plan v1.0, Sections 4 and 5) =====
# Produces, in Drive/fatigue_data/features/:
#   swifties_trials.csv     one row per subject x task: endpoint, intensity, order, exclusion flags, sensitivity endpoints
#   swifties_windows.csv.gz one row per 1-s step: EMG features per muscle, time, remaining time, Borg so far
# Log: Drive/fatigue_data/logs/fe_swifties.txt

import os, re, sys, json, zipfile, glob, datetime, platform, contextlib, traceback
import numpy as np, pandas as pd
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi, welch
from scipy.stats import spearmanr

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
    SW_LOCAL = '/content/data/swifties'
else:                                   # local test mode
    BASE = os.environ.get('FE_BASE', './base')
    SW_LOCAL = os.environ.get('FE_SW_LOCAL', './swifties')
for sub in ['features', 'logs']:
    os.makedirs(f'{BASE}/{sub}', exist_ok=True)
LOG_PATH = f'{BASE}/logs/fe_swifties.txt'
SW_ZIP_DRIVE = f'{BASE}/raw/SWIFTIES_EMG_and_SubjectData.zip'
SW_ZIP_MD5 = '0d3145b382c6392303ac38f0e861b2b4'      # derived archive built in Audit 1

# ---------------------------------------------------------------- frozen settings (plan Section 5)
CFG = dict(
    seed=20261202, fs=1000.0, band=(20.0, 400.0), band_order=4, notch_base=50.0, notch_q=30.0,
    win_s=2.0, step_s=1.0, baseline_s=5.0, welch_nperseg=512, welch_noverlap=256,
    quant_step=0.0001, lowres_rms_steps=3,
    rule_A_gap_s=2.0,
    muscles=['Del', 'Trap', 'Bicep', 'Tricep'],                 # Rule C: Lat dropped for all subjects
    ruleC_flagged=[('Sub20', 'StSh25'), ('Sub21', 'StEl25'), ('Sub22', 'StEl25')],
)
TASKS = ['StSh25', 'StSh45', 'DySh25', 'DySh45', 'StEl25', 'StEl45', 'DyEl25', 'DyEl45']
GROUP_ORDER = {
    'A': ['StSh25', 'StSh45', 'DySh25', 'DySh45', 'StEl25', 'StEl45', 'DyEl25', 'DyEl45'],
    'B': ['StSh25', 'StEl45', 'DySh25', 'DyEl45', 'StSh45', 'StEl25', 'DySh45', 'DyEl25'],
}

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x)
    def flush(self):
        for st in self.s: st.flush()

def md5(path, chunk=2**20):
    import hashlib
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

def sub_label(x):
    s = str(x).strip().replace('Sub', '')
    return f'Sub{int(float(s))}'

def pct(x):
    return float(str(x).replace('%', '').strip())

# ---------------------------------------------------------------- signal processing (identical to Step 1)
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
    f, P = welch(seg, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=-1)
    m = (f >= band[0]) & (f <= band[1])
    f, P = f[m], P[:, m]
    tot = P.sum(axis=1)
    mnf = (P * f).sum(axis=1) / tot
    cum = np.cumsum(P, axis=1)
    mdf = f[np.argmax(cum >= 0.5 * tot[:, None], axis=1)]
    fi = (P * f ** -1.0).sum(axis=1) / (P * f ** 5.0).sum(axis=1)
    return dict(t=t_end, rms=rms, rel_rms=rel_rms, mnf=mnf, mdf=mdf, log_fi=np.log10(fi))

def clean_borg(times, vals):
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
    print('SWIFTIES feature extraction run at', datetime.datetime.now().isoformat())
    print('Settings:', json.dumps(CFG))
    import scipy
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__,
          '| scipy', scipy.__version__, '|', platform.platform())
    try:
        if IN_COLAB:
            got = md5(SW_ZIP_DRIVE)
            print('  derived archive md5:', got, 'OK' if got == SW_ZIP_MD5 else f'MISMATCH (expected {SW_ZIP_MD5})')
            if not os.path.exists(f'{SW_LOCAL}/Subject_Data'):
                with zipfile.ZipFile(SW_ZIP_DRIVE) as z:
                    z.extractall(SW_LOCAL)
        SD = f'{SW_LOCAL}/Subject_Data'

        tt = pd.read_csv(f'{SD}/Task_Times.csv').dropna(subset=['Sub'])
        tt['subject'] = tt['Sub'].map(sub_label)
        fsh = pd.read_csv(f'{SD}/Forces_Sh.csv').dropna(subset=['Sub'])
        fel = pd.read_csv(f'{SD}/Forces_El.csv').dropna(subset=['Sub'])
        fsh['subject'] = fsh['Sub'].map(sub_label); fel['subject'] = fel['Sub'].map(sub_label)
        si = {}
        for _, r in fsh.iterrows():
            si[(r.subject, 'Sh', '25')] = pct(r['SI_Sh25']); si[(r.subject, 'Sh', '45')] = pct(r['SI_Sh45'])
        for _, r in fel.iterrows():
            si[(r.subject, 'El', '25')] = pct(r['SI_El25']); si[(r.subject, 'El', '45')] = pct(r['SI_El45'])
        act_path = f'{BASE}/logs/swifties_activity_windows.csv'
        act = pd.read_csv(act_path) if os.path.exists(act_path) else None
        if act is None:
            print('  WARNING: swifties_activity_windows.csv not found; S1 endpoint left empty')

        # ---- Borg (cleaned) and trial table
        borg_rows, clean_log, reach19 = [], [], {}
        for t in TASKS:
            b = pd.read_csv(f'{SD}/Borg_RPE/{t}.csv')
            first = b.columns[0]
            num = pd.to_numeric(b[first], errors='coerce')
            rb = b[num.notna()].copy(); rb[first] = num[num.notna()].astype(float)
            for col in [c for c in b.columns if c.startswith('Sub')]:
                subj = sub_label(col)
                times = rb[first].tolist()
                vals = pd.to_numeric(rb[col], errors='coerce').tolist()
                v, lg = clean_borg(times, vals)
                clean_log += [(subj, t) + x for x in lg]
                for tm, x in zip(times, v):
                    if np.isfinite(x):
                        borg_rows.append(dict(subject=subj, task=t, time_s=float(tm), borg=x))
                reach19[(subj, t)] = next((tm for tm, x in zip(times, v) if np.isfinite(x) and x >= 19), np.nan)
        print(f'\n  Borg values set to missing by cleaning: {len(clean_log)} (plan: 7 by Rule B, 1 by Rule B2)')
        for x in clean_log:
            print('    ', x)

        trials = []
        for _, r in tt.iterrows():
            for t in TASKS:
                joint, load = t[2:4], t[4:6]
                s1 = np.nan
                if act is not None:
                    m = act[(act.subject == r.subject) & (act.task == t)]
                    s1 = float(m['offset_s'].iloc[0]) if len(m) else np.nan
                grp = str(r['Group']).strip()
                trials.append(dict(dataset='swifties', subject=r.subject, task=t,
                                   joint='shoulder' if joint == 'Sh' else 'elbow',
                                   mode='static' if t.startswith('St') else 'dynamic',
                                   intensity_nominal=float(load), intensity_actual=si.get((r.subject, joint, load), np.nan),
                                   group=grp, order_in_session=GROUP_ORDER[grp].index(t) + 1 if grp in GROUP_ORDER else np.nan,
                                   T_end=float(r[t]), T_end_S1_offset=s1, T_end_S2_borg19=reach19.get((r.subject, t), np.nan)))
        trials = pd.DataFrame(trials)

        # ---- EMG features
        sos = design_filters(CFG['fs'], CFG['band'], CFG['band_order'], CFG['notch_base'], CFG['notch_q'])
        lowres_thr = CFG['lowres_rms_steps'] * CFG['quant_step']
        win_tables, emg_end, file_ok, units_seen = [], {}, {}, set()
        for i, tr in trials.iterrows():
            p = f'{SW_LOCAL}/Sensor_Data/{tr.subject}/EMG/{tr.task}.csv'
            if not os.path.exists(p):
                file_ok[(tr.subject, tr.task)] = False; emg_end[(tr.subject, tr.task)] = np.nan
                continue
            df = pd.read_csv(p)
            file_ok[(tr.subject, tr.task)] = True
            M = df[CFG['muscles']].apply(pd.to_numeric, errors='coerce')
            n_nan = int(M.isna().sum().sum())
            M = M.ffill().fillna(0.0).values
            emg_end[(tr.subject, tr.task)] = len(M) / CFG['fs']
            feats = {}
            for k, mu in enumerate(CFG['muscles']):
                y = causal_filter(M[:, k].astype(float), sos)
                feats[mu] = window_features(y, CFG['fs'], CFG['win_s'], CFG['step_s'], CFG['baseline_s'],
                                            CFG['band'], CFG['welch_nperseg'], CFG['welch_noverlap'])
            n = min(len(f['t']) for f in feats.values())
            w = pd.DataFrame({'subject': tr.subject, 'task': tr.task, 't': feats[CFG['muscles'][0]]['t'][:n]})
            for mu, f in feats.items():
                for kk in ['rel_rms', 'mnf', 'mdf', 'log_fi']:
                    w[f'{mu}__{kk}'] = f[kk][:n]
                w[f'{mu}__rms'] = f['rms'][:n]
                w[f'{mu}__lowres'] = f['rms'][:n] < lowres_thr
            w['n_nan_samples_filled'] = n_nan
            win_tables.append(w)
            if (i + 1) % 32 == 0:
                print(f'  processed {i + 1}/{len(trials)} subject-task rows')

        trials['emg_file_present'] = [file_ok.get((s, t), False) for s, t in zip(trials.subject, trials.task)]
        trials['emg_end_s'] = [emg_end.get((s, t), np.nan) for s, t in zip(trials.subject, trials.task)]
        trials['excluded_entirely'] = False
        trials['ruleA_truncated'] = trials['emg_file_present'] & (trials['emg_end_s'] < trials['T_end'] - CFG['rule_A_gap_s'])
        trials['ruleC_flagged'] = [(s, t) in CFG['ruleC_flagged'] for s, t in zip(trials.subject, trials.task)]
        trials['emg_evaluable'] = trials['emg_file_present'] & ~trials['ruleA_truncated'] & ~trials['ruleC_flagged']

        win = pd.concat(win_tables, ignore_index=True)
        win = win.merge(trials[['subject', 'task', 'T_end', 'intensity_actual', 'intensity_nominal', 'joint', 'mode',
                                'emg_evaluable', 'ruleA_truncated', 'ruleC_flagged']], on=['subject', 'task'])
        win = win[win['t'] <= win['T_end']].copy()
        win['remaining_s'] = win['T_end'] - win['t']
        win['elapsed_frac'] = win['t'] / win['T_end']
        bdf = pd.DataFrame(borg_rows).sort_values('time_s')
        win['t'] = win['t'].astype(float)
        win = pd.merge_asof(win.sort_values('t'), bdf.rename(columns={'time_s': 't_borg'}), left_on='t',
                            right_on='t_borg', by=['subject', 'task'], direction='backward')
        win = win.sort_values(['subject', 'task', 't']).reset_index(drop=True)

        print('\n  SAMPLE CHECK (plan: 256 rows, 1 file missing, 1 Rule A, 3 Rule C, 251 EMG-evaluable)')
        print('   rows:', len(trials), '| subjects:', trials.subject.nunique(),
              '| file missing:', int((~trials.emg_file_present).sum()),
              '| Rule A:', int(trials.ruleA_truncated.sum()),
              '| Rule C:', int((trials.ruleC_flagged & trials.emg_file_present).sum()),
              '| EMG-evaluable:', int(trials.emg_evaluable.sum()))
        print('   missing:', trials.loc[~trials.emg_file_present, ['subject', 'task']].values.tolist())
        print('   Rule A:', trials.loc[trials.ruleA_truncated, ['subject', 'task']].values.tolist())
        print('   intensity_actual missing for', int(trials.intensity_actual.isna().sum()), 'rows; range',
              trials.intensity_actual.min(), 'to', trials.intensity_actual.max())
        print('   windows:', len(win), '| in EMG-evaluable trials:', int(win.emg_evaluable.sum()),
              '| trials with NaN samples filled:', int((win.groupby(['subject', 'task'])['n_nan_samples_filled'].first() > 0).sum()))
        ev = win[win.emg_evaluable]
        for mu in CFG['muscles']:
            print(f'     {mu}: share of windows with RMS < {CFG["lowres_rms_steps"]} steps {ev[f"{mu}__lowres"].mean():.3f}'
                  f' | median RMS {ev[f"{mu}__rms"].median():.4g}')

        print('\n  SANITY CHECK: median within-trial Spearman correlation with elapsed time '
              '(expected: rel_rms > 0, mnf < 0, mdf < 0, log_fi > 0)')
        for mu in CFG['muscles']:
            for joint in ['shoulder', 'elbow']:
                res = {}
                for kk in ['rel_rms', 'mnf', 'mdf', 'log_fi']:
                    rhos = np.array([spearmanr(g['t'], g[f'{mu}__{kk}']).correlation
                                     for _, g in ev[ev.joint == joint].groupby(['subject', 'task'])
                                     if len(g) >= 10 and g[f'{mu}__{kk}'].notna().sum() >= 10])
                    res[kk] = f'{np.nanmedian(rhos):+.2f} ({np.nanmean(rhos > 0):.0%} positive)'
                print(f'    {mu:7s} {joint:8s} ' + ' | '.join(f'{k}: {v}' for k, v in res.items()))

        print('\n  endurance time (s) by task, median:', trials.groupby('task')['T_end'].median().to_dict())
        trials.to_csv(f'{BASE}/features/swifties_trials.csv', index=False)
        win.to_csv(f'{BASE}/features/swifties_windows.csv.gz', index=False, compression='gzip')
        print(f'\n  saved: features/swifties_trials.csv ({len(trials)} rows), '
              f'features/swifties_windows.csv.gz ({len(win)} rows, {win.shape[1]} columns)')
    except Exception:
        traceback.print_exc(file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
