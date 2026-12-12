# ===== Step 3: Cerqueira feature extraction (Analysis Plan v1.0, Sections 4 and 5) =====
# Produces, in Drive/fatigue_data/features/:
#   cerqueira_trials.csv     one row per trial: endpoint, side, movement, exclusion flags, onset, sensitivity endpoints
#   cerqueira_windows.csv.gz one row per 1-s step: EMG features per muscle, time, remaining time, fatigue level so far
# Log: Drive/fatigue_data/logs/fe_cerqueira.txt

import os, re, io, sys, json, zipfile, hashlib, datetime, platform, contextlib, traceback
import numpy as np, pandas as pd
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi, welch
from scipy.stats import spearmanr

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
for sub in ['features', 'logs']:
    os.makedirs(f'{BASE}/{sub}', exist_ok=True)
LOG_PATH = f'{BASE}/logs/fe_cerqueira.txt'
CQ_ZIP = f'{BASE}/raw/Cerqueira_sEMG_data.zip'
CQ_LAB = f'{BASE}/raw/Cerqueira_self_perceived_fatigue_index.zip'
CQ_MD5 = {CQ_ZIP: 'ea7338b95543ada98b1ddc65d4b6aabc', CQ_LAB: '3352c990b2baf2246cfa7b331e52607a'}

# ---------------------------------------------------------------- frozen settings (plan Section 5)
FS = 1259.26
CFG = dict(
    seed=20261202, fs=FS, band=(20.0, 450.0), band_order=4, notch_base=50.0, notch_q=30.0,
    win_s=2.0, step_s=1.0, baseline_s=5.0,
    welch_nperseg=int(round(0.512 * FS)), welch_noverlap=int(round(0.256 * FS)),   # same durations as at 1000 Hz
    rule_A_gap_s=2.0, onset_trigger_s=2.0,
    muscles=['delt_ant', 'delt_med', 'delt_post', 'biceps'],
)
MUSCLE_OF = {'DELTOID ANTERIOR': 'delt_ant', 'DELTOID MEDIUS': 'delt_med',
             'DELTOID POSTERIOR': 'delt_post', 'BICEPS BRACHII': 'biceps'}
PROTOCOL = {   # protocol.xlsx: trial -> (side, agonist, movement type)
    1: ('R', 'delt_ant', 'uni'), 2: ('L', 'delt_ant', 'uni'), 3: ('R', 'delt_post', 'uni'), 4: ('L', 'delt_post', 'uni'),
    5: ('R', 'biceps', 'uni'), 6: ('L', 'biceps', 'uni'), 7: ('R', 'delt_med', 'uni'), 8: ('L', 'delt_med', 'uni'),
    9: ('R', 'delt_ant', 'compound'), 10: ('L', 'delt_ant', 'compound'),
    11: ('R', 'delt_post', 'compound'), 12: ('L', 'delt_post', 'compound'),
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

def trial_no(name):
    m = re.search(r'trial[_\s-]*(\d+)', os.path.basename(name), re.I)
    return int(m.group(1)) if m else None

# ---------------------------------------------------------------- signal processing (identical to Steps 1 and 2)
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

def moving_rms(x, n):
    n = max(1, int(n))
    xp = np.pad(x.astype(float) ** 2, (n // 2, n - 1 - n // 2), mode='edge')
    c = np.cumsum(np.concatenate([[0.0], xp]))
    return np.sqrt((c[n:] - c[:-n]) / n)

def active_window(env, fs, frac=0.15, min_run_s=2.0):
    """Same detector as Audit 4 (used for Rule E check and S1 offset only; retrospective by design)."""
    lo, mid = np.percentile(env, 1), np.median(env)
    thr = min(lo + frac * (mid - lo), 0.5 * mid)
    above = env > thr
    run = int(min_run_s * fs)
    c = np.convolve(above.astype(np.int32), np.ones(run, dtype=np.int32), mode='valid')
    full = np.where(c == run)[0]
    if len(full) == 0:
        return np.nan, np.nan
    return full[0] / fs, (full[-1] + run) / fs

# ---------------------------------------------------------------- main
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Cerqueira feature extraction run at', datetime.datetime.now().isoformat())
    print('Settings:', json.dumps(CFG))
    import scipy
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__,
          '| scipy', scipy.__version__, '|', platform.platform())
    try:
        if IN_COLAB:
            for p, h in CQ_MD5.items():
                got = md5(p)
                print(f'  {os.path.basename(p)} md5 {got}', 'OK' if got == h else f'MISMATCH (expected {h})')
                assert got == h
        sos = design_filters(CFG['fs'], CFG['band'], CFG['band_order'], CFG['notch_base'], CFG['notch_q'])
        trials, win_tables, lab_tables = [], [], []
        with zipfile.ZipFile(CQ_ZIP) as Z, zipfile.ZipFile(CQ_LAB) as ZL:
            for s in range(1, 14):
                with zipfile.ZipFile(io.BytesIO(Z.read(f'sEMG_data/subject_{s}.zip'))) as iz, \
                     zipfile.ZipFile(io.BytesIO(ZL.read(f'self_perceived_fatigue_index/subject_{s}.zip'))) as il:
                    emg_names = {trial_no(n): n for n in iz.namelist() if n.endswith('.csv') and '/MVC/' not in n}
                    lab_names = {trial_no(n): n for n in il.namelist() if n.endswith('.csv')}
                    for tr in range(1, 13):
                        side, agonist, movement = PROTOCOL[tr]
                        row = dict(dataset='cerqueira', subject=f'S{s}', task=f'trial_{tr}', trial=tr, side=side,
                                   agonist=agonist, movement=movement, order_in_session=tr)
                        y = pd.read_csv(il.open(lab_names[tr]))
                        T = float(y['time'].iloc[-1])
                        lev2 = y.loc[y['label'] >= 2, 'time']
                        lev1 = y.loc[y['label'] >= 1, 'time']
                        row.update(T_end=T, T_end_S2_level2=float(lev2.iloc[0]) if len(lev2) else np.nan,
                                   t_level1=float(lev1.iloc[0]) if len(lev1) else np.nan,
                                   label_decreases=int((np.diff(y['label'].values) < 0).sum()))
                        lab_tables.append(pd.DataFrame({'subject': f'S{s}', 'task': f'trial_{tr}',
                                                        't_lab': y['time'].astype(float), 'level': y['label'].astype(float)}))
                        df = pd.read_csv(iz.open(emg_names[tr]))
                        ecols = [c for c in df.columns if 'EMG' in c]
                        names = {}
                        for c in ecols:
                            side_c = c.strip()[0]
                            mname = next((v for k, v in MUSCLE_OF.items() if k in c.upper()), None)
                            names[c] = mname
                            if side_c != side:
                                row['side_mismatch'] = True
                        assert sorted(n for n in names.values() if n) == sorted(CFG['muscles']), \
                            f'S{s} trial {tr}: unexpected channels {ecols}'
                        E = df[ecols].apply(pd.to_numeric, errors='coerce').values
                        good = np.any(np.isfinite(E) & (E != 0), axis=1)
                        last = np.where(good)[0][-1] + 1 if good.any() else 0      # strip trailing padding rows
                        E = np.nan_to_num(E[:last], nan=0.0)
                        row['padding_rows_stripped'] = len(df) - last
                        row['emg_end_s'] = last / FS
                        feats, envs = {}, []
                        for k, c in enumerate(ecols):
                            yf = causal_filter(E[:, k], sos)
                            feats[names[c]] = window_features(yf, FS, CFG['win_s'], CFG['step_s'], CFG['baseline_s'],
                                                              CFG['band'], CFG['welch_nperseg'], CFG['welch_noverlap'])
                            e = moving_rms(yf, 0.5 * FS); med = np.median(e)
                            envs.append(e / med if med > 0 else e)
                        on, off = active_window(moving_rms(np.mean(envs, axis=0), 2.0 * FS), FS)
                        row.update(onset_s=on, T_end_S1_offset=off)
                        n = min(len(f['t']) for f in feats.values() if f is not None)
                        w = pd.DataFrame({'subject': f'S{s}', 'task': f'trial_{tr}', 't': feats[CFG['muscles'][0]]['t'][:n]})
                        for mu in CFG['muscles']:
                            for kk in ['rel_rms', 'mnf', 'mdf', 'log_fi']:
                                w[f'{mu}__{kk}'] = feats[mu][kk][:n]
                            w[f'{mu}__rms_V'] = feats[mu]['rms'][:n]
                        win_tables.append(w)
                        trials.append(row)
                print(f'  subject {s} done')

        trials = pd.DataFrame(trials)
        trials['side_mismatch'] = trials.get('side_mismatch', False)
        trials['side_mismatch'] = trials['side_mismatch'].fillna(False).astype(bool)
        trials['excluded_entirely'] = False
        trials['ruleA_truncated'] = trials['emg_end_s'] < trials['T_end'] - CFG['rule_A_gap_s']
        trials['emg_evaluable'] = ~trials['ruleA_truncated'] & ~trials['side_mismatch']

        win = pd.concat(win_tables, ignore_index=True)
        win = win.merge(trials[['subject', 'task', 'T_end', 'side', 'agonist', 'movement', 'emg_evaluable',
                                'ruleA_truncated']], on=['subject', 'task'])
        win = win[win['t'] <= win['T_end']].copy()
        win['remaining_s'] = win['T_end'] - win['t']
        win['elapsed_frac'] = win['t'] / win['T_end']
        lab = pd.concat(lab_tables, ignore_index=True).sort_values('t_lab')
        win['t'] = win['t'].astype(float)
        win = pd.merge_asof(win.sort_values('t'), lab, left_on='t', right_on='t_lab', by=['subject', 'task'],
                            direction='backward')
        win = win.sort_values(['subject', 'task', 't']).reset_index(drop=True)

        print('\n  SAMPLE CHECK (plan: 156 trials, 23 Rule A, 133 EMG-evaluable)')
        print('   trials:', len(trials), '| Rule A:', int(trials.ruleA_truncated.sum()),
              '| side mismatch:', int(trials.side_mismatch.sum()), '| EMG-evaluable:', int(trials.emg_evaluable.sum()))
        print('   padding rows stripped: in', int((trials.padding_rows_stripped > 0).sum()), 'trials, max',
              int(trials.padding_rows_stripped.max()))
        print('   label decreases:', int(trials.label_decreases.sum()), '| trials never reaching level 2:',
              int(trials.T_end_S2_level2.isna().sum()))
        ev_tr = trials[trials.emg_evaluable]
        print('\n  RULE E CHECK (plan: if median onset > 2 s, sensitivity S8 is triggered)')
        print('   onset_s:', ev_tr['onset_s'].describe(percentiles=[.05, .5, .95]).round(2).to_dict())
        med_on = ev_tr['onset_s'].median()
        print(f'   median onset {med_on:.2f} s -> S8', 'TRIGGERED' if med_on > CFG['onset_trigger_s'] else 'not triggered')
        print('   offset minus endpoint (s):', (ev_tr['T_end_S1_offset'] - ev_tr['T_end'])
              .describe(percentiles=[.05, .5, .95]).round(2).to_dict())
        print('   trial duration (s):', ev_tr['T_end'].describe().round(1).to_dict())
        print('   windows:', len(win), '| in EMG-evaluable trials:', int(win.emg_evaluable.sum()))

        print('\n  SANITY CHECK: median within-trial Spearman correlation with elapsed time '
              '(expected: rel_rms > 0, mnf < 0, mdf < 0, log_fi > 0); agonist = the protocol\'s prime mover')
        ev = win[win.emg_evaluable]
        for mu in CFG['muscles'] + ['agonist']:
            res = {}
            for kk in ['rel_rms', 'mnf', 'mdf', 'log_fi']:
                rhos = []
                for (sj, tk), g in ev.groupby(['subject', 'task']):
                    col = f'{g["agonist"].iloc[0]}__{kk}' if mu == 'agonist' else f'{mu}__{kk}'
                    if len(g) >= 10 and g[col].notna().sum() >= 10:
                        rhos.append(spearmanr(g['t'], g[col]).correlation)
                rhos = np.array(rhos)
                res[kk] = f'{np.nanmedian(rhos):+.2f} ({np.nanmean(rhos > 0):.0%} positive)'
            print(f'    {mu:9s} ' + ' | '.join(f'{k}: {v}' for k, v in res.items()))

        trials.to_csv(f'{BASE}/features/cerqueira_trials.csv', index=False)
        win.to_csv(f'{BASE}/features/cerqueira_windows.csv.gz', index=False, compression='gzip')
        print(f'\n  saved: features/cerqueira_trials.csv ({len(trials)} rows), '
              f'features/cerqueira_windows.csv.gz ({len(win)} rows, {win.shape[1]} columns)')
    except Exception:
        traceback.print_exc(file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
