# ===== Audit 4: SWIFTIES task onset/offset from EMG activity (settles Rule E) =====
# Output also saved to Drive: fatigue_data/logs/audit4.txt

import os, zipfile, glob, datetime, contextlib, traceback, sys
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt

from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/fatigue_data'
LOG_PATH = f'{BASE}/logs/audit4.txt'
SW_LOCAL = '/content/data/swifties'
SW_ZIP_DRIVE = f'{BASE}/raw/SWIFTIES_EMG_and_SubjectData.zip'
FS = 1000
TASKS = ['StSh25', 'StSh45', 'DySh25', 'DySh45', 'StEl25', 'StEl45', 'DyEl25', 'DyEl45']
SOS = butter(4, [20, 450], btype='bandpass', fs=FS, output='sos')

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x)
    def flush(self):
        for st in self.s: st.flush()

def moving_rms(x, n):
    n = max(1, int(n))
    xp = np.pad(x.astype(float) ** 2, (n // 2, n - 1 - n // 2), mode='edge')
    c = np.cumsum(np.concatenate([[0.0], xp]))
    return np.sqrt((c[n:] - c[:-n]) / n)

def active_window(env, fs, frac=0.15, min_run_s=2.0):
    """Rest level = 1st percentile, activity level = median; threshold = rest + 15% of the gap,
    capped at 50% of the activity level; onset/offset = first/last 2-s stretch above threshold."""
    lo, mid = np.percentile(env, 1), np.median(env)
    # cap at half the activity level: if a trial has almost no rest, the 1st percentile is itself
    # activity, and without the cap the early (less fatigued, lower amplitude) part would be missed
    thr = min(lo + frac * (mid - lo), 0.5 * mid)
    above = env > thr
    run = int(min_run_s * fs)
    c = np.convolve(above.astype(np.int32), np.ones(run, dtype=np.int32), mode='valid')
    full = np.where(c == run)[0]
    if len(full) == 0:
        return np.nan, np.nan
    return full[0] / fs, (full[-1] + run) / fs

def sub_label(x):
    s = str(x).strip().replace('Sub', '')
    return f'Sub{int(float(s))}'

with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Audit 4 run at', datetime.datetime.now().isoformat())
    try:
        if not os.path.exists(f'{SW_LOCAL}/Subject_Data'):
            with zipfile.ZipFile(SW_ZIP_DRIVE) as z:
                z.extractall(SW_LOCAL)
        tt = pd.read_csv(f'{SW_LOCAL}/Subject_Data/Task_Times.csv').dropna(subset=['Sub'])
        tt['subject'] = tt['Sub'].map(sub_label)
        ttl = tt.melt(id_vars=['subject'], value_vars=TASKS, var_name='task', value_name='endurance_s')

        rows = []
        for sdir in sorted(glob.glob(f'{SW_LOCAL}/Sensor_Data/Sub*')):
            sub = os.path.basename(sdir)
            for t in TASKS:
                p = f'{sdir}/EMG/{t}.csv'
                if not os.path.exists(p):
                    continue
                df = pd.read_csv(p)
                time = df.iloc[:, 0].values.astype(float)
                M = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').fillna(0.0).values
                # band-pass each muscle, envelope, normalise by its own median so no muscle dominates
                envs = []
                for k in range(M.shape[1]):
                    e = moving_rms(sosfiltfilt(SOS, M[:, k]), 0.5 * FS)
                    med = np.median(e)
                    envs.append(e / med if med > 0 else e)
                env = moving_rms(np.mean(envs, axis=0), 2.0 * FS)   # 2-s smoothing as for Rotation
                on, off = active_window(env, FS)
                rows.append(dict(subject=sub, task=t, rec_s=time[-1], onset_s=on, offset_s=off,
                                 active_s=off - on, tail_s=time[-1] - off))
            print(f'  {sub} done')
        a = pd.DataFrame(rows).merge(ttl, on=['subject', 'task'], how='left')
        a['active_minus_endurance'] = a['active_s'] - a['endurance_s']
        a['offset_minus_endurance'] = a['offset_s'] - a['endurance_s']
        print('\n  trials analysed:', len(a))
        for c in ['onset_s', 'tail_s', 'active_minus_endurance', 'offset_minus_endurance']:
            print(f'  {c}: ' + repr(a[c].describe(percentiles=[.05, .25, .5, .75, .95]).round(2).to_dict()))
        print('\n  onset by task (median s):', a.groupby('task')['onset_s'].median().round(2).to_dict())
        print('  active minus endurance by task (median s):',
              a.groupby('task')['active_minus_endurance'].median().round(2).to_dict())
        print('\n  trials with onset > 3 s or |active - endurance| > 5 s:')
        flag = a[(a['onset_s'] > 3) | (a['active_minus_endurance'].abs() > 5)]
        print(f'  count {len(flag)}')
        print(flag.sort_values('active_minus_endurance').round(2).to_string(index=False))
        a.to_csv(f'{BASE}/logs/swifties_activity_windows.csv', index=False)
        print('  saved: logs/swifties_activity_windows.csv')
    except Exception:
        traceback.print_exc(file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
