# ===== Audit 1: Rotation timing and SWIFTIES extraction + label checks =====
# Output also saved to Drive: fatigue_data/logs/audit1.txt
# Rotation must already be in Drive (Peek 3 saved it). SWIFTIES EMG (about 1.2 GB) is extracted
# from Zenodo once and stored in Drive as a single zip.

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'remotezip'], check=True)

import io, os, re, zipfile, hashlib, datetime, contextlib, traceback, shutil, glob
import numpy as np, pandas as pd, requests
from remotezip import RemoteZip

from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/fatigue_data'
for sub in ['raw', 'features', 'results', 'logs']:
    os.makedirs(f'{BASE}/{sub}', exist_ok=True)
LOG_PATH = f'{BASE}/logs/audit1.txt'
SEED = 20261202

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x)
    def flush(self):
        for st in self.s: st.flush()

def section(t):
    print('\n' + '=' * 100 + f'\n{t}\n' + '=' * 100)

def md5(path, chunk=2**20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

def moving_rms(x, n):
    """Centred moving RMS with edge padding (no artificial drop at the ends)."""
    n = max(1, int(n))
    xp = np.pad(x.astype(float) ** 2, (n // 2, n - 1 - n // 2), mode='edge')
    return np.sqrt(np.convolve(xp, np.ones(n) / n, mode='valid'))

def active_window(mag, fs, smooth_s=2.0, frac=0.15, min_run_s=2.0):
    """Movement onset/offset from angular-velocity magnitude.
    The 2-s moving RMS spans whole movement cycles, so it stays high during rhythmic movement.
    Threshold = rest level + frac * (movement level - rest level), with rest level = 1st percentile
    and movement level = median of the envelope. Onset/offset = first/last 2-s stretch above threshold."""
    env = moving_rms(mag, smooth_s * fs)
    lo, mid = np.percentile(env, 1), np.median(env)
    thr = lo + frac * (mid - lo)
    above = env > thr
    run = int(min_run_s * fs)
    c = np.convolve(above.astype(int), np.ones(run, dtype=int), mode='valid')
    full = np.where(c == run)[0]
    if len(full) == 0:
        return np.nan, np.nan, thr
    return full[0] / fs, (full[-1] + run) / fs, thr

ROT_MD5 = '1e5d9db1a0e3a53a4ef27bcd4464b60a'
ROT_ZIP_DRIVE = f'{BASE}/raw/WSD4FEDSRM.zip'
ROT_LOCAL = '/content/data/rotation'
TASK_OF_FOLDER = {
    '30-40_ internal rotation': 'task1_35i', '40-50_ internal rotation': 'task2_45i',
    '50-60_ internal rotation': 'task3_55i', '30-40_ external rotation': 'task4_35e',
    '40-50_ external rotation': 'task5_45e', '50-60_ external rotation': 'task6_55e',
}
SW_REC = '15172815'
SW_LOCAL = '/content/data/swifties'
SW_EMG_ZIP_DRIVE = f'{BASE}/raw/SWIFTIES_EMG_and_SubjectData.zip'

with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Audit 1 run at', datetime.datetime.now().isoformat())

    # =========================================================== ROTATION
    section('ROTATION: flagged trials, and movement onset/offset from the upper-arm gyroscope')
    try:
        assert os.path.exists(ROT_ZIP_DRIVE), 'Rotation zip not in Drive; run Peek 3 first'
        assert md5(ROT_ZIP_DRIVE) == ROT_MD5, 'Rotation checksum mismatch'
        if not os.path.exists(f'{ROT_LOCAL}/WSD4FEDSRM'):
            with zipfile.ZipFile(ROT_ZIP_DRIVE) as z:
                z.extractall(ROT_LOCAL)
        ROOT = f'{ROT_LOCAL}/WSD4FEDSRM'
        borg = pd.read_csv(f'{ROOT}/Borg data/borg_data.csv')
        borg.columns = [c.strip() for c in borg.columns]
        borg['subject'] = borg['subject'].ffill()
        tcols = [c for c in borg.columns if re.fullmatch(r'\d+_sec', c)]
        borg['n_ratings'] = borg[tcols].notna().sum(axis=1)
        borg['last_rating_t'] = 10 * borg['n_ratings']
        bad_len = borg[~((borg['last_rating_t'] <= borg['length_of_trial_(sec)']) &
                         (borg['length_of_trial_(sec)'] < borg['last_rating_t'] + 10))]
        print('  Trials whose reported length disagrees with the number of 10-s ratings:')
        print(bad_len[['subject', 'task_order', 'n_ratings', 'last_rating_t', 'length_of_trial_(sec)']]
              .to_string(index=False))
        print('  Trials with length >= 250 s (last rating column is 250_sec):')
        print(borg.loc[borg['length_of_trial_(sec)'] >= 240, ['subject', 'task_order', 'n_ratings',
              'length_of_trial_(sec)']].to_string(index=False))
        # plateau at 19 before reaching 20
        def plateau19(r):
            v = [r[c] for c in tcols if pd.notna(r[c])]
            n = 0
            for x in reversed(v):
                if x == 19: n += 1
                else: break
            return 10 * n
        borg['secs_at_19_before_end'] = borg.apply(plateau19, axis=1)
        print('  Seconds spent at Borg 19 just before ending (median, 90th pct, max):',
              borg['secs_at_19_before_end'].median(), borg['secs_at_19_before_end'].quantile(.9),
              borg['secs_at_19_before_end'].max())

        g = pd.read_csv(f'{BASE}/logs/rotation_recording_lengths.csv')
        print('\n  Recordings SHORTER than the reported trial (EMG length minus reported length, s):')
        print(g.loc[g['emg_minus_reported'] < 0, ['subject', 'task', 'length_of_trial_(sec)', 'emg_s',
              'emg_minus_reported']].sort_values('emg_minus_reported').to_string(index=False))

        # movement onset/offset for every trial
        gy_cols = None
        rows = []
        for folder, task in TASK_OF_FOLDER.items():
            for s in range(1, 35):
                f = f'{ROOT}/EMG, IMU, and PPG data/{folder}/Subject {s}/IMU data/Upper arm/gyr_upper_arm.csv'
                gy = pd.read_csv(f)
                if gy_cols is None:
                    gy_cols = list(gy.columns); print('\n  gyroscope columns:', gy_cols)
                mag = np.linalg.norm(gy.iloc[:, :3].values.astype(float), axis=1)
                on, off, thr = active_window(mag, 100)
                rows.append(dict(subject=f'subject_{s}', task=task, rec_s=len(gy) / 100,
                                 onset_s=on, offset_s=off, active_s=off - on))
        act = pd.DataFrame(rows).merge(
            borg.rename(columns={'task_order': 'task'})[['subject', 'task', 'length_of_trial_(sec)']],
            on=['subject', 'task'])
        act['active_minus_reported'] = act['active_s'] - act['length_of_trial_(sec)']
        act['tail_after_offset_s'] = act['rec_s'] - act['offset_s']
        for c in ['onset_s', 'tail_after_offset_s', 'active_minus_reported']:
            print(f'  {c}: ' + repr(act[c].describe(percentiles=[.05, .25, .5, .75, .95]).round(2).to_dict()))
        print('  trials where |active - reported| > 3 s:', int((act['active_minus_reported'].abs() > 3).sum()))
        print(act.loc[act['active_minus_reported'].abs() > 3].sort_values('active_minus_reported')
              .head(25).round(2).to_string(index=False))
        act.to_csv(f'{BASE}/logs/rotation_activity_windows.csv', index=False)
        print('  saved: logs/rotation_activity_windows.csv')
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # =========================================================== SWIFTIES
    section('SWIFTIES: extract EMG + subject data once, then audit labels and durations')
    try:
        if not os.path.exists(SW_EMG_ZIP_DRIVE):
            js = requests.get(f'https://zenodo.org/api/records/{SW_REC}', timeout=120).json()
            files = js.get('files') or []
            if isinstance(files, dict):
                files = list(files.get('entries', {}).values())
            cat = {(f.get('key') or f.get('filename')): (f.get('links') or {}).get('self') for f in files}
            os.makedirs(SW_LOCAL, exist_ok=True)
            with RemoteZip(cat['Subject_Data.zip'], support_suffix_range=False) as z:
                z.extractall(SW_LOCAL)
            with RemoteZip(cat['Sensor_Data.zip'], support_suffix_range=False) as z:
                emg = [i.filename for i in z.infolist() if '/EMG/' in i.filename and not i.is_dir()]
                print(f'  extracting {len(emg)} EMG files ...')
                for k, name in enumerate(emg, 1):
                    z.extract(name, SW_LOCAL)
                    if k % 50 == 0:
                        print(f'    {k}/{len(emg)}')
            with zipfile.ZipFile(SW_EMG_ZIP_DRIVE, 'w', zipfile.ZIP_DEFLATED) as out:
                for p in glob.glob(f'{SW_LOCAL}/**/*', recursive=True):
                    if os.path.isfile(p):
                        out.write(p, os.path.relpath(p, SW_LOCAL))
            print('  saved to Drive:', SW_EMG_ZIP_DRIVE, f'{os.path.getsize(SW_EMG_ZIP_DRIVE)/1e9:.2f} GB')
        elif not os.path.exists(f'{SW_LOCAL}/Subject_Data'):
            with zipfile.ZipFile(SW_EMG_ZIP_DRIVE) as z:
                z.extractall(SW_LOCAL)
        print('  SWIFTIES zip md5 (record this):', md5(SW_EMG_ZIP_DRIVE))

        SD = f'{SW_LOCAL}/Subject_Data'
        tt = pd.read_csv(f'{SD}/Task_Times.csv')
        print('\n  Task_Times.csv columns:', list(tt.columns)); print(tt.head(5).to_string(index=False))
        for f in ['Forces_Sh.csv', 'Forces_El.csv', 'Personal_Info.csv']:
            d = pd.read_csv(f'{SD}/{f}')
            print(f'\n  {f} columns:', list(d.columns)); print(d.head(3).to_string(index=False))

        TASKS = ['StSh25', 'StSh45', 'DySh25', 'DySh45', 'StEl25', 'StEl45', 'DyEl25', 'DyEl45']
        problems, rows = [], []
        for t in TASKS:
            b = pd.read_csv(f'{SD}/Borg_RPE/{t}.csv')
            if t == TASKS[0]:
                print(f'\n  Borg file layout ({t}): shape {b.shape}; first column values:',
                      b.iloc[:, 0].astype(str).tolist())
            first = b.columns[0]
            is_num = pd.to_numeric(b[first], errors='coerce').notna()
            ratings, extra = b[is_num].copy(), b[~is_num].copy()
            ratings[first] = pd.to_numeric(ratings[first])
            for sub in [c for c in b.columns if c.startswith('Sub')]:
                v = pd.to_numeric(ratings[sub], errors='coerce')
                times = ratings.loc[v.notna(), first].values
                vals = v.dropna().values
                for tm, val in zip(times, vals):
                    if not (6 <= val <= 20):
                        problems.append((t, sub, float(tm), float(val), 'out of range 6-20'))
                d = np.diff(vals)
                for i in np.where(d < 0)[0]:
                    problems.append((t, sub, float(times[i + 1]), float(vals[i + 1]), f'decrease from {vals[i]}'))
                rows.append(dict(task=t, subject=sub, n_ratings=len(vals),
                                 last_rating_t=times[-1] if len(times) else np.nan,
                                 last_rating=vals[-1] if len(vals) else np.nan))
            if len(extra):
                print(f'  {t}: non-numeric rows in first column:', extra[first].tolist())
        prob = pd.DataFrame(problems, columns=['task', 'subject', 'time_s', 'value', 'issue'])
        print(f'\n  Borg problems found: {len(prob)}')
        print(prob.to_string(index=False))
        prob.to_csv(f'{BASE}/logs/swifties_borg_problems.csv', index=False)

        # EMG durations vs task times
        erows = []
        for sdir in sorted(glob.glob(f'{SW_LOCAL}/Sensor_Data/Sub*')):
            sub = os.path.basename(sdir)
            for t in TASKS:
                p = f'{sdir}/EMG/{t}.csv'
                if not os.path.exists(p):
                    erows.append(dict(subject=sub, task=t, emg_present=False)); continue
                e = pd.read_csv(p, usecols=[0])
                tcol = e.iloc[:, 0].values
                erows.append(dict(subject=sub, task=t, emg_present=True, emg_rows=len(e),
                                  emg_t_end=float(tcol[-1]), emg_dt_median=float(np.median(np.diff(tcol)))))
        emg = pd.DataFrame(erows)
        print(f'\n  EMG task files present: {int(emg.emg_present.sum())} of {len(emg)}; missing:')
        print(emg.loc[~emg.emg_present, ['subject', 'task']].to_string(index=False))
        print('  EMG time step (median over files):', emg['emg_dt_median'].median(),
              '| unique steps:', sorted(emg['emg_dt_median'].dropna().round(6).unique())[:5])
        subcol = tt.columns[0]
        ttl = tt.melt(id_vars=[c for c in tt.columns if c not in TASKS], value_vars=TASKS,
                      var_name='task', value_name='endurance_s')
        ttl['subject'] = 'Sub' + ttl[subcol].astype(str).str.replace('Sub', '', regex=False)
        m = emg.merge(ttl[['subject', 'task', 'endurance_s']], on=['subject', 'task'], how='left')
        m['emg_minus_endurance'] = m['emg_t_end'] - m['endurance_s']
        print('  EMG end time minus recorded endurance time (s): ' +
              repr(m['emg_minus_endurance'].describe(percentiles=[.05, .5, .95]).round(2).to_dict()))
        print('  files where EMG is SHORTER than endurance by > 2 s:')
        print(m.loc[m['emg_minus_endurance'] < -2, ['subject', 'task', 'endurance_s', 'emg_t_end',
              'emg_minus_endurance']].round(2).to_string(index=False))
        m.to_csv(f'{BASE}/logs/swifties_emg_vs_endurance.csv', index=False)
        print('  endurance time by task (median s):', ttl.groupby('task')['endurance_s'].median().to_dict())
    except Exception:
        traceback.print_exc(file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
