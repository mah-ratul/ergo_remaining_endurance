# ===== Peek 3: Rotation integrity checks, Cerqueira trial file format, SWIFTIES listing =====
# Saves output to Drive: fatigue_data/logs/dataset_peek3.txt

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'remotezip'], check=True)

import io, os, re, zipfile, hashlib, datetime, collections, contextlib, traceback, shutil
import numpy as np, pandas as pd, requests
from remotezip import RemoteZip

from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/fatigue_data'
for sub in ['raw', 'features', 'results', 'logs']:
    os.makedirs(f'{BASE}/{sub}', exist_ok=True)
LOG_PATH = f'{BASE}/logs/dataset_peek3.txt'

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

def section(t):
    print('\n' + '=' * 100 + f'\n{t}\n' + '=' * 100)

ROT_URL = 'https://zenodo.org/records/8415066/files/WSD4FEDSRM.zip?download=1'
ROT_MD5 = '1e5d9db1a0e3a53a4ef27bcd4464b60a'
ROT_ZIP_DRIVE = f'{BASE}/raw/WSD4FEDSRM.zip'      # one 393 MB file kept in Drive
ROT_LOCAL = '/content/data/rotation'               # extracted fresh each session (fast, local disk)

TASK_OF_FOLDER = {   # folder name -> task code used in borg_data.csv
    '30-40_ internal rotation': 'task1_35i', '40-50_ internal rotation': 'task2_45i',
    '50-60_ internal rotation': 'task3_55i', '30-40_ external rotation': 'task4_35e',
    '40-50_ external rotation': 'task5_45e', '50-60_ external rotation': 'task6_55e',
}
FS_EMG, FS_IMU, FS_PPG = 1000, 100, 200

with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Peek 3 run at', datetime.datetime.now().isoformat())

    # =========================================================== ROTATION
    section('ROTATION: verified download, Borg checks, recording length vs reported trial length')
    try:
        if not os.path.exists(ROT_ZIP_DRIVE):
            tmp = '/content/rot_tmp.zip'
            subprocess.run(['wget', '-q', '-O', tmp, ROT_URL], check=True)
            got = md5(tmp)
            assert got == ROT_MD5, f'Checksum mismatch: {got}'
            shutil.copy(tmp, ROT_ZIP_DRIVE); os.remove(tmp)
            print('  Downloaded and verified, saved zip to Drive.')
        got = md5(ROT_ZIP_DRIVE)
        assert got == ROT_MD5, f'Checksum mismatch on Drive copy: {got}'
        print('  md5 OK:', got)
        if not os.path.exists(f'{ROT_LOCAL}/WSD4FEDSRM'):
            with zipfile.ZipFile(ROT_ZIP_DRIVE) as z:
                z.extractall(ROT_LOCAL)
        ROOT = f'{ROT_LOCAL}/WSD4FEDSRM'

        # ---- Borg table
        borg = pd.read_csv(f'{ROOT}/Borg data/borg_data.csv')
        borg.columns = [c.strip() for c in borg.columns]
        borg['subject'] = borg['subject'].ffill()
        tcols = [c for c in borg.columns if re.fullmatch(r'\d+_sec', c)]
        print(f'  Borg rows {len(borg)}, subjects {borg.subject.nunique()}, tasks per subject',
              borg.groupby('subject').size().value_counts().to_dict())
        print('  time columns:', tcols[0], '...', tcols[-1], f'({len(tcols)})')
        print('  end_of_trial values:', borg['end_of_trial'].value_counts().to_dict())
        L = borg['length_of_trial_(sec)']
        print('  trial length (s): min', L.min(), 'median', L.median(), 'max', L.max())
        print('  trial length by task (median):', borg.groupby('task_order')['length_of_trial_(sec)'].median().to_dict())

        # reversals, gaps, consistency of last rating with trial length
        n_rev, n_flat_end, n_gap, n_lenmismatch, rev_list = 0, 0, 0, 0, []
        for _, r in borg.iterrows():
            seq = [r['before_task']] + [r[c] for c in tcols]
            valid = [(i, v) for i, v in enumerate(seq) if pd.notna(v)]
            vals = [v for _, v in valid]
            idx = [i for i, _ in valid]
            if any(b - a < 0 for a, b in zip(vals, vals[1:])):
                n_rev += 1; rev_list.append((r['subject'], r['task_order'], vals))
            if idx != list(range(len(idx))):
                n_gap += 1
            last_t = 10 * (len(idx) - 1)                  # time of last 10-s rating
            if not (last_t <= r['length_of_trial_(sec)'] < last_t + 10 + 1e-9):
                n_lenmismatch += 1
        print(f'  trials with any DECREASE in Borg: {n_rev} of {len(borg)}')
        for x in rev_list[:15]:
            print('    ', x)
        print(f'  trials with missing ratings in the middle: {n_gap}')
        print(f'  trials whose reported length disagrees with the number of 10-s ratings: {n_lenmismatch}')

        # ---- recordings: lengths of EMG, IMU, PPG vs reported trial length
        rows = []
        for folder, task in TASK_OF_FOLDER.items():
            for s in range(1, 35):
                d = f'{ROOT}/EMG, IMU, and PPG data/{folder}/Subject {s}'
                if not os.path.isdir(d):
                    rows.append(dict(subject=f'subject_{s}', task=task, missing=True)); continue
                emg_files = sorted(os.listdir(f'{d}/EMG data'))
                n_emg = {f: sum(1 for _ in open(f'{d}/EMG data/{f}')) - 1 for f in emg_files}
                n_imu = sum(1 for _ in open(f'{d}/IMU data/Upper arm/acc_upper_arm.csv')) - 1
                n_ppg = sum(1 for _ in open(f'{d}/PPG data/ppg.csv')) - 1 if os.path.exists(f'{d}/PPG data/ppg.csv') else np.nan
                rows.append(dict(subject=f'subject_{s}', task=task, missing=False,
                                 n_muscles=len(emg_files), emg_equal=len(set(n_emg.values())) == 1,
                                 emg_s=max(n_emg.values()) / FS_EMG, imu_s=n_imu / FS_IMU, ppg_s=n_ppg / FS_PPG))
        rec = pd.DataFrame(rows)
        print('\n  missing recordings:', int(rec['missing'].sum()))
        rec = rec[~rec['missing']]
        print('  muscles per recording:', rec['n_muscles'].value_counts().to_dict(),
              '| muscle files with equal length:', int(rec['emg_equal'].sum()), 'of', len(rec))
        print('  muscle file names:', emg_files)
        m = rec.merge(borg.rename(columns={'task_order': 'task'})[['subject', 'task', 'length_of_trial_(sec)']],
                      on=['subject', 'task'], how='left')
        m['emg_minus_reported'] = m['emg_s'] - m['length_of_trial_(sec)']
        m['imu_minus_emg'] = m['imu_s'] - m['emg_s']
        m['ppg_minus_emg'] = m['ppg_s'] - m['emg_s']
        for c in ['emg_minus_reported', 'imu_minus_emg', 'ppg_minus_emg']:
            print(f'  {c} (s): ' + m[c].describe(percentiles=[.05, .5, .95]).round(3).to_dict().__repr__())
        print('  recordings SHORTER than the reported trial:', int((m['emg_minus_reported'] < 0).sum()))
        print('  first 12 rows:')
        print(m[['subject', 'task', 'length_of_trial_(sec)', 'emg_s', 'imu_s', 'ppg_s', 'emg_minus_reported']]
              .head(12).to_string(index=False))
        m.to_csv(f'{BASE}/logs/rotation_recording_lengths.csv', index=False)

        # ---- EMG amplitude resolution (values look rounded to 0.001 mV)
        print('\n  EMG resolution check on 6 recordings:')
        for _, r in m.sample(6, random_state=20261202).iterrows():
            folder = {v: k for k, v in TASK_OF_FOLDER.items()}[r['task']]
            s = r['subject'].split('_')[1]
            x = pd.read_csv(f'{ROOT}/EMG, IMU, and PPG data/{folder}/Subject {s}/EMG data/anterior_deltoid.csv').iloc[:, 0].values
            steps = np.diff(np.unique(np.round(x, 6)))
            print(f'    {r["subject"]} {r["task"]}: smallest step {steps.min():.4g} mV, std {x.std():.4g} mV '
                  f'= {x.std()/steps.min():.1f} steps, share of exact zeros {np.mean(x == 0):.3f}, '
                  f'distinct values {len(np.unique(x))}')
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # =========================================================== CERQUEIRA
    section('CERQUEIRA: one trial EMG file header, timing, label file timing')
    try:
        with RemoteZip('https://zenodo.org/records/14182446/files/sEMG_data.zip?download=1') as z:
            raw = z.read('sEMG_data/subject_4.zip')
        with zipfile.ZipFile(io.BytesIO(raw)) as iz:
            for name in ['subject_4/trial_3.csv', 'subject_4/MVC/subject_4_MVC_R_DELTOID_ANTERIOR.csv']:
                df = pd.read_csv(iz.open(name))
                print(f'\n  [{name}] shape {df.shape}')
                print('  columns:')
                for c in df.columns:
                    print('    ', c)
                t = df.iloc[:, 0].values
                dt = np.diff(t)
                print(f'  time: start {t[0]:.4f}, end {t[-1]:.3f} s, median step {np.median(dt):.7f} '
                      f'-> {1/np.median(dt):.2f} Hz, irregular steps {np.mean(np.abs(dt - np.median(dt)) > 1e-6):.4f}')
                print(df.head(3).to_string())
        with RemoteZip('https://zenodo.org/records/14182446/files/self_perceived_fatigue_index.zip?download=1') as z:
            lab = z.read('self_perceived_fatigue_index/subject_4.zip')
        with zipfile.ZipFile(io.BytesIO(lab)) as iz:
            for tr in [3, 9]:
                y = pd.read_csv(iz.open(f'subject_4/trial_{tr}.csv'))
                ch = y['label'].diff().fillna(0) != 0
                print(f'\n  labels trial_{tr}: {len(y)} rows, time {y.time.iloc[0]:.3f} to {y.time.iloc[-1]:.2f} s, '
                      f'values {y.label.value_counts().sort_index().to_dict()}')
                print('   label changes at (s):', y.loc[ch, ['time', 'label']].values.tolist())
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # =========================================================== SWIFTIES
    section('SWIFTIES (record 15172815): README, description, summary sheet, zip listings')
    try:
        js = requests.get('https://zenodo.org/api/records/15172815', timeout=120).json()
        files = js.get('files') or []
        if isinstance(files, dict):
            files = list(files.get('entries', {}).values())
        cat = {(f.get('key') or f.get('filename')): (f.get('links') or {}).get('self') for f in files}
        for key in ['README.txt', 'description.txt']:
            txt = requests.get(cat[key], timeout=120).content.decode('utf-8', errors='replace')
            print(f'\n  [{key}]')
            for ln in txt.splitlines()[:250]:
                print('    ' + ln[:250])
        sheets = pd.read_excel(io.BytesIO(requests.get(cat['SensorDataSummary.xlsx'], timeout=120).content),
                               sheet_name=None)
        for sh, df in sheets.items():
            with pd.option_context('display.max_columns', 40, 'display.width', 250):
                print(f'\n  [SensorDataSummary.xlsx / {sh}] shape {df.shape}')
                print(df.head(40).to_string())
        for key in ['Subject_Data.zip', 'Sensor_Data.zip']:
            with RemoteZip(cat[key], support_suffix_range=False) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                print(f'\n  {key}: {len(infos)} files, {sum(i.file_size for i in infos)/1e9:.2f} GB uncompressed; types',
                      dict(collections.Counter(os.path.splitext(i.filename)[1].lower() for i in infos)))
                lvl = collections.Counter('/'.join(i.filename.split('/')[:3]) for i in infos)
                print('  folders (3 levels, first 50):')
                for k, v in list(lvl.items())[:50]:
                    print(f'    {k}: {v}')
                emg = [i for i in infos if 'emg' in i.filename.lower()]
                print(f'  EMG-named files: {len(emg)}, {sum(i.file_size for i in emg)/1e9:.2f} GB')
                for i in emg[:20]:
                    print(f'    {i.filename}  ({i.file_size/1e6:.2f} MB)')
                small = [i for i in infos if i.file_size < 3e6 and i.filename.lower().endswith(('.csv', '.txt', '.xlsx'))]
                for i in emg[:1] + small[:4]:
                    print(f'\n  [{i.filename}]')
                    if i.filename.lower().endswith('.xlsx'):
                        for sh, df in pd.read_excel(io.BytesIO(z.read(i.filename)), sheet_name=None).items():
                            with pd.option_context('display.max_columns', 40, 'display.width', 250):
                                print(f'   sheet {sh} shape {df.shape}'); print(df.head(12).to_string())
                    else:
                        with z.open(i.filename) as fh:
                            for ln in fh.read(20000).decode('utf-8', errors='replace').splitlines()[:8]:
                                print('    ' + ln[:250])
    except Exception:
        traceback.print_exc(file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
