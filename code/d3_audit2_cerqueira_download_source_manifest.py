# ===== Audit 2: SWIFTIES timing fix, flagged Borg context, source checksums, full Cerqueira audit =====
# Output also saved to Drive: fatigue_data/logs/audit2.txt

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'remotezip'], check=True)

import io, os, re, zipfile, hashlib, datetime, contextlib, traceback, shutil, glob, json
import numpy as np, pandas as pd, requests

from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/fatigue_data'
for sub in ['raw', 'features', 'results', 'logs']:
    os.makedirs(f'{BASE}/{sub}', exist_ok=True)
LOG_PATH = f'{BASE}/logs/audit2.txt'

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

def zenodo_files(rec):
    js = requests.get(f'https://zenodo.org/api/records/{rec}', timeout=120).json()
    files = js.get('files') or []
    if isinstance(files, dict):
        files = list(files.get('entries', {}).values())
    out = {}
    for f in files:
        key = f.get('key') or f.get('filename')
        out[key] = dict(size=f.get('size') or f.get('filesize'),
                        checksum=f.get('checksum'),
                        link=(f.get('links') or {}).get('self') or (f.get('links') or {}).get('content'))
    return js.get('id'), out

def sub_label(x):
    """'3', '3.0', 3.0, 'Sub3' -> 'Sub3'."""
    s = str(x).strip().replace('Sub', '')
    return f'Sub{int(float(s))}'

SW_LOCAL = '/content/data/swifties'
SW_ZIP_DRIVE = f'{BASE}/raw/SWIFTIES_EMG_and_SubjectData.zip'
CQ_REC = '14182446'
CQ_ZIP_DRIVE = f'{BASE}/raw/Cerqueira_sEMG_data.zip'
CQ_LAB_DRIVE = f'{BASE}/raw/Cerqueira_self_perceived_fatigue_index.zip'
CQ_LOCAL = '/content/data/cerqueira'
TASKS = ['StSh25', 'StSh45', 'DySh25', 'DySh45', 'StEl25', 'StEl45', 'DyEl25', 'DyEl45']

with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Audit 2 run at', datetime.datetime.now().isoformat())

    # =========================================================== CHECKSUMS
    section('Official Zenodo checksums of all source files (for the reproducibility record)')
    manifest = {}
    try:
        for name, rec in [('Rotation', '8415066'), ('SWIFTIES', '15172815'), ('Cerqueira', CQ_REC)]:
            rid, files = zenodo_files(rec)
            manifest[name] = {'record': rid, 'files': {k: {kk: v[kk] for kk in ['size', 'checksum']}
                                                       for k, v in files.items()}}
            print(f'  {name} (record {rid}):')
            for k, v in files.items():
                print(f'    {k}: {v["size"]} bytes, {v["checksum"]}')
        with open(f'{BASE}/logs/source_manifest.json', 'w') as f:
            json.dump(manifest, f, indent=1)
        print('  saved: logs/source_manifest.json')
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # =========================================================== SWIFTIES
    section('SWIFTIES: EMG length vs endurance time (fixed), end-of-task rows, flagged rating context')
    try:
        if not os.path.exists(f'{SW_LOCAL}/Subject_Data'):
            with zipfile.ZipFile(SW_ZIP_DRIVE) as z:
                z.extractall(SW_LOCAL)
        SD = f'{SW_LOCAL}/Subject_Data'
        tt = pd.read_csv(f'{SD}/Task_Times.csv').dropna(subset=['Sub'])
        tt['subject'] = tt['Sub'].map(sub_label)
        ttl = tt.melt(id_vars=['subject', 'Group'], value_vars=TASKS, var_name='task', value_name='endurance_s')

        # end-of-task rows in each Borg file vs Task_Times
        end_rows, ctx = [], []
        flagged = {('StSh45', 'Sub31'), ('DySh45', 'Sub18'), ('DySh45', 'Sub32'), ('StEl25', 'Sub29'),
                   ('DyEl25', 'Sub8'), ('DyEl45', 'Sub19'), ('DyEl45', 'Sub28')}
        for t in TASKS:
            b = pd.read_csv(f'{SD}/Borg_RPE/{t}.csv')
            first = b.columns[0]
            lab = b[first].astype(str).str.strip()
            num = pd.to_numeric(b[first], errors='coerce')
            for sub in [c for c in b.columns if c.startswith('Sub')]:
                be = pd.to_numeric(b.loc[lab == 'Borg_End_of_Task', sub], errors='coerce')
                te = pd.to_numeric(b.loc[lab == 'Time_End_of_Task', sub], errors='coerce')
                end_rows.append(dict(task=t, subject=sub_label(sub),
                                     borg_end=be.iloc[0] if len(be) else np.nan,
                                     time_end=te.iloc[0] if len(te) else np.nan))
                if (t, sub) in flagged:
                    seq = list(zip(num[num.notna()].astype(int), b.loc[num.notna(), sub]))
                    ctx.append(f'    {t} {sub}: ' + ', '.join(f'{tm}s={v}' for tm, v in seq if pd.notna(v)))
        er = pd.DataFrame(end_rows).merge(ttl, on=['subject', 'task'], how='left')
        print('  Borg_End_of_Task values:', er['borg_end'].value_counts(dropna=False).to_dict())
        er['time_end_minus_tasktimes'] = er['time_end'] - er['endurance_s']
        print('  Time_End_of_Task minus Task_Times (s):',
              er['time_end_minus_tasktimes'].describe().round(2).to_dict())
        print('  disagreements (|diff| > 1 s):')
        print(er.loc[er['time_end_minus_tasktimes'].abs() > 1].to_string(index=False))
        print('\n  Full rating sequences of flagged trials:')
        print('\n'.join(ctx))

        erows = []
        for sdir in sorted(glob.glob(f'{SW_LOCAL}/Sensor_Data/Sub*')):
            sub = os.path.basename(sdir)
            for t in TASKS:
                p = f'{sdir}/EMG/{t}.csv'
                if os.path.exists(p):
                    tcol = pd.read_csv(p, usecols=[0]).iloc[:, 0].values
                    erows.append(dict(subject=sub, task=t, emg_t_start=float(tcol[0]), emg_t_end=float(tcol[-1]),
                                      n=len(tcol), nan_time=int(np.isnan(tcol).sum())))
        emg = pd.DataFrame(erows).merge(ttl, on=['subject', 'task'], how='left')
        emg['emg_minus_endurance'] = emg['emg_t_end'] - emg['endurance_s']
        print('\n  EMG files matched to an endurance time:', int(emg['endurance_s'].notna().sum()), 'of', len(emg))
        print('  EMG end minus endurance (s):', emg['emg_minus_endurance']
              .describe(percentiles=[.05, .25, .5, .75, .95]).round(2).to_dict())
        print('  EMG SHORTER than endurance by > 2 s:')
        print(emg.loc[emg['emg_minus_endurance'] < -2].sort_values('emg_minus_endurance')
              .round(2).to_string(index=False))
        print('  EMG LONGER than endurance by > 10 s (count):', int((emg['emg_minus_endurance'] > 10).sum()))
        emg.to_csv(f'{BASE}/logs/swifties_emg_vs_endurance.csv', index=False)
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # =========================================================== CERQUEIRA
    section('CERQUEIRA: full download (once), then every trial: channels, durations, labels')
    try:
        _, cq = zenodo_files(CQ_REC)
        for key, dst in [('sEMG_data.zip', CQ_ZIP_DRIVE), ('self_perceived_fatigue_index.zip', CQ_LAB_DRIVE)]:
            expected = (cq[key]['checksum'] or '').replace('md5:', '')
            if not os.path.exists(dst):
                tmp = f'/content/{key}'
                subprocess.run(['wget', '-q', '-O', tmp, cq[key]['link']], check=True)
                got = md5(tmp)
                assert got == expected, f'{key}: checksum {got} != {expected}'
                shutil.copy(tmp, dst); os.remove(tmp)
            got = md5(dst)
            print(f'  {key}: md5 {got} {"OK" if got == expected else "MISMATCH, expected " + expected}')
        os.makedirs(CQ_LOCAL, exist_ok=True)

        protocol_side = {tr: ('R' if tr % 2 == 1 else 'L') for tr in range(1, 13)}
        rows, mvc_rows = [], []
        with zipfile.ZipFile(CQ_ZIP_DRIVE) as Z, zipfile.ZipFile(CQ_LAB_DRIVE) as ZL:
            for s in range(1, 14):
                with zipfile.ZipFile(io.BytesIO(Z.read(f'sEMG_data/subject_{s}.zip'))) as iz, \
                     zipfile.ZipFile(io.BytesIO(ZL.read(f'self_perceived_fatigue_index/subject_{s}.zip'))) as il:
                    names = iz.namelist()
                    for mv in [n for n in names if '/MVC/' in n and n.endswith('.csv')]:
                        t = pd.read_csv(iz.open(mv), usecols=[0]).iloc[:, 0].values
                        dt = np.diff(t)
                        mvc_rows.append(dict(subject=s, file=os.path.basename(mv), dur=t[-1] - t[0],
                                             fs_median=1 / np.median(dt), irregular=float(np.mean(
                                                 np.abs(dt - np.median(dt)) > 1e-6))))
                    for tr in range(1, 13):
                        nm = f'subject_{s}/trial_{tr}.csv'
                        if nm not in names:
                            rows.append(dict(subject=s, trial=tr, emg_present=False)); continue
                        head = pd.read_csv(iz.open(nm), nrows=2)
                        chans = [c for c in head.columns if 'EMG' in c]
                        sides = sorted({c.strip()[0] for c in chans})
                        t = pd.read_csv(iz.open(nm), usecols=[0]).iloc[:, 0].values
                        lab_nm = f'subject_{s}/trial_{tr}.csv'
                        if lab_nm in il.namelist():
                            y = pd.read_csv(il.open(lab_nm))
                            lab = y['label'].values
                            ch = np.where(np.diff(lab) != 0)[0]
                            change_t = [float(y['time'].iloc[i + 1]) for i in ch]
                            rows.append(dict(subject=s, trial=tr, emg_present=True, n_chan=len(chans),
                                             sides=''.join(sides), side_expected=protocol_side[tr],
                                             emg_end=float(t[-1]), fs=1 / np.median(np.diff(t)),
                                             label_end=float(y['time'].iloc[-1]),
                                             label_values=''.join(map(str, sorted(set(lab.tolist())))),
                                             label_decreases=int((np.diff(lab) < 0).sum()),
                                             t_to_1=next((c for c, i in zip(change_t, ch) if lab[i + 1] == 1), np.nan),
                                             t_to_2=next((c for c, i in zip(change_t, ch) if lab[i + 1] == 2), np.nan),
                                             channels='; '.join(c.split(':')[0] for c in chans)))
                        else:
                            rows.append(dict(subject=s, trial=tr, emg_present=True, label_present=False))
                print(f'  subject {s} done')
        cqa = pd.DataFrame(rows)
        cqa['emg_minus_label'] = cqa['emg_end'] - cqa['label_end']
        print('\n  trials:', len(cqa), '| EMG present:', int(cqa['emg_present'].sum()))
        print('  channels per trial:', cqa['n_chan'].value_counts().to_dict())
        print('  channel side matches protocol (odd = R, even = L):',
              int((cqa['sides'] == cqa['side_expected']).sum()), 'of', int(cqa['sides'].notna().sum()))
        print(cqa.loc[cqa['sides'] != cqa['side_expected'], ['subject', 'trial', 'sides', 'side_expected',
              'channels']].to_string(index=False))
        print('  EMG sampling rate (Hz) values:', sorted(cqa['fs'].dropna().round(2).unique()))
        print('  label values present:', cqa['label_values'].value_counts().to_dict())
        print('  trials with ANY label decrease:', int((cqa['label_decreases'] > 0).sum()))
        print('  trial duration (label end, s):', cqa['label_end'].describe().round(1).to_dict())
        print('  EMG end minus label end (s):', cqa['emg_minus_label']
              .describe(percentiles=[.05, .5, .95]).round(2).to_dict())
        print('  EMG SHORTER than labels by > 2 s:')
        print(cqa.loc[cqa['emg_minus_label'] < -2, ['subject', 'trial', 'emg_end', 'label_end',
              'emg_minus_label']].round(2).to_string(index=False))
        cqa['frac_to_1'] = cqa['t_to_1'] / cqa['label_end']
        cqa['frac_to_2'] = cqa['t_to_2'] / cqa['label_end']
        print('  time of first level-1 report as fraction of trial:', cqa['frac_to_1'].describe().round(2).to_dict())
        print('  time of first level-2 report as fraction of trial:', cqa['frac_to_2'].describe().round(2).to_dict())
        cqa.to_csv(f'{BASE}/logs/cerqueira_trial_audit.csv', index=False)
        mv = pd.DataFrame(mvc_rows)
        print('\n  MVC files:', len(mv), '| sampling rate (Hz):', mv['fs_median'].round(1).value_counts().to_dict())
        print('  MVC share of irregular time steps:', mv['irregular'].describe().round(3).to_dict())
        mv.to_csv(f'{BASE}/logs/cerqueira_mvc_audit.csv', index=False)
        print('  saved: logs/cerqueira_trial_audit.csv, logs/cerqueira_mvc_audit.csv')
    except Exception:
        traceback.print_exc(file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
