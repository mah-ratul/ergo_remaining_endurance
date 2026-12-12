# ===== Peek 2: targeted look at the files we actually need =====
# Rotation: Borg, README/description, MVIC, demographics, one EMG file, list of conditions
# Cerqueira: full protocol sheet, one subject's fatigue-label zip, one subject's (smallest) EMG zip
# SWIFTIES: real file names from the Zenodo API, then listings
# Output is also saved to Drive: fatigue_data/logs/dataset_peek2.txt

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'remotezip'], check=True)

import io, os, zipfile, datetime, collections, contextlib, traceback
import requests, pandas as pd
from remotezip import RemoteZip

try:
    from google.colab import drive
    drive.mount('/content/drive')
    LOG_DIR = '/content/drive/MyDrive/fatigue_data/logs'
except ImportError:
    LOG_DIR = './logs'
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = f'{LOG_DIR}/dataset_peek2.txt'

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x)
    def flush(self):
        for st in self.s: st.flush()

def head_text(raw, n=10, label=''):
    lines = raw.decode('utf-8', errors='replace').splitlines()
    print(f'  [{label}] {len(lines)} lines in total; first {min(n, len(lines))}:')
    for ln in lines[:n]:
        print('    ' + ln[:300])
    return lines

def show_df(df, rows=60, label=''):
    with pd.option_context('display.max_columns', 40, 'display.width', 250, 'display.max_colwidth', 45):
        print(f'  [{label}] shape {df.shape}')
        print(df.head(rows).to_string())

def section(t):
    print('\n' + '=' * 100 + f'\n{t}\n' + '=' * 100)

with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Peek 2 run at', datetime.datetime.now().isoformat())

    # ------------------------------------------------------------------ ROTATION
    section('ROTATION: key small files, conditions, one EMG file')
    try:
        url = 'https://zenodo.org/records/8415066/files/WSD4FEDSRM.zip?download=1'
        with RemoteZip(url) as z:
            names = [i.filename for i in z.infolist() if not i.is_dir()]
            R = 'WSD4FEDSRM/'
            for f in ['README.txt', 'description.txt']:
                head_text(z.read(R + f), n=200, label=f)
            for f in names:
                if f.endswith('.csv') and not f.startswith(R + 'EMG, IMU, and PPG data/'):
                    print()
                    df = pd.read_csv(io.BytesIO(z.read(f)))
                    show_df(df, rows=12, label=f)
                    if 'borg' in f.lower():
                        print('  Borg columns:', list(df.columns))
            # conditions and subjects
            data_files = [f for f in names if f.startswith(R + 'EMG, IMU, and PPG data/')]
            cond = collections.defaultdict(set)
            for f in data_files:
                parts = f.split('/')
                if len(parts) > 3:
                    cond[parts[2]].add(parts[3])
            print('\n  Conditions (folder) -> number of subject folders:')
            for c in sorted(cond):
                subs = sorted(cond[c], key=lambda s: int(''.join(ch for ch in s if ch.isdigit()) or 0))
                print(f'    "{c}": {len(subs)} -> {subs[:3]} ... {subs[-2:]}')
            # one EMG file in full, from a fatigue condition, plus an MVIC EMG file
            emg = sorted(f for f in data_files if '/EMG data/' in f and 'MVIC' not in f)
            for f in emg[:1] + [g for g in data_files if '/EMG data/' in g and 'MVIC' in g][:1]:
                print()
                raw = z.read(f)
                lines = head_text(raw, n=6, label=f)
                df = pd.read_csv(io.BytesIO(raw))
                print(f'    columns {list(df.columns)}, rows {len(df)}')
                print('    describe:\n' + df.describe().T.to_string())
                num = df.select_dtypes('number')
                for c in num.columns:
                    if 'time' in c.lower() or c.lower() in ('t', 't(s)', 't (s)'):
                        d = num[c].diff().dropna()
                        if len(d):
                            print(f'    "{c}": median step {d.median():.6g}, implied rate {1/d.median():.1f} Hz, '
                                  f'span {num[c].iloc[-1]-num[c].iloc[0]:.3f}')
                print(f'    if 1000 Hz with no time column: duration = {len(df)/1000:.1f} s')
            # IMU and PPG headers, for completeness
            for key in ['/PPG data/ppg.csv', '/IMU data/Upper arm/acc_upper_arm.csv']:
                f = next((g for g in data_files if g.endswith(key) and 'MVIC' not in g), None)
                if f:
                    df = pd.read_csv(io.BytesIO(z.read(f)))
                    print(f'\n  [{f}] columns {list(df.columns)}, rows {len(df)}')
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # ------------------------------------------------------------------ CERQUEIRA
    section('CERQUEIRA: protocol (all rows), one label zip, smallest EMG zip')
    try:
        r = requests.get('https://zenodo.org/records/14182446/files/protocol.xlsx?download=1', timeout=120)
        r.raise_for_status()
        for sh, df in pd.read_excel(io.BytesIO(r.content), sheet_name=None, header=None).items():
            df = df.dropna(how='all').dropna(axis=1, how='all')
            show_df(df, rows=60, label=f'protocol.xlsx sheet {sh}')
    except Exception:
        traceback.print_exc(file=sys.stdout)

    def inner_zip_report(outer_url, inner_name, n_files=40, n_heads=3):
        with RemoteZip(outer_url) as z:
            raw = z.read(inner_name)
        print(f'\n  Inner zip {inner_name}: {len(raw)/1e6:.1f} MB read')
        with zipfile.ZipFile(io.BytesIO(raw)) as iz:
            infos = [i for i in iz.infolist() if not i.is_dir()]
            print(f'  {len(infos)} files inside; types:',
                  dict(collections.Counter(os.path.splitext(i.filename)[1].lower() for i in infos)))
            for i in infos[:n_files]:
                print(f'    {i.filename}  ({i.file_size/1e6:.2f} MB)')
            for i in [i for i in infos if i.filename.lower().endswith(('.csv', '.txt'))][:n_heads]:
                with iz.open(i) as fh:
                    head_text(fh.read(30000), n=8, label=i.filename)

    try:
        inner_zip_report('https://zenodo.org/records/14182446/files/self_perceived_fatigue_index.zip?download=1',
                         'self_perceived_fatigue_index/subject_4.zip', n_heads=3)
        inner_zip_report('https://zenodo.org/records/14182446/files/sEMG_data.zip?download=1',
                         'sEMG_data/subject_4.zip', n_heads=2)   # smallest subject, about 164 MB
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # ------------------------------------------------------------------ SWIFTIES
    section('SWIFTIES: real file names from the Zenodo API, then listings')
    try:
        api = requests.get('https://zenodo.org/api/records/11202226', timeout=120)
        print('  API status', api.status_code, '| final URL', api.url)
        js = api.json()
        print('  title:', js.get('metadata', {}).get('title') or js.get('title'))
        print('  record id:', js.get('id'), '| version:', js.get('metadata', {}).get('version'),
              '| latest:', js.get('links', {}).get('latest'))
        files = js.get('files') or []
        if isinstance(files, dict):                      # newer API shape
            files = list(files.get('entries', {}).values())
        catalog = []
        for f in files:
            key = f.get('key') or f.get('filename')
            size = f.get('size') or f.get('filesize') or 0
            link = (f.get('links') or {}).get('self') or (f.get('links') or {}).get('content')
            catalog.append((key, size, link))
            print(f'    {key!r}  {size/1e6:.2f} MB  {link}')
        for key, size, link in catalog:
            if not link:
                continue
            low = key.lower()
            if low.endswith(('.txt', '.md')):
                head_text(requests.get(link, timeout=120).content, n=120, label=key)
            elif low.endswith(('.xlsx', '.xls')):
                for sh, df in pd.read_excel(io.BytesIO(requests.get(link, timeout=120).content),
                                            sheet_name=None).items():
                    show_df(df, rows=40, label=f'{key} / {sh}')
            elif low.endswith('.zip'):
                with RemoteZip(link) as z:
                    infos = [i for i in z.infolist() if not i.is_dir()]
                    tot = sum(i.file_size for i in infos)
                    print(f'\n  {key}: {len(infos)} files, {tot/1e9:.2f} GB uncompressed; types',
                          dict(collections.Counter(os.path.splitext(i.filename)[1].lower() for i in infos)))
                    lvl = collections.Counter('/'.join(i.filename.split('/')[:3]) for i in infos)
                    print('  folders (3 levels, first 40):')
                    for k, v in list(lvl.items())[:40]:
                        print(f'    {k}: {v}')
                    emg = [i for i in infos if 'emg' in i.filename.lower()]
                    print(f'  EMG-named files: {len(emg)}, {sum(i.file_size for i in emg)/1e9:.2f} GB; first 25:')
                    for i in emg[:25]:
                        print(f'    {i.filename}  ({i.file_size/1e6:.2f} MB)')
                    small = [i for i in infos if i.file_size < 5e6 and
                             i.filename.lower().endswith(('.csv', '.txt', '.xlsx'))]
                    for i in (emg[:1] + small[:2]):
                        if i.filename.lower().endswith('.xlsx'):
                            for sh, df in pd.read_excel(io.BytesIO(z.read(i.filename)), sheet_name=None).items():
                                show_df(df, rows=15, label=f'{i.filename} / {sh}')
                        else:
                            with z.open(i.filename) as fh:
                                head_text(fh.read(30000), n=8, label=i.filename)
    except Exception:
        traceback.print_exc(file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
