# ===== Peek inside the three datasets without downloading the large archives =====
# Reads only zip listings, small metadata files and the first lines of a few data files.
# Everything printed is also saved to Drive: fatigue_data/logs/dataset_peek.txt

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'remotezip'], check=True)

import io, os, re, zipfile, datetime, collections, contextlib, traceback
import requests, pandas as pd
from remotezip import RemoteZip

try:
    from google.colab import drive
    drive.mount('/content/drive')
    LOG_DIR = '/content/drive/MyDrive/fatigue_data/logs'
except ImportError:
    LOG_DIR = './logs'
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = f'{LOG_DIR}/dataset_peek.txt'

ZEN = 'https://zenodo.org/records/{rec}/files/{name}?download=1'
DATASETS = {
    'ROTATION (Yasar et al. 2024)': {'rec': '8415066',
        'zips': ['WSD4FEDSRM.zip'], 'small': []},
    'CERQUEIRA (Cerqueira et al. 2024)': {'rec': '14182446',
        'zips': ['sEMG_data.zip', 'self_perceived_fatigue_index.zip'],
        'small': ['Metadata.xlsx', 'protocol.xlsx']},
    'SWIFTIES (O Sullivan 2024)': {'rec': '11202226',
        'zips': ['Sensor_Data.zip', 'Subject_Data.zip'],
        'small': ['README.txt', 'description.txt', 'SensorDataSummary.xlsx']},
}
TEXT_EXT = ('.csv', '.txt', '.tsv', '.dat', '.json', '.m', '.md')
KEYWORDS = ('emg', 'borg', 'rpe', 'fatigue', 'label', 'subject', 'mvc', 'mvic', 'time', 'meta')

class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s)
    def flush(self):
        for st in self.streams: st.flush()

def show_table(df, max_rows=8, max_cols=25):
    with pd.option_context('display.max_columns', max_cols, 'display.width', 250,
                           'display.max_colwidth', 40):
        print(f'    shape {df.shape}')
        print('    columns:', list(df.columns)[:max_cols])
        print(df.head(max_rows).to_string(max_cols=max_cols))

def peek_excel(raw, label):
    try:
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None)
        for sh, df in list(sheets.items())[:6]:
            print(f'  [{label}] sheet "{sh}"')
            show_table(df)
    except Exception as e:
        print(f'  [{label}] could not read as Excel: {e}')

def peek_text(raw, label, n_lines=8):
    text = raw.decode('utf-8', errors='replace')
    lines = text.splitlines()
    print(f'  [{label}] first {min(n_lines, len(lines))} lines:')
    for ln in lines[:n_lines]:
        print('    ' + ln[:300])

def summarize_zip(z, label, list_limit=80, n_preview=4, preview_bytes=20000):
    infos = [i for i in z.infolist() if not i.is_dir()]
    total = sum(i.file_size for i in infos)
    print(f'\n  {label}: {len(infos)} files, {total/1e9:.2f} GB uncompressed')
    ext = collections.Counter(os.path.splitext(i.filename)[1].lower() or '(none)' for i in infos)
    print('  file types:', dict(ext.most_common()))
    tops = collections.Counter(i.filename.split('/')[0] for i in infos)
    print('  top-level entries (count of files under each):')
    for k, v in list(tops.items())[:30]:
        print(f'    {k}: {v}')
    depth2 = collections.Counter('/'.join(i.filename.split('/')[:2]) for i in infos)
    if len(depth2) > len(tops):
        print('  second-level entries (first 30):')
        for k, v in list(depth2.items())[:30]:
            print(f'    {k}: {v}')
    print(f'  first {min(list_limit, len(infos))} file paths with sizes:')
    for i in infos[:list_limit]:
        print(f'    {i.filename}  ({i.file_size/1e6:.2f} MB)')

    # preview a few files: prefer small text/csv files whose names contain useful keywords
    def rank(i):
        name = i.filename.lower()
        return (not name.endswith(TEXT_EXT + ('.xlsx', '.xls')),
                -sum(k in name for k in KEYWORDS), i.file_size)
    chosen, seen_dirs = [], set()
    for i in sorted(infos, key=rank):
        d = os.path.dirname(i.filename)
        if d in seen_dirs and len(chosen) < n_preview - 1:
            continue
        if i.filename.lower().endswith(TEXT_EXT + ('.xlsx', '.xls')):
            chosen.append(i); seen_dirs.add(d)
        if len(chosen) >= n_preview:
            break
    for i in chosen:
        name = i.filename
        try:
            if name.lower().endswith(('.xlsx', '.xls')):
                if i.file_size > 15e6:
                    print(f'  [{name}] Excel file too large to preview ({i.file_size/1e6:.1f} MB)'); continue
                peek_excel(z.read(name), name)
            else:
                with z.open(name) as fh:
                    peek_text(fh.read(preview_bytes), name)
        except Exception as e:
            print(f'  [{name}] preview failed: {e}')
    nested = [i.filename for i in infos if i.filename.lower().endswith('.zip')]
    if nested:
        print(f'  NOTE: {len(nested)} nested zip files inside, e.g. {nested[:5]}')

with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Dataset peek run at', datetime.datetime.now().isoformat())
    for title, d in DATASETS.items():
        print('\n' + '=' * 100 + f'\n{title}   (Zenodo record {d["rec"]})\n' + '=' * 100)
        for name in d['small']:
            url = ZEN.format(rec=d['rec'], name=name)
            try:
                r = requests.get(url, timeout=120); r.raise_for_status()
                print(f'\n  {name}: {len(r.content)/1e6:.2f} MB')
                if name.lower().endswith(('.xlsx', '.xls')):
                    peek_excel(r.content, name)
                else:
                    peek_text(r.content, name, n_lines=60)
            except Exception as e:
                print(f'\n  {name}: FAILED to fetch ({e})')
        for name in d['zips']:
            url = ZEN.format(rec=d['rec'], name=name)
            try:
                with RemoteZip(url) as z:
                    summarize_zip(z, name)
            except Exception as e:
                print(f'\n  {name}: FAILED to read remotely ({type(e).__name__}: {e})')
                traceback.print_exc(limit=1, file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
