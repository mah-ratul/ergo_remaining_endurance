# ===== Audit 3: diagnose Cerqueira timelines (time columns vs samples vs labels) =====
# Output also saved to Drive: fatigue_data/logs/audit3.txt

import io, os, re, zipfile, datetime, contextlib, traceback, sys
import numpy as np, pandas as pd

from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/fatigue_data'
LOG_PATH = f'{BASE}/logs/audit3.txt'
CQ_ZIP_DRIVE = f'{BASE}/raw/Cerqueira_sEMG_data.zip'
CQ_LAB_DRIVE = f'{BASE}/raw/Cerqueira_self_perceived_fatigue_index.zip'
FS = 1259.26

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x)
    def flush(self):
        for st in self.s: st.flush()

def trial_no(name):
    m = re.search(r'trial[_\s-]*(\d+)', os.path.basename(name), re.I)
    return int(m.group(1)) if m else None

with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Audit 3 run at', datetime.datetime.now().isoformat())
    rows = []
    try:
        with zipfile.ZipFile(CQ_ZIP_DRIVE) as Z, zipfile.ZipFile(CQ_LAB_DRIVE) as ZL:
            for s in range(1, 14):
                with zipfile.ZipFile(io.BytesIO(Z.read(f'sEMG_data/subject_{s}.zip'))) as iz, \
                     zipfile.ZipFile(io.BytesIO(ZL.read(f'self_perceived_fatigue_index/subject_{s}.zip'))) as il:
                    emg_names = {trial_no(n): n for n in iz.namelist() if n.endswith('.csv') and '/MVC/' not in n}
                    lab_names = {trial_no(n): n for n in il.namelist() if n.endswith('.csv')}
                    if s in (1, 2):
                        print(f'\n  subject {s} EMG files:', sorted(iz.namelist())[:20])
                        print(f'  subject {s} label files:', sorted(il.namelist())[:20])
                    for tr in range(1, 13):
                        r = dict(subject=s, trial=tr, emg_file=emg_names.get(tr), label_file=lab_names.get(tr))
                        if tr in emg_names:
                            df = pd.read_csv(iz.open(emg_names[tr]))
                            tcols = [c for c in df.columns if c.startswith('X [s]')]
                            ecols = [c for c in df.columns if 'EMG' in c]
                            r['n_rows'] = len(df)
                            r['dur_from_rows_s'] = len(df) / FS
                            t0 = df[tcols[0]].values.astype(float)
                            r['t_first_max'] = np.nanmax(t0) if np.isfinite(t0).any() else np.nan
                            r['t_first_zero_share'] = float(np.mean(t0 == 0))
                            r['t_first_nan_share'] = float(np.mean(np.isnan(t0)))
                            r['t_first_monotonic'] = bool(np.all(np.diff(t0[np.isfinite(t0)]) >= 0))
                            # last row where the first time column is still increasing
                            fin = np.isfinite(t0)
                            r['t_first_valid_until_s'] = float(t0[fin].max()) if fin.any() else np.nan
                            r['other_time_max'] = ';'.join(f'{np.nanmax(df[c].values.astype(float)):.2f}'
                                                           if np.isfinite(df[c].values.astype(float)).any() else 'nan'
                                                           for c in tcols[1:])
                            E = df[ecols].values.astype(float)
                            r['emg_nan_share'] = float(np.mean(np.isnan(E)))
                            r['emg_zero_share'] = float(np.mean(E == 0))
                            # last sample where any channel is non-zero and finite
                            active = np.where(np.any(np.isfinite(E) & (E != 0), axis=1))[0]
                            r['last_nonzero_s'] = (active[-1] + 1) / FS if len(active) else 0.0
                            r['emg_std_uV'] = ';'.join(f'{np.nanstd(df[c].values.astype(float)) * 1e6:.1f}' for c in ecols)
                        if tr in lab_names:
                            y = pd.read_csv(il.open(lab_names[tr]))
                            r['label_end_s'] = float(y['time'].iloc[-1])
                            lab = y['label'].values
                            r['label_decreases'] = int((np.diff(lab) < 0).sum())
                            r['label_values'] = ''.join(map(str, sorted(set(lab.tolist()))))
                        rows.append(r)
                print(f'  subject {s} done')
        a = pd.DataFrame(rows)
        a['rows_minus_label_s'] = a['dur_from_rows_s'] - a['label_end_s']
        a['nonzero_minus_label_s'] = a['last_nonzero_s'] - a['label_end_s']

        # classification of each trial
        def status(r):
            if pd.isna(r.get('n_rows')) or pd.isna(r.get('label_end_s')):
                return 'missing file'
            if r['nonzero_minus_label_s'] >= -3:
                return 'complete' if r['t_first_max'] >= r['label_end_s'] - 3 else 'complete samples, broken time column'
            if r['last_nonzero_s'] < 1:
                return 'no EMG signal'
            return 'EMG truncated'
        a['status'] = a.apply(status, axis=1)
        print('\n  Trial status counts:')
        print(a['status'].value_counts().to_string())
        print('\n  Status by subject:')
        print(pd.crosstab(a['subject'], a['status']).to_string())
        print('\n  Every non-complete trial:')
        cols = ['subject', 'trial', 'status', 'n_rows', 'dur_from_rows_s', 'last_nonzero_s', 't_first_max',
                'other_time_max', 'label_end_s', 'emg_nan_share', 'emg_zero_share', 'emg_std_uV']
        print(a.loc[a['status'] != 'complete', cols].round(2).to_string(index=False))
        print('\n  Complete trials: duration (s)', a.loc[a.status == 'complete', 'label_end_s'].describe().round(1).to_dict())
        print('  Complete trials: EMG end minus label end (s)',
              a.loc[a.status == 'complete', 'nonzero_minus_label_s'].describe().round(2).to_dict())
        print('  label decreases in any trial:', int(a['label_decreases'].fillna(0).sum()),
              '| label value sets:', a['label_values'].value_counts().to_dict())
        a.to_csv(f'{BASE}/logs/cerqueira_trial_diagnosis.csv', index=False)
        print('  saved: logs/cerqueira_trial_diagnosis.csv')
    except Exception:
        traceback.print_exc(file=sys.stdout)

print(f'\nSaved full output to {LOG_PATH}')
