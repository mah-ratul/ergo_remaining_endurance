# ===== Step 14: figures for the paper (Figures 1 to 6, Supplementary Figures S1 to S3) =====
# Draws only from saved results and, for the example trials (Figure 2, S2, S3), from the raw EMG of one trial per dataset,
# chosen by the rule in addendum version 1.7.10 (written before the figure was drawn). Nothing is refitted. The one new
# computation is E5's accuracy and coverage curve (Figures 3 and 4), made with the E3 procedure.
# Reads  Drive/fatigue_data/results/*.csv(.gz), features/*, raw/*.zip
# Writes Drive/fatigue_data/figures/fig1_design, fig2_example_trial, fig3_accuracy, fig4_calibration, fig5_warning,
#        fig6_early_signals, figS1_robustness, figS2_example_swifties, figS3_example_cerqueira (.png at 400 dpi and .pdf),
#        e5_curves.csv, example_trials.csv; captions are printed to the log
# Log:   Drive/fatigue_data/logs/figures.txt

import os, re, io, sys, json, zipfile, datetime, contextlib, warnings
import numpy as np, pandas as pd
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi, spectrogram
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
OUT = f'{BASE}/figures'
os.makedirs(OUT, exist_ok=True); os.makedirs(f'{BASE}/logs', exist_ok=True)
LOG_PATH = f'{BASE}/logs/figures.txt'
ROT_ZIP, SW_ZIP, CQ_ZIP = f'{BASE}/raw/WSD4FEDSRM.zip', f'{BASE}/raw/SWIFTIES_EMG_and_SubjectData.zip', \
                          f'{BASE}/raw/Cerqueira_sEMG_data.zip'

SEED, N_BOOT_E3 = 20261202, 2000
DATASETS = ['rotation', 'swifties', 'cerqueira']
DS_NAME = {'rotation': 'Rotation', 'swifties': 'SWIFTIES', 'cerqueira': 'Cerqueira'}
FRACS = [round(0.1 * k, 1) for k in range(1, 10)]
L1 = lambda r: np.log(np.maximum(r, 0.0) + 1.0)

# one name and one colour per method, used in every figure (Okabe-Ito palette, safe for colour-vision deficiency)
LABEL = {'B0': 'B0 population median', 'B1': 'B1 clock (survival)', 'B2': 'B2 task model', 'B3': 'B3 EMG regression',
         'M0': 'M0 model, no observations', 'M': 'M EMG model', 'B4': 'B4 self-report', 'E5': 'E5 EMG + self-report'}
COLOR = {'B1': '#000000', 'B3': '#E69F00', 'M': '#0072B2', 'B4': '#D55E00', 'E5': '#CC79A7',
         'B2': '#999999', 'M0': '#56B4E9', 'B0': '#999999'}
STYLE = {'E5': (0, (3, 1.5))}
CURVE_METHODS = ['B1', 'B3', 'M', 'B4', 'E5']

# example trials (addendum 1.7.10): signal processing of Section 5, and the prime mover shown for each task
SIG = {'rotation': dict(fs=1000.0, band=(20.0, 400.0), nperseg=512), 'swifties': dict(fs=1000.0, band=(20.0, 400.0), nperseg=512),
       'cerqueira': dict(fs=1259.26, band=(20.0, 450.0), nperseg=645)}
PRIME = {'rotation': {'ER': 'infraspinatus', 'IR': 'pectoralis_major'}, 'swifties': {'shoulder': 'Del', 'elbow': 'Bicep'},
         'cerqueira': None}                                       # Cerqueira: the protocol's agonist of each trial
CQ_COL = {'DELTOID ANTERIOR': 'delt_ant', 'DELTOID MEDIUS': 'delt_med', 'DELTOID POSTERIOR': 'delt_post',
          'BICEPS BRACHII': 'biceps'}
if not IN_COLAB and os.environ.get('FE_PRIME'):                   # local tests on synthetic data only
    PRIME = json.loads(os.environ['FE_PRIME']); CQ_COL = json.loads(os.environ['FE_CQ_COL'])
MUSCLE_NAME = {'infraspinatus': 'infraspinatus', 'pectoralis_major': 'pectoralis major', 'Del': 'deltoid',
               'Bicep': 'biceps brachii', 'delt_ant': 'anterior deltoid', 'delt_med': 'middle deltoid',
               'delt_post': 'posterior deltoid', 'biceps': 'biceps brachii'}
FOLDER_OF_TASK = {'task1_35i': '30-40_ internal rotation', 'task2_45i': '40-50_ internal rotation',
                  'task3_55i': '50-60_ internal rotation', 'task4_35e': '30-40_ external rotation',
                  'task5_45e': '40-50_ external rotation', 'task6_55e': '50-60_ external rotation'}
TRUE_COLOR = '#888888'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'xtick.direction': 'out',
    'ytick.direction': 'out', 'axes.titlelocation': 'left', 'axes.titleweight': 'regular', 'legend.frameon': False,
    'axes.linewidth': 0.8, 'lines.linewidth': 1.3, 'lines.markersize': 3.5, 'savefig.dpi': 400,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'pdf.fonttype': 42, 'ps.fonttype': 42})

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x); st.flush()
    def flush(self):
        for st in self.s: st.flush()

def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')

def cue(fig, ax, text, y=-0.01):
    """Direction-of-goodness cue, upright, in the bottom-left margin of the figure (one per figure row)."""
    fig.text(ax.get_position().x0, y, text, fontsize=7, color='#555555', ha='left', va='top')

def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png'); fig.savefig(f'{OUT}/{name}.pdf')
    plt.close(fig)
    print(f'  saved figures/{name}.png and .pdf')

# ---------------------------------------------------------------- data helpers (as in Steps 6, 10 and 13b)
def load(ds):
    b = pd.read_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz')
    m = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz')
    keep = ['subject', 'task', 't'] + [c for c in m.columns if c.startswith(('pt_', 'lo_', 'hi_'))]
    d = b.merge(m[keep], on=['subject', 'task', 't'], how='inner', validate='one_to_one')
    assert len(d) == len(b) == len(m)
    return d.sort_values(['subject', 'task', 't']).reset_index(drop=True)

def tk(df):
    df = df.copy(); df['tk'] = np.round(df['t'].astype(float) * 1000).astype(np.int64); return df

def checkpoint_rows(d, f):
    rows = []
    for _, g in d.groupby(['subject', 'task'], sort=True):
        T, tt = g['T_end'].iloc[0], g['t'].values
        i = int(np.argmin(np.abs(tt - f * T)))
        if abs(tt[i] - f * T) <= 1.0:
            rows.append(g.iloc[i])
    return pd.DataFrame(rows).reset_index(drop=True)

def e5_curves():
    """E5 at each E3 checkpoint: subject-level MAE with a hierarchical bootstrap 95% CI, coverage and width."""
    path = f'{BASE}/figures/e5_curves.csv'
    out = []
    for ds_i, ds in enumerate(DATASETS):
        e5 = pd.read_csv(f'{BASE}/results/e5_predictions_{ds}.csv.gz')
        prim = load(ds)
        d = tk(prim).merge(tk(e5)[['subject', 'task', 'tk', 'pt_E5', 'lo_E5', 'hi_E5']], on=['subject', 'task', 'tk'],
                           how='inner', validate='one_to_one')
        assert len(d) == len(prim) == len(e5), f'{ds}: E5 and primary steps differ'
        for f_i, f in enumerate(FRACS):
            cp = checkpoint_rows(d, f)
            ae = np.abs(cp['pt_E5'] - cp['remaining_s']).values
            groups = [np.flatnonzero(cp['subject'].values == s) for s in np.unique(cp['subject'].values)]
            rng = np.random.default_rng([SEED, 20, ds_i, f_i])
            boot = np.array([np.mean([ae[groups[j][rng.integers(0, len(groups[j]), len(groups[j]))]].mean()
                                      for j in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT_E3)])
            out.append(dict(dataset=ds, checkpoint=f, method='E5', n_trials=len(cp), n_subjects=len(groups),
                            mae_s=np.mean([ae[g].mean() for g in groups]), mae_lo=np.quantile(boot, 0.025),
                            mae_hi=np.quantile(boot, 0.975),
                            coverage=float(((cp['remaining_s'] >= cp['lo_E5']) & (cp['remaining_s'] <= cp['hi_E5'])).mean()),
                            width_s=float((cp['hi_E5'] - cp['lo_E5']).mean())))
    out = pd.DataFrame(out); out.to_csv(path, index=False)
    return out

def sample_sizes():
    n = {}
    for ds in DATASETS:
        d = load(ds)
        n[ds] = (d['subject'].nunique(), d.groupby(['subject', 'task']).ngroups)
    return n

# ---------------------------------------------------------------- example trials (addendum 1.7.10)
def design_filters(fs, band, order=4, notch_base=50.0, q=30.0):
    sos = [butter(order, band, btype='bandpass', fs=fs, output='sos')]
    f = notch_base
    while f < band[1]:
        b, a = iirnotch(f, q, fs=fs)
        sos.append(tf2sos(b, a)); f += notch_base
    return np.vstack(sos)

def causal_filter(x, sos):
    y, _ = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])
    return y

def pick_example(ds):
    """The trial whose M and B4 errors at 30% are jointly closest to their medians over all trials: distance
    |e_M - median| / MAD_M + |e_B4 - median| / MAD_B4, ties broken by subject and task order."""
    cp = checkpoint_rows(load(ds), 0.3)
    eM, eB = np.abs(cp.pt_M - cp.remaining_s), np.abs(cp.pt_B4 - cp.remaining_s)
    mad = lambda e: float(np.median(np.abs(e - np.median(e)))) or 1.0
    dist = np.abs(eM - eM.median()) / mad(eM) + np.abs(eB - eB.median()) / mad(eB)
    i = int(np.argmin(dist.values))
    return dict(dataset=ds, subject=cp.subject.iloc[i], task=cp.task.iloc[i], T_end=float(cp.T_end.iloc[i]),
                error_M_30=float(eM.iloc[i]), median_error_M_30=float(eM.median()), error_B4_30=float(eB.iloc[i]),
                median_error_B4_30=float(eB.median()), n_trials=len(cp))

def raw_emg(ds, subject, task, muscle):
    """Raw EMG of one muscle in one trial, read from the source archive as in the feature extraction."""
    if ds == 'rotation':
        num = re.search(r'(\d+)$', subject).group(1)
        with zipfile.ZipFile(ROT_ZIP) as z:
            nm = f'WSD4FEDSRM/EMG, IMU, and PPG data/{FOLDER_OF_TASK[task]}/Subject {num}/EMG data/{muscle}.csv'
            return pd.read_csv(io.BytesIO(z.read(nm))).iloc[:, 0].astype(float).values, 'EMG (mV)'
    if ds == 'swifties':
        with zipfile.ZipFile(SW_ZIP) as z:
            nm = next(n for n in z.namelist() if n.endswith(f'Sensor_Data/{subject}/EMG/{task}.csv'))
            df = pd.read_csv(io.BytesIO(z.read(nm)))
        return pd.to_numeric(df[muscle], errors='coerce').ffill().fillna(0.0).values, 'EMG (stored units)'
    num = re.search(r'(\d+)$', subject).group(1); tr = re.search(r'(\d+)$', task).group(1)
    with zipfile.ZipFile(CQ_ZIP) as Z:
        with zipfile.ZipFile(io.BytesIO(Z.read(f'sEMG_data/subject_{num}.zip'))) as iz:
            nm = next(n for n in iz.namelist() if re.search(rf'trial[_\s-]*{tr}\.csv$', os.path.basename(n), re.I)
                      and '/MVC/' not in n)
            df = pd.read_csv(iz.open(nm))
    col = next(c for c in df.columns if 'EMG' in c and CQ_COL.get(next((k for k in CQ_COL if k in c.upper()), ''), '') == muscle)
    E = pd.to_numeric(df[col], errors='coerce').values
    good = np.flatnonzero(np.isfinite(E) & (E != 0))
    E = np.nan_to_num(E[:good[-1] + 1] if len(good) else E, nan=0.0)          # trailing padding rows removed
    return E * 1000.0, 'EMG (mV)'

def fig_example(ds, info):
    trials = pd.read_csv(f'{BASE}/features/{ds}_trials.csv')
    row = trials[(trials.subject == info['subject']) & (trials.task == info['task'])].iloc[0]
    muscle = row['agonist'] if ds == 'cerqueira' else PRIME[ds][row['direction'] if ds == 'rotation' else row['joint']]
    muscle = PRIME[ds][muscle] if ds == 'cerqueira' and PRIME[ds] else muscle
    info['muscle'] = muscle
    T = info['T_end']; sg = SIG[ds]; fs = sg['fs']
    x, unit = raw_emg(ds, info['subject'], info['task'], muscle)
    y = causal_filter(x, design_filters(fs, sg['band']))
    n = min(len(y), int(np.floor(T * fs)))
    y, tt = y[:n], np.arange(n) / fs
    win = pd.read_csv(f'{BASE}/features/{ds}_windows.csv.gz')
    w = win[(win.subject == info['subject']) & (win.task == info['task'])].sort_values('t')
    W, S = int(round(2.0 * fs)), int(round(1.0 * fs))
    k = np.arange((n - W) // S + 1); te = (W + S * k) / fs
    rms = np.array([np.sqrt(np.mean(y[S * j:S * j + W] ** 2)) for j in k])
    d = load(ds); d = d[(d.subject == info['subject']) & (d.task == info['task'])].sort_values('t')

    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(4, 2, width_ratios=[1, 0.022], height_ratios=[1.0, 1.15, 0.65, 1.35], hspace=0.42, wspace=0.03)
    axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[1, 0], sharex=axa)
    axc = fig.add_subplot(gs[2, 0], sharex=axa); axd = fig.add_subplot(gs[3, 0], sharex=axa)
    cax = fig.add_subplot(gs[1, 1])
    # a: signal and RMS envelope
    lim = np.quantile(np.abs(y), 0.999)
    axa.plot(tt, y, color='#9A9A9A', lw=0.25, rasterized=True, label='filtered signal')
    axa.plot(te, rms, color='black', lw=1.2, label='RMS (2-s windows)')
    axa.plot(te, -rms, color='black', lw=1.2)
    axa.set_ylim(-lim * 1.05, lim * 1.05); axa.set_ylabel(unit)
    axa.set_title(f'Surface EMG of the {MUSCLE_NAME.get(muscle, muscle)}')
    axa.legend(loc='lower right', ncol=2, handlelength=1.5, bbox_to_anchor=(1.0, 1.03), borderaxespad=0.1)
    # b: spectrogram with mean frequency
    f, ts, Sxx = spectrogram(y, fs=fs, nperseg=sg['nperseg'], noverlap=sg['nperseg'] // 2)
    m = (f >= sg['band'][0]) & (f <= sg['band'][1])
    P = 10 * np.log10(Sxx[m] + 1e-30)
    vmin, vmax = np.quantile(P, [0.05, 0.995])
    pc = axb.pcolormesh(ts, f[m], P, shading='nearest', cmap='viridis', vmin=vmin, vmax=vmax, rasterized=True)
    mnf = w[f'{muscle}__mnf'].values
    axb.plot(w.t.values, mnf, color='white', lw=2.4)
    axb.plot(w.t.values, mnf, color='black', lw=1.0, label='mean frequency')
    axb.set_ylabel('Frequency (Hz)'); axb.set_ylim(sg['band'][0], sg['band'][1])
    axb.set_title('Spectrogram; line: mean frequency (dark horizontal lines: 50-Hz notch filters)')
    cb = fig.colorbar(pc, cax=cax); cb.set_label('Power (dB)', fontsize=7); cb.ax.tick_params(labelsize=7)
    # c: self-report
    if ds == 'cerqueira':
        rep = w[['t_lab', 'level']].dropna().groupby('t_lab', sort=True)['level'].last()
        rep = rep[np.r_[True, np.diff(rep.values) != 0]]               # the label stream: keep its changes (presses)
        tr, vr, lab, ylim = rep.index.values, rep.values, 'Fatigue level', (-0.2, 2.2)
    else:
        rep = w[['t_borg', 'borg']].dropna().groupby('t_borg', sort=True)['borg'].last()
        tr, vr, lab, ylim = rep.index.values, rep.values, 'Borg rating', (5.5, 20.5)
    axc.step(np.append(tr, T), np.append(vr, vr[-1]), where='post', color=COLOR['B4'], lw=1.4)
    axc.plot(tr, vr, 'o', color=COLOR['B4'], ms=3)
    axc.set_ylim(*ylim); axc.set_ylabel(lab)
    if ds == 'cerqueira':
        axc.set_yticks([0, 1, 2])
    axc.set_title('Self-reported effort (points: reports or changes of level)')
    # d: predictions
    t = d.t.values
    axd.plot([0, T], [T, 0], color=TRUE_COLOR, lw=2.2, label='true remaining time', zorder=1)
    for mth in ['B1', 'M', 'B4']:
        if mth != 'B1':          # interval limits as thin lines (overlapping fills would mix into a third colour)
            for lim_, lab_ in [('lo', f'90% interval, {mth}'), ('hi', None)]:
                axd.plot(t, d[f'{lim_}_{mth}'], color=COLOR[mth], lw=0.7, ls=(0, (4, 2)), alpha=0.9, label=lab_, zorder=2)
        axd.plot(t, d[f'pt_{mth}'], color=COLOR[mth], lw=1.6 if mth == 'B4' else 1.1, label=LABEL[mth], zorder=3)
        hit = np.flatnonzero(d[f'pt_{mth}'].values <= 15.0)
        if len(hit):
            axd.plot(t[hit[0]], 15.0, marker='v', color=COLOR[mth], ms=5, zorder=4, clip_on=False)
    axd.axhline(15.0, color='#555555', lw=0.8, ls=':', label='15-s warning threshold')
    axd.set_ylim(0, 1.35 * T); axd.set_xlim(0, 1.012 * T)
    axd.set_ylabel('Remaining time (s)'); axd.set_xlabel('Time since the start of the task (s)')
    axd.set_title('Remaining time: truth and running predictions')
    hh, ll = axd.get_legend_handles_labels(); hl = dict(zip(ll, hh))
    order = ['true remaining time', LABEL['B1'], '15-s warning threshold', LABEL['M'], '90% interval, M', LABEL['B4'],
             '90% interval, B4']
    axd.legend([hl[k] for k in order], order, loc='upper center', ncol=3, handlelength=2.0, bbox_to_anchor=(0.5, -0.32))
    for ax in (axa, axb, axc):
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax, l in zip((axa, axb, axc, axd), 'abcd'):
        letter(ax, l, dx=-0.115, dy=1.03)
    return fig

# ---------------------------------------------------------------- Figure 1: design
def fig1(n):
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(-1, 101); ax.set_ylim(0, 47); ax.axis('off')
    def box(x, y, w, h, text, fc='white', ec='#333333', size=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=0.8', fc=fc, ec=ec, lw=0.9,
                                    clip_on=False))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, linespacing=1.3)
        return (x, y, w, h)
    def arrow(p0, p1, c='#333333'):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=7, lw=0.9, color=c, shrinkA=1, shrinkB=1))
    for x, t in [(0, 'Information at time t'), (31, 'Methods'), (77, 'Output and evaluation')]:
        ax.text(x, 45.5, t, fontsize=9, va='center')
    clock = box(0, 32, 26, 8, 'Clock and task\n(used by all methods)\nelapsed time, task, intensity', fc='#F2F2F2')
    emg = box(0, 18, 26, 8, 'Surface EMG\nspectral and\namplitude features', fc='#F2F2F2')
    rep_ = box(0, 4, 26, 8, 'Self-report\nBorg rating or\nfatigue level', fc='#F2F2F2')
    m1 = box(31, 32, 40, 9, 'B0 population median\nB1 clock (survival), B2 task model\nM0 model, no observations')
    m2 = box(31, 21.5, 40, 9, 'B3 EMG regression\nM EMG model (three-compartment\nmodel with particle filter)', ec=COLOR['M'])
    m3 = box(31, 12, 40, 7, 'B4 self-report\n(same model, updated by ratings)', ec=COLOR['B4'])
    m4 = box(31, 2.5, 40, 7, 'E5 EMG + self-report\n(same model, both channels)', ec=COLOR['E5'])
    out = box(77, 25, 23, 14, 'Remaining time to\nexhaustion, updated\nevery second, with a\n90% conformal interval')
    ev = box(77, 2, 23, 19, 'Leave-one-subject-out\n(people, trials)\n' +
             '\n'.join(f'{DS_NAME[ds]}: {n[ds][0]}, {n[ds][1]}' for ds in DATASETS))
    R = lambda b_, f=0.5: (b_[0] + b_[2] + 0.3, b_[1] + f * b_[3])
    L = lambda b_, f=0.5: (b_[0] - 0.3, b_[1] + f * b_[3])
    arrow(R(clock), L(m1)); arrow(R(emg, 0.65), L(m2)); arrow(R(emg, 0.35), L(m4, 0.7), c=COLOR['E5'])
    arrow(R(rep_, 0.65), L(m3)); arrow(R(rep_, 0.35), L(m4, 0.3), c=COLOR['E5'])
    ax.plot([72.5, 72.5], [6, 36.5], color='#333333', lw=0.9)
    for b_ in (m1, m2, m3, m4):
        ax.plot([71.3, 72.5], [b_[1] + b_[3] / 2] * 2, color='#333333', lw=0.9)
    arrow((72.5, 32), L(out)); arrow((72.5, 11.5), L(ev))
    return fig

# ---------------------------------------------------------------- Figure 2: accuracy over the task
def fig2(curves, n):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.32))
    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        c = curves[curves.dataset == ds]
        for m in CURVE_METHODS:
            g = c[c.method == m].sort_values('checkpoint')
            x = g.checkpoint.values * 100
            ax.fill_between(x, g.mae_lo, g.mae_hi, color=COLOR[m], alpha=0.12, lw=0)
            ax.plot(x, g.mae_s, color=COLOR[m], ls=STYLE.get(m, '-'), marker='o', ms=2.5, label=LABEL[m],
                    zorder=3 if m == 'B4' else 2, lw=1.6 if m == 'B4' else 1.1)
        ax.set_title(f'{DS_NAME[ds]}\n{n[ds][0]} people, {n[ds][1]} trials')
        ax.set_xticks([10, 30, 50, 70, 90]); ax.set_xticklabels(['10%', '30%', '50%', '70%', '90%'])
        ax.set_ylim(bottom=0); ax.margins(x=0.04)
        letter(ax, 'abc'[i])
    axes[0].set_ylabel('Error in remaining time (s)')
    fig.supxlabel('Elapsed share of the trial', fontsize=9, y=-0.04)
    cue(fig, axes[0], '↓ lower = better', y=-0.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2)
    return fig

# ---------------------------------------------------------------- Figure 3: calibration
def fig3(curves, n):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), gridspec_kw=dict(wspace=0.32, hspace=0.35), sharex=True)
    cov_lo = np.floor(curves[curves.method.isin(CURVE_METHODS)].coverage.min() * 10) / 10 - 0.02
    for j, ds in enumerate(DATASETS):
        c = curves[curves.dataset == ds]
        for m in CURVE_METHODS:
            g = c[c.method == m].sort_values('checkpoint')
            x = g.checkpoint.values * 100
            kw = dict(color=COLOR[m], ls=STYLE.get(m, '-'), marker='o', ms=2.5, lw=1.6 if m == 'B4' else 1.1,
                      zorder=3 if m == 'B4' else 2)
            axes[0, j].plot(x, g.coverage, label=LABEL[m], **kw)
            axes[1, j].plot(x, g.width_s, **kw)
        axes[0, j].axhline(0.9, color='#555555', lw=0.8, ls=':', zorder=1, label='nominal 0.90' if j == 0 else None)
        axes[0, j].set_ylim(cov_lo, 1.0)
        axes[0, j].set_title(f'{DS_NAME[ds]}\n{n[ds][0]} people, {n[ds][1]} trials')
        axes[1, j].set_ylim(bottom=0)
        axes[1, j].set_xticks([10, 30, 50, 70, 90]); axes[1, j].set_xticklabels(['10%', '30%', '50%', '70%', '90%'])
        letter(axes[0, j], 'abc'[j]); letter(axes[1, j], 'def'[j])
        for ax in axes[:, j]:
            ax.margins(x=0.04)
    axes[0, 0].set_ylabel('Coverage of 90% interval')
    axes[1, 0].set_ylabel('Interval width (s)')
    fig.supxlabel('Elapsed share of the trial', fontsize=9, y=0.02)
    cue(fig, axes[1, 0], '↓ width: narrower = more informative', y=0.01)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.5)
    return fig

# ---------------------------------------------------------------- Figure 4: early warning
def fig4(warn, n, W=15.0):
    methods = ['B1', 'B2', 'B3', 'M0', 'M', 'B4']
    cats = [('timely', '#009E73', 'timely (5 to 60 s before the end)'), ('premature', '#E69F00', 'premature (over 60 s)'),
            ('missed', '#BBBBBB', 'missed (under 5 s or none)')]
    fig, axes = plt.subplots(1, 3, figsize=(6.55, 2.4), gridspec_kw=dict(wspace=0.2), sharey=True)
    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        w = warn[(warn.dataset == ds) & (warn.rule == 'point') & (warn.threshold_s == W)].set_index('method')
        y = np.arange(len(methods))[::-1]
        left = np.zeros(len(methods))
        for cat, col, lab in cats:
            v = w.loc[methods, cat].values
            ax.barh(y, v, left=left, color=col, height=0.7, label=lab, lw=0)
            if cat == 'timely':
                for yy, vv in zip(y, v):
                    if vv >= 0.12:
                        ax.text(vv / 2, yy, f'{vv:.0%}', ha='center', va='center', fontsize=7, color='black')
            left += v
        ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0%', '50%', '100%'])
        ax.set_xlabel('Share of trials')
        ax.set_title(f'{DS_NAME[ds]} ({n[ds][1]} trials)')
        ax.tick_params(axis='y', length=0)
        letter(ax, 'abc'[i], dx=-0.1 if i else -0.62)
    axes[0].set_yticks(np.arange(len(methods))[::-1]); axes[0].set_yticklabels([LABEL[m] for m in methods])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.55, 1.0), handlelength=1.2, columnspacing=1.0)
    return fig

# ---------------------------------------------------------------- Figure 5: early signals and individual endurance
def fig5(ridge):
    wins = [('first20s', 'First 20 s (available in real time)'), ('first30pct', 'First 30% of the trial')]
    preds = [('EMG', COLOR['M'], 'o', 'EMG feature slopes'), ('self-report', COLOR['B4'], 's', 'Borg rating slope')]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.12), sharey=True)
    for i, (ax, (wn, wt)) in enumerate(zip(axes, wins)):
        for k, (p, col, mk, lab) in enumerate(preds):
            r = ridge[(ridge.window == wn) & (ridge.predictors == p)].set_index('dataset')
            x = np.arange(len(DATASETS)) + (k - 0.5) * 0.22
            for xi, ds in zip(x, DATASETS):
                if ds in r.index:
                    v = r.loc[ds]
                    ax.errorbar(xi, v.r2_out_of_subject, yerr=[[v.r2_out_of_subject - v.ci_lo], [v.ci_hi - v.r2_out_of_subject]],
                                fmt=mk, color=col, ms=4, capsize=2, lw=1, label=lab if xi == x[0] else None)
        ax.axhline(0, color='#555555', lw=0.8, zorder=0)
        ax.axhline(0.05, color='#555555', lw=0.8, ls=':', zorder=0, label='threshold fixed in advance (0.05)' if i == 0 else None)
        ax.set_xticks(range(len(DATASETS))); ax.set_xticklabels([DS_NAME[d] for d in DATASETS])
        ax.set_xlim(-0.5, len(DATASETS) - 0.5)
        ax.set_title(wt)
        letter(ax, 'ab'[i], dx=-0.12 if i == 0 else -0.07)
    axes[0].set_ylabel('Out-of-subject R²\n(individual endurance)')
    cue(fig, axes[0], '↑ higher = better', y=-0.03)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    return fig

# ---------------------------------------------------------------- Figure S1: robustness
def robustness_rows():
    st = pd.read_csv(f'{BASE}/results/stats_tests.csv')
    se = pd.read_csv(f'{BASE}/results/sensitivity_tests.csv')
    sp = pd.read_csv(f'{BASE}/results/sensitivity_endpoints.csv')
    s7 = pd.read_csv(f'{BASE}/results/s7_tests.csv')
    s4 = pd.read_csv(f'{BASE}/results/s4_tests.csv')
    names = {'S1': 'S1 end of movement', 'S2': 'S2 Borg 19 or level 2', 'S3': 'S3 truncated trials',
             'S4': 'S4 typos corrected', 'S5': 'S5 low-amplitude spectra', 'S6lo': 'S6 lower intensity',
             'S6hi': 'S6 upper intensity', 'S7': 'S7 MVC amplitude'}
    rows = []
    for ds in DATASETS:
        h = st[(st.dataset == ds) & (st.test == 'H1')].iloc[0]
        rows.append(dict(panel='a', dataset=ds, analysis='Primary', est=h.mean_diff, lo=h.mean_diff_lo, hi=h.mean_diff_hi))
        for a in ['S1', 'S2']:
            r = sp[(sp.dataset == ds) & (sp.analysis == a)]
            if len(r):
                r = r.iloc[0]
                rows.append(dict(panel='a', dataset=ds, analysis=names[a], est=r.H1_mean_diff, lo=r.H1_mean_diff_lo, hi=r.H1_mean_diff_hi))
        for a in ['S3', 'S5', 'S6lo', 'S6hi']:
            r = se[(se.dataset == ds) & (se.analysis == a)]
            if len(r):
                r = r.iloc[0]
                rows.append(dict(panel='a', dataset=ds, analysis=names[a], est=r.H1_mean_diff, lo=r.H1_mean_diff_lo, hi=r.H1_mean_diff_hi))
        r = s7[(s7.dataset == ds) & (s7.checkpoint == 'frac_0.3') & (s7.comparison == 'M under S7 vs B1')]
        if len(r):
            r = r.iloc[0]
            rows.append(dict(panel='a', dataset=ds, analysis=names['S7'], est=r.mean_diff, lo=r.mean_diff_lo, hi=r.mean_diff_hi))
        h = st[(st.dataset == ds) & (st.test == 'B4 vs M at frac_0.7')].iloc[0]
        rows.append(dict(panel='b', dataset=ds, analysis='Primary', est=h.mean_diff, lo=h.mean_diff_lo, hi=h.mean_diff_hi))
        for a in ['S1', 'S2']:
            r = sp[(sp.dataset == ds) & (sp.analysis == a)]
            if len(r):
                r = r.iloc[0]
                rows.append(dict(panel='b', dataset=ds, analysis=names[a], est=r['B4_vs_M_frac_0.7_mean_diff'],
                                 lo=r['B4_vs_M_frac_0.7_lo'], hi=r['B4_vs_M_frac_0.7_hi']))
        if ds == 'swifties':
            r = s4[(s4.checkpoint == 'frac_0.7') & (s4.comparison == 'B4 (S4) vs M')].iloc[0]
            rows.append(dict(panel='b', dataset=ds, analysis=names['S4'], est=r.mean_diff, lo=r.mean_diff_lo, hi=r.mean_diff_hi))
    return pd.DataFrame(rows)

def figS1(rob):
    order = ['Primary', 'S1 end of movement', 'S2 Borg 19 or level 2', 'S3 truncated trials', 'S4 typos corrected',
             'S5 low-amplitude spectra', 'S6 lower intensity', 'S6 upper intensity', 'S7 MVC amplitude']
    pa = rob[rob.panel == 'a']; pb = rob[rob.panel == 'b']
    ha = [len(pa[pa.dataset == ds]) for ds in DATASETS]
    fig, axes = plt.subplots(3, 2, figsize=(6.4, 5.4), gridspec_kw=dict(height_ratios=ha, wspace=0.75, hspace=0.5))
    for j, (sub, title, xl) in enumerate([(pa, 'M against B1 at 30% of the trial', 'M minus B1 (s)'),
                                          (pb, 'B4 against M at 70% of the trial', 'B4 minus M (s)')]):
        for i, ds in enumerate(DATASETS):
            ax = axes[i, j]
            r = sub[sub.dataset == ds].copy()
            r['o'] = r.analysis.map({a: k for k, a in enumerate(order)}); r = r.sort_values('o')
            y = np.arange(len(r))[::-1]
            prim = (r.analysis == 'Primary').values
            ax.errorbar(r.est, y, xerr=[r.est - r.lo, r.hi - r.est], fmt='none', ecolor='#333333', lw=0.9, capsize=1.5)
            ax.plot(r.est[prim], y[prim], 'o', color='black', ms=4.5)
            ax.plot(r.est[~prim], y[~prim], 'o', mfc='white', mec='black', ms=4.5)
            ax.axvline(0, color='#555555', lw=0.8, ls=':')
            ax.set_yticks(y); ax.set_yticklabels(r.analysis)
            ax.set_ylim(-0.7, len(r) - 0.3); ax.tick_params(axis='y', length=0)
            lim = max(abs(r.lo.min()), abs(r.hi.max())) * 1.1
            ax.set_xlim(-lim, lim)
            ax.set_title(DS_NAME[ds])
            if i == 0:
                fig.text(ax.get_position().x0, ax.get_position().y1 + 0.045, title, fontsize=9, ha='left', va='bottom')
            if i == len(DATASETS) - 1:
                ax.set_xlabel(xl + ', negative favours ' + ('M' if j == 0 else 'B4'))
            letter(ax, 'abcdef'[2 * i + j], dx=-0.09, dy=1.02)
    return fig

# ---------------------------------------------------------------- main
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Figures run at', datetime.datetime.now().isoformat(), '| matplotlib', matplotlib.__version__)
    n = sample_sizes()
    print('  sample sizes (people, trials):', n)
    e3 = pd.read_csv(f'{BASE}/results/e3_curves.csv')
    print('  computing the E5 curve (E3 procedure) ...', flush=True)
    curves = pd.concat([e3[e3.method.isin(CURVE_METHODS)], e5_curves()], ignore_index=True)
    ex = {ds: pick_example(ds) for ds in DATASETS}
    figs = {'fig1_design': fig1(n), 'fig2_example_trial': fig_example('rotation', ex['rotation']),
            'fig3_accuracy': fig2(curves, n), 'fig4_calibration': fig3(curves, n),
            'fig5_warning': fig4(pd.read_csv(f'{BASE}/results/e4_warning.csv'), n),
            'fig6_early_signals': fig5(pd.read_csv(f'{BASE}/results/e2_ridge.csv')),
            'figS2_example_swifties': fig_example('swifties', ex['swifties']),
            'figS3_example_cerqueira': fig_example('cerqueira', ex['cerqueira'])}
    pd.DataFrame(ex.values()).to_csv(f'{OUT}/example_trials.csv', index=False)
    print('\n  example trials (rule of addendum 1.7.10):')
    for e in ex.values():
        print(f"    {DS_NAME[e['dataset']]}: {e['subject']} {e['task']} ({e['muscle']}), endurance {e['T_end']:.1f} s | error at 30%: "
              f"M {e['error_M_30']:.1f} s (median {e['median_error_M_30']:.1f}), B4 {e['error_B4_30']:.1f} s "
              f"(median {e['median_error_B4_30']:.1f}), {e['n_trials']} trials")
    rob = robustness_rows()
    figs['figS1_robustness'] = figS1(rob)
    rob.to_csv(f'{OUT}/figS1_values.csv', index=False)
    for k, f in figs.items():
        save(f, k)
    e5c = curves[curves.method == 'E5']
    print('\n  E5 curve, subject-level MAE (s) by elapsed share:')
    print(e5c.pivot(index='dataset', columns='checkpoint', values='mae_s').round(1).to_string())
    print('\nCaptions (draft):')
    print("Figure 1. Study design. Every method receives elapsed time and task information; B3 and M also receive surface "
          "EMG, B4 receives self-reported effort, and E5 receives both. Every method is trained and calibrated with the same "
          "leave-one-subject-out folds and returns remaining time to exhaustion with a 90% split-conformal interval.")
    r_ = ex['rotation']
    print(f"Figure 2. One trial from start to exhaustion (Rotation, {r_['subject']}, {r_['task']}, endurance "
          f"{r_['T_end']:.0f} s; {MUSCLE_NAME.get(r_['muscle'], r_['muscle'])}). The trial was selected by a rule fixed before "
          "drawing: the trial whose errors of M and B4 at 30% of the trial were jointly closest to the median errors over all "
          f"{r_['n_trials']} trials. (a) Filtered EMG with its RMS in 2-s windows. (b) Spectrogram (Welch segments of 0.512 s) "
          "with the mean frequency of each 2-s window. (c) Borg ratings as reported. (d) True remaining time and the running "
          "predictions of B1, M and B4; dashed lines, limits of the 90% conformal intervals of M and B4 (truncated at the top "
          "of the panel; B1's intervals are summarized in Figure 4); triangles mark the first warning under the 15-s point "
          "rule. The signal axis in (a) is limited to the 99.9th percentile of the absolute signal; the dark horizontal lines "
          "in (b) are the notch filters at 50 Hz and its harmonics. Supplementary Figures S2 and S3 show trials chosen by the same rule "
          "in SWIFTIES and Cerqueira.")
    print("Figure 3. Accuracy of remaining-time estimates over the task. Lines: subject-level mean absolute error at each "
          "elapsed share of the trial (each trial evaluated at the step nearest to that share); bands: 95% hierarchical "
          "bootstrap intervals (2,000 resamples of people, then trials). E5 was computed for this figure with the same "
          "procedure. B0, B2 and M0 are omitted for clarity (Supplementary Table).")
    print("Figure 4. Calibration and informativeness of the 90% intervals. (a to c) Share of trials whose true remaining "
          "time at that elapsed share lies inside the interval; dotted line, nominal 0.90. (d to f) Mean interval width.")
    print("Figure 5. Early warning of exhaustion. A warning is issued at the first step at which the predicted remaining "
          "time is 15 s or less; bars show the share of trials warned 5 to 60 s before exhaustion (timely), more than 60 s "
          "before (premature), or less than 5 s before or not at all (missed). Numbers: share timely.")
    print("Figure 6. Information about a person's endurance in early signals. Out-of-subject R squared (ridge regression, "
          "leave-one-subject-out) for predicting log endurance relative to the task-model estimate from the slopes of EMG "
          "features or of the Borg rating; error bars, 95% bootstrap intervals over people; dotted line, the 0.05 threshold "
          "fixed before analysis. Cerqueira has no Borg rating.")
    print("Figure S1. Robustness of the main comparisons. Points: mean subject-level difference in absolute error; bars: "
          "95% hierarchical bootstrap intervals; filled point, primary analysis. S4 applies to SWIFTIES only, S5 to Rotation "
          "and SWIFTIES (Cerqueira is not rounded) and S6 to Rotation; S8 was not triggered. Right column: analyses that "
          "computed this comparison (primary, S1, S2, S4).")
    print("Figures S2 and S3. As Figure 2, for SWIFTIES and Cerqueira (Cerqueira: the self-perceived fatigue level, 0 to "
          "2, as recorded during the trial, in place of Borg ratings).")
    print('\n  Note: figures from the earlier run with the old numbering (fig2_accuracy, fig3_calibration, fig4_warning, '
          'fig5_early_signals) are not overwritten; delete them from the figures folder to avoid confusion.')
print(f'\nSaved full output to {LOG_PATH}')
