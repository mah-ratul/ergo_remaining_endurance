# ===== Step 17: N22a to N22c (addendum version 1.7.17) =====
# N22a  out-of-sample choice of M and M0 settings from the wider N21b grid (nested over subjects; no new filter runs)
# N22b  false discovery rates completed: N21d with the corrected Cerqueira E5 inputs and N22a; extended exploratory
#       family with E1; a separate family for the sensitivity analyses
# N22c  descriptive analyses of Section 11 not yet reported: endurance by task, within-trial EMG feature trends,
#       Cerqueira EMG-end gaps, settings selected per Rotation fold
# Reads  Drive/fatigue_data/features/*, results/n21_parts/grid_*.pkl, n21b_grid.csv, n21d_fdr.csv, n21_tests.csv,
#        baselines_predictions_rotation.csv.gz, m_predictions_rotation.csv.gz, stats_tests.csv, e4_tests.csv,
#        e5_tests.csv, e5_tests_cerqueira_recheck.csv, transfer_tests.csv, e1_h4_check.csv, sensitivity_tests.csv,
#        sensitivity_endpoints.csv, s4_tests.csv, s7_tests.csv, m_tuning.csv
# Writes Drive/fatigue_data/results/n22a_choices.csv, n22a_tests.csv, n22b_fdr.csv, n22c_endurance.csv,
#        n22c_emg_trends.csv, n22c_cerqueira_gap.csv, n22c_settings.csv
# Log:   Drive/fatigue_data/logs/step17.txt

import os, sys, json, time, datetime, platform, contextlib, warnings
import numpy as np, pandas as pd
import scipy
from scipy.stats import wilcoxon, rankdata, spearmanr
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
LOG_PATH = f'{BASE}/logs/step17.txt'
PARTS = f'{BASE}/results/n21_parts'

SEED = 20261202
N_BOOT = 10000
N22_STREAM = 32
P, ESS_MIN, MH_STEPS = 2000, 1000, 2
# the N21b grid, in the order Step 16 ran it (its part files are named by this order)
GRID_R = [0.0005, 0.0015, 0.0045, 0.0090, 0.0135]
GRID_FEATS = ['spec', 'spec_amp', 'all']
GRID_KAPPA = [1, 2, 8, 32, 128]
STAMP16 = json.dumps(dict(version='N21-v1.7.16', seed=SEED, P=P, ess=ESS_MIN, mh=MH_STEPS))
SETTINGS = [('M', dict(R=R, feats=f, kappa=kp)) for R in GRID_R for f in GRID_FEATS for kp in GRID_KAPPA] + \
           [('M0', dict(R=R)) for R in GRID_R]

# prime movers (addendum N19); Cerqueira: the protocol's agonist of each trial, mapped to its column prefix
PRIME = {'rotation': {'ER': 'infraspinatus', 'IR': 'pectoralis_major'}, 'swifties': {'shoulder': 'Del', 'elbow': 'Bicep'}}
CQ_COL = {'DELTOID ANTERIOR': 'delt_ant', 'DELTOID MEDIUS': 'delt_med', 'DELTOID POSTERIOR': 'delt_post',
          'BICEPS BRACHII': 'biceps'}
if not IN_COLAB and os.environ.get('FE_PRIME'):                   # local tests on synthetic data only
    PRIME = json.loads(os.environ['FE_PRIME']); CQ_COL = json.loads(os.environ['FE_CQ_COL'])
TREND_FEATS = {'mnf': -1, 'mdf': -1, 'log_fi': +1, 'log_rel_rms': +1}   # expected direction of change with fatigue


class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x); st.flush()
    def flush(self):
        for st in self.s: st.flush()


# ================================================================ test helpers (Step 6, unchanged)
def load(ds):
    b = pd.read_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz')
    m = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz')
    keep = ['subject', 'task', 't'] + [c for c in m.columns if c.startswith(('pt_', 'lo_', 'hi_'))]
    d = b.merge(m[keep], on=['subject', 'task', 't'], how='inner', validate='one_to_one')
    assert len(d) == len(b) == len(m), 'baseline and M predictions do not cover the same test steps'
    return d.sort_values(['subject', 'task', 't']).reset_index(drop=True)

def checkpoint_rows(d, ck):
    f = float(ck.split('_')[1]); rows = []
    for (s, k), g in d.groupby(['subject', 'task'], sort=True):
        T, tt = g['T_end'].iloc[0], g['t'].values
        i = int(np.argmin(np.abs(tt - f * T)))
        if abs(tt[i] - f * T) <= 1.0:
            rows.append(g.iloc[i])
    return pd.DataFrame(rows).reset_index(drop=True)

def paired_test(cp, a, b, metric, rng):
    if metric == 'ae':
        da, db = np.abs(cp[f'pt_{a}'] - cp['remaining_s']), np.abs(cp[f'pt_{b}'] - cp['remaining_s'])
    else:
        da, db = cp[f'hi_{a}'] - cp[f'lo_{a}'], cp[f'hi_{b}'] - cp[f'lo_{b}']
    t = pd.DataFrame({'subject': cp['subject'].values, 'a': da.values, 'b': db.values, 'diff': (da - db).values})
    subj = t.groupby('subject')[['a', 'b', 'diff']].mean()
    dif = subj['diff'].values
    nz = dif[dif != 0]
    p = float(wilcoxon(nz, alternative='two-sided').pvalue) if len(nz) > 0 else 1.0
    rk = rankdata(np.abs(nz)); r_rb = float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()) if len(nz) else 0.0
    groups = [g['diff'].values for _, g in t.groupby('subject', sort=True)]
    med_b, mean_b = np.empty(N_BOOT), np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        sm = np.array([groups[j][rng.integers(0, len(groups[j]), len(groups[j]))].mean() for j in pick])
        med_b[i], mean_b[i] = np.median(sm), sm.mean()
    return dict(n_subjects=len(subj), n_trials=len(t), mean_a=subj['a'].mean(), mean_b=subj['b'].mean(),
                median_diff=float(np.median(dif)), median_diff_lo=float(np.quantile(med_b, 0.025)),
                median_diff_hi=float(np.quantile(med_b, 0.975)), mean_diff=float(dif.mean()),
                mean_diff_lo=float(np.quantile(mean_b, 0.025)), mean_diff_hi=float(np.quantile(mean_b, 0.975)),
                pct_change_of_means=float(100 * (subj['a'].mean() - subj['b'].mean()) / subj['b'].mean()),
                subjects_a_better=int((dif < 0).sum()), rank_biserial=r_rb, p=p)

def tkey(df):
    df = df.copy(); df['tk'] = np.round(df['t'].astype(float) * 1000).astype(np.int64); return df

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)

def show(a, b, r):
    return (f"{a} vs {b}: {r['mean_a']:.2f} vs {r['mean_b']:.2f} s | mean difference {r['mean_diff']:+.2f} s "
            f"(95% CI {r['mean_diff_lo']:+.2f} to {r['mean_diff_hi']:+.2f}) | {a} better in "
            f"{r['subjects_a_better']}/{r['n_subjects']} | p = {r['p']:.4f}")

def setting_name(m, conf):
    return f"{m}|R={conf['R']}" + (f"|{conf['feats']}|k={conf['kappa']}" if m == 'M' else '')


# ================================================================ main
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Step 17 run at', datetime.datetime.now().isoformat())
    print(f'Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | scipy {scipy.__version__}')
    t0 = time.time()
    n22_tests = []

    # ============================================================ N22a
    print('\n' + '=' * 100 + '\nN22a  Out-of-sample (nested) choice of settings from the wider grid, Rotation\n' + '=' * 100)
    base = load('rotation')
    cps = {f: tkey(checkpoint_rows(base, f'frac_{f}')) for f in (0.3, 0.7)}
    subjects = sorted(cps[0.3]['subject'].unique())
    names, err = [], {}                      # err[name][f]: trial-level frame with subject, task, tk, pt, ae
    for s_i, (m, conf) in enumerate(SETTINGS):
        name = setting_name(m, conf)
        part = pd.read_pickle(f'{PARTS}/grid_{s_i:03d}.pkl')
        assert part.get('stamp') == STAMP16 + name, f'grid part {s_i} is not {name}; results not used'
        p = tkey(part['pred'])
        err[name] = {}
        for f in (0.3, 0.7):
            j = cps[f][['subject', 'task', 'tk', 'remaining_s']].merge(p[p.frac == f][['subject', 'task', 'tk', 'pt']],
                                                                       on=['subject', 'task', 'tk'], how='inner')
            assert len(j) == len(cps[f]), f'{name}: checkpoint steps missing'
            j['ae'] = np.abs(j['pt'] - j['remaining_s'])
            err[name][f] = j
        names.append(name)
    # subject-level MAE per setting (rows: settings, columns: subjects)
    S = {f: pd.DataFrame({n: err[n][f].groupby('subject')['ae'].mean() for n in names}).T[subjects] for f in (0.3, 0.7)}
    # code check: hindsight MAEs must equal n21b_grid.csv
    g21 = pd.read_csv(f'{BASE}/results/n21b_grid.csv').set_index('setting')
    dmax = max(float(np.max(np.abs(S[0.3].mean(axis=1) - g21.loc[names, 'mae_30']))),
               float(np.max(np.abs(S[0.7].mean(axis=1) - g21.loc[names, 'mae_70']))))
    ok = dmax < 1e-9
    print(f'  code check (all 80 settings, subject-level MAE at 30% and 70% against n21b_grid.csv): largest difference '
          f'{dmax:.2e} s -> {"PASSED" if ok else "FAILED"}')
    assert ok, 'N22a code check failed; results not used'
    mM = [n for n in names if n.startswith('M|')]; m0 = [n for n in names if n.startswith('M0|')]

    # Pareto description over all subjects
    all30, all70 = S[0.3].mean(axis=1), S[0.7].mean(axis=1)
    best0_30, best0_70 = all30[m0].min(), all70[m0].min()
    both = [n for n in mM if all30[n] < best0_30 and all70[n] < best0_70]
    print(f'  M settings below the best M0 at both 30% ({best0_30:.2f} s) and 70% ({best0_70:.2f} s), all subjects: '
          f'{len(both)} of {len(mM)}' + (': ' + ', '.join(f'{n} ({all30[n]:.2f}, {all70[n]:.2f})' for n in both) if both else ''))
    print(f'  M settings: MAE at 30% from {all30[mM].min():.2f} to {all30[mM].max():.2f} s (median {all30[mM].median():.2f}); '
          f'at 70% from {all70[mM].min():.2f} to {all70[mM].max():.2f} s (median {all70[mM].median():.2f})')
    print(f'  M0 settings: MAE at 30% from {all30[m0].min():.2f} to {all30[m0].max():.2f} s; at 70% from '
          f'{all70[m0].min():.2f} to {all70[m0].max():.2f} s')

    choice_rows = []
    for c_i, crit in enumerate(['mae_30', 'mean_30_70']):
        crit_tab = S[0.3] if crit == 'mae_30' else (S[0.3] + S[0.7]) / 2.0
        cp = {f: cps[f].copy() for f in (0.3, 0.7)}
        chosen = {}
        for s in subjects:
            others = [x for x in subjects if x != s]
            sc = crit_tab[others].mean(axis=1)
            chosen[s] = (sc[mM].idxmin(), sc[m0].idxmin())
            choice_rows.append(dict(criterion=crit, subject=s, M_setting=chosen[s][0], M0_setting=chosen[s][1],
                                    M_criterion_s=float(sc[mM].min()), M0_criterion_s=float(sc[m0].min())))
        for f in (0.3, 0.7):
            for col, idx in [('Mn', 0), ('M0n', 1)]:
                parts = []
                for s in subjects:
                    e = err[chosen[s][idx]][f]; parts.append(e[e.subject == s][['subject', 'task', 'tk', 'pt']])
                cp[f] = cp[f].merge(pd.concat(parts).rename(columns={'pt': f'pt_{col}'}), on=['subject', 'task', 'tk'],
                                    how='inner', validate='one_to_one')
            assert len(cp[f]) == len(cps[f])
        ch = pd.DataFrame([r for r in choice_rows if r['criterion'] == crit])
        print(f'\n  criterion: {"subject-level MAE at 30%" if crit == "mae_30" else "mean of subject-level MAE at 30% and 70%"} '
              f'over the other {len(subjects) - 1} subjects')
        print('    M settings chosen (folds): ' + ', '.join(f'{k} ({v})' for k, v in ch['M_setting'].value_counts().items()))
        print('    M0 settings chosen (folds): ' + ', '.join(f'{k} ({v})' for k, v in ch['M0_setting'].value_counts().items()))
        for f_i, f in enumerate((0.3, 0.7)):
            for q, other in enumerate(['M0n', 'B1']):
                r = paired_test(cp[f], 'Mn', other, 'ae', np.random.default_rng([SEED, N22_STREAM, 1, c_i, f_i, q]))
                print(f'    {int(f * 100)}%: ' + show('M (nested)', 'M0 (nested)' if other == 'M0n' else 'B1', r))
                n22_tests.append(dict(family='exploratory', source='N22a', dataset='rotation',
                                      test=f'nested M vs {"nested M0" if other == "M0n" else "B1"} at frac_{f}, criterion {crit}',
                                      criterion=crit, checkpoint=f'frac_{f}', comparison=f'Mn vs {other}', **r,
                                      effect=r['mean_diff'], ci_lo=r['mean_diff_lo'], ci_hi=r['mean_diff_hi']))
    pd.DataFrame(choice_rows).to_csv(f'{BASE}/results/n22a_choices.csv', index=False)
    pd.DataFrame(n22_tests).to_csv(f'{BASE}/results/n22a_tests.csv', index=False)

    # ============================================================ N22b
    print('\n' + '=' * 100 + '\nN22b  False discovery rates, completed\n' + '=' * 100)
    def n21d_inputs(e5_cq):
        allt = []
        st = pd.read_csv(f'{BASE}/results/stats_tests.csv')
        for _, r in st[st.role.isin(['secondary', 'exploratory'])].iterrows():
            allt.append(dict(family=r.role, source='N12', dataset=r.dataset, test=r.test, p=r.p, effect=r.mean_diff))
        for _, r in pd.read_csv(f'{BASE}/results/e4_tests.csv').iterrows():
            allt.append(dict(family='exploratory', source='E4', dataset=r.dataset,
                             test=f'{r.method} vs B1, timely share, {r.rule} rule, {r.threshold_s:g} s', p=r.p, effect=r.timely_minus_B1))
        e5 = pd.read_csv(f'{BASE}/results/e5_tests.csv')
        if e5_cq is not None:
            e5 = pd.concat([e5[e5.dataset != 'cerqueira'], e5_cq], ignore_index=True)
        for _, r in e5.iterrows():
            allt.append(dict(family='exploratory', source='E5', dataset=r.dataset, test=f'{r.comparison} at {r.checkpoint}',
                             p=r.p, effect=r.mean_diff))
        for _, r in pd.read_csv(f'{BASE}/results/transfer_tests.csv').iterrows():
            allt.append(dict(family='exploratory', source='N20', dataset='swifties', test=f'{r.comparison} at {r.checkpoint}',
                             p=r.p, effect=r.mean_diff))
        n21 = pd.read_csv(f'{BASE}/results/n21_tests.csv')
        allt += n21[['family', 'source', 'dataset', 'test', 'p', 'effect']].to_dict('records')
        return pd.DataFrame(allt)

    def add_q(fd, col):
        fd[col] = np.nan
        for fam in fd.family.unique():
            i = fd.family == fam
            fd.loc[i, col] = bh(fd.loc[i, 'p'].values)
        return fd

    # code check: N21d as run is reproduced from its inputs
    old = add_q(n21d_inputs(None), 'q')
    f21 = pd.read_csv(f'{BASE}/results/n21d_fdr.csv')
    ok = len(old) == len(f21) and float(np.max(np.abs(old['q'].values - f21['q'].values))) < 1e-12 and \
         (old['test'].values == f21['test'].values).all()
    print(f'  code check (N21d recomputed from its inputs): {len(old)} tests, '
          f'largest q difference {float(np.max(np.abs(old["q"].values - f21["q"].values))):.1e} -> {"PASSED" if ok else "FAILED"}')
    assert ok, 'N22b code check failed; results not used'

    # (1) corrected Cerqueira E5 inputs, plus N22a
    rc = pd.read_csv(f'{BASE}/results/e5_tests_cerqueira_recheck.csv')
    e5o = pd.read_csv(f'{BASE}/results/e5_tests.csv'); e5o = e5o[e5o.dataset == 'cerqueira']
    cmp = e5o.merge(rc, on=['checkpoint', 'comparison'], suffixes=('_old', '_new'))
    assert len(cmp) == len(e5o) == len(rc), 'Cerqueira E5 recheck does not match the original comparisons'
    print('  Cerqueira E5, original against rechecked inputs (mean difference; p):')
    for _, r in cmp.iterrows():
        print(f'    {r.comparison} at {r.checkpoint}: {r.mean_diff_old:+.3f} -> {r.mean_diff_new:+.3f} s; '
              f'p {r.p_old:.4f} -> {r.p_new:.4f}')
    fd = n21d_inputs(rc)
    fd = pd.concat([fd, pd.DataFrame(n22_tests)[['family', 'source', 'dataset', 'test', 'p', 'effect']]], ignore_index=True)
    fd = add_q(fd, 'q')
    # (2) extended exploratory family: E1 (rho of M0, B4 and B1; M's rho is H4 or its replication)
    e1 = pd.read_csv(f'{BASE}/results/e1_h4_check.csv'); e1 = e1[e1.method != 'M']
    ext = pd.concat([fd[fd.family == 'exploratory'][['family', 'source', 'dataset', 'test', 'p', 'effect']],
                     pd.DataFrame([dict(family='exploratory', source='E1', dataset=r.dataset,
                                        test=f'Spearman rho of gain ({r.method}) with endurance misjudgement', p=r.p,
                                        effect=r.rho) for _, r in e1.iterrows()])], ignore_index=True)
    ext['q_extended'] = bh(ext['p'].values)
    assert not ext.duplicated(['source', 'dataset', 'test']).any(), 'test labels are not unique; merge would duplicate rows'
    n_before = len(fd)
    fd = fd.merge(ext[['source', 'dataset', 'test', 'q_extended']], on=['source', 'dataset', 'test'], how='left')
    assert len(fd) == n_before, 'merge changed the number of tests'
    fd = pd.concat([fd, ext[ext.source == 'E1']], ignore_index=True)
    # (3) sensitivity family
    sens = []
    for _, r in pd.read_csv(f'{BASE}/results/sensitivity_tests.csv').iterrows():
        if r.analysis != 'R0':
            sens.append(dict(source=r.analysis, dataset=r.dataset, test='M vs B1 at frac_0.3 (H1 comparison)', p=r.H1_p,
                             effect=r.H1_mean_diff))
    for _, r in pd.read_csv(f'{BASE}/results/sensitivity_endpoints.csv').iterrows():
        sens.append(dict(source=r.analysis, dataset=r.dataset, test='M vs B1 at frac_0.3 (H1 comparison)', p=r.H1_p,
                         effect=r.H1_mean_diff))
        for a_, b_, ck in [('B4', 'B1', 'frac_0.3'), ('B4', 'M', 'frac_0.3'), ('B4', 'B1', 'frac_0.7'), ('B4', 'M', 'frac_0.7')]:
            tag = f'{a_}_vs_{b_}_{ck}'
            sens.append(dict(source=r.analysis, dataset=r.dataset, test=f'{a_} vs {b_} at {ck}', p=r[f'{tag}_p'],
                             effect=r[f'{tag}_mean_diff']))
    for _, r in pd.read_csv(f'{BASE}/results/s4_tests.csv').iterrows():
        sens.append(dict(source='S4', dataset='swifties', test=f'{r.comparison} at {r.checkpoint}', p=r.p, effect=r.mean_diff))
    for _, r in pd.read_csv(f'{BASE}/results/s7_tests.csv').iterrows():
        sens.append(dict(source='S7', dataset=r.dataset, test=f'{r.comparison} at {r.checkpoint}', p=r.p, effect=r.mean_diff))
    sens = pd.DataFrame(sens); sens['family'] = 'sensitivity'; sens['q'] = bh(sens['p'].values)
    fd = pd.concat([fd, sens], ignore_index=True)
    fd['p_below_005'] = fd.p < 0.05
    fd['q_below_005'] = fd.q < 0.05
    fd.to_csv(f'{BASE}/results/n22b_fdr.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_colwidth', 90, 'display.max_rows', 500):
        for fam in ['secondary', 'exploratory', 'sensitivity']:
            f_ = fd[(fd.family == fam) & (fd.source != 'E1')]
            print(f'\n  {fam}: {len(f_)} tests, {int((f_.p < 0.05).sum())} with p < 0.05, {int((f_.q < 0.05).sum())} with q < 0.05')
            if fam == 'exploratory':
                chg = f_.merge(f21[['source', 'dataset', 'test', 'q']], on=['source', 'dataset', 'test'], how='inner',
                               suffixes=('', '_n21d'))
                flip = chg[(chg.q < 0.05) != (chg.q_n21d < 0.05)]
                print(f'    tests whose survival changed from N21d: {len(flip)}' +
                      ('' if flip.empty else '\n' + flip[['source', 'dataset', 'test', 'p', 'q_n21d', 'q']].round(4).to_string(index=False)))
                print('    N22a tests:')
                print(f_[f_.source == 'N22a'][['test', 'effect', 'p', 'q']].round(4).to_string(index=False))
                fx = fd[fd.family == 'exploratory']
                print(f'    extended family with E1: {int(fx.q_extended.notna().sum())} tests, '
                      f'{int((fx.q_extended < 0.05).sum())} with q < 0.05; E1 tests:')
                print(fx[fx.source == 'E1'][['dataset', 'test', 'effect', 'p', 'q_extended']].round(4).to_string(index=False))
                flip2 = fx[fx.q_extended.notna() & fx.q.notna() & ((fx.q < 0.05) != (fx.q_extended < 0.05))]
                print(f'    tests whose survival differs between the family without and with E1: {len(flip2)}' +
                      ('' if flip2.empty else '\n' + flip2[['source', 'dataset', 'test', 'p', 'q', 'q_extended']].round(4).to_string(index=False)))
            else:
                print(f_[['source', 'dataset', 'test', 'effect', 'p', 'q']].sort_values('p').round(4).to_string(index=False))

    # ============================================================ N22c
    print('\n' + '=' * 100 + '\nN22c  Descriptive analyses of Section 11\n' + '=' * 100)
    end_rows, trend_rows, gap_rows = [], [], []
    icol = {'rotation': 'intensity_mid', 'swifties': 'intensity_actual', 'cerqueira': None}
    for ds in ['rotation', 'swifties', 'cerqueira']:
        tr = pd.read_csv(f'{BASE}/features/{ds}_trials.csv')
        pool = tr[~tr['excluded_entirely'].astype(bool)]
        for k, g in pool.groupby('task', sort=True):
            T = g['T_end'].astype(float)
            r = dict(dataset=ds, task=k, n_trials=len(g), n_emg_evaluable=int(g['emg_evaluable'].astype(bool).sum()),
                     median_s=T.median(), q25_s=T.quantile(0.25), q75_s=T.quantile(0.75), min_s=T.min(), max_s=T.max())
            if icol[ds]:
                r['intensity_median'] = float(g[icol[ds]].astype(float).median())
            end_rows.append(r)
        win = pd.read_csv(f'{BASE}/features/{ds}_windows.csv.gz')
        win = win[win['emg_evaluable'].astype(bool)].sort_values(['subject', 'task', 't'])
        muscles = sorted({c.split('__')[0] for c in win.columns if c.endswith('__mnf')})
        for mu in muscles:
            win[f'{mu}__log_rel_rms'] = np.log(np.clip(win[f'{mu}__rel_rms'].astype(float), 1e-3, None))
        info = tr.set_index(['subject', 'task'])
        n_prime_missing = 0
        for (s, k), g in win.groupby(['subject', 'task'], sort=True):
            row = info.loc[(s, k)]
            if ds == 'rotation':
                prime = PRIME['rotation'].get(row['direction'])
            elif ds == 'swifties':
                prime = PRIME['swifties'].get(row['joint'])
            else:
                prime = CQ_COL.get(row['agonist'], row['agonist'])
            if prime not in muscles:
                n_prime_missing += 1
            n = len(g); h = max(1, int(round(0.1 * n)))
            tt = g['t'].values
            for mu in muscles:
                for f, sgn in TREND_FEATS.items():
                    y = g[f'{mu}__{f}'].values.astype(float)
                    a, b = np.nanmedian(y[:h]), np.nanmedian(y[-h:])
                    ok_ = ~np.isnan(y)
                    rho = spearmanr(tt[ok_], y[ok_]).correlation if ok_.sum() >= 5 else np.nan
                    trend_rows.append(dict(dataset=ds, subject=s, task=k, muscle=mu, prime=(mu == prime), feature=f,
                                           change=b - a, expected=float(np.sign(b - a) == sgn) if np.isfinite(b - a) else np.nan,
                                           rho=rho, n_windows=n))
        if n_prime_missing:
            print(f'  {ds}: prime mover not among the EMG columns in {n_prime_missing} trials (excluded from the prime-mover rows)')
        if ds == 'cerqueira':
            ev = tr[~tr['excluded_entirely'].astype(bool)].copy()
            ev['gap_s'] = ev['T_end'].astype(float) - ev['emg_end_s'].astype(float)
            for s, g in ev.groupby('subject', sort=True):
                gap_rows.append(dict(subject=s, n_trials=len(g), median_gap_s=g['gap_s'].median(), max_gap_s=g['gap_s'].max(),
                                     n_gap_over_2s=int((g['gap_s'] > 2.0).sum())))
    end = pd.DataFrame(end_rows); end.to_csv(f'{BASE}/results/n22c_endurance.csv', index=False)
    tr_ = pd.DataFrame(trend_rows)
    summ = []
    for (ds, mu, f), g in tr_.groupby(['dataset', 'muscle', 'feature'], sort=True):
        for label, h in [('all trials', g), ('prime mover', g[g.prime])]:
            if len(h) == 0:
                continue
            summ.append(dict(dataset=ds, muscle=mu, feature=f, subset=label, n_trial_muscles=len(h),
                             median_change=h['change'].median(), q25_change=h['change'].quantile(0.25),
                             q75_change=h['change'].quantile(0.75), share_expected=h['expected'].mean(),
                             median_within_trial_rho=h['rho'].median()))
    for (ds, f), g in tr_[tr_.prime].groupby(['dataset', 'feature'], sort=True):
        summ.append(dict(dataset=ds, muscle='prime mover, pooled', feature=f, subset='prime mover', n_trial_muscles=len(g),
                         median_change=g['change'].median(), q25_change=g['change'].quantile(0.25),
                         q75_change=g['change'].quantile(0.75), share_expected=g['expected'].mean(),
                         median_within_trial_rho=g['rho'].median()))
    trend = pd.DataFrame(summ); trend.to_csv(f'{BASE}/results/n22c_emg_trends.csv', index=False)
    gap = pd.DataFrame(gap_rows); gap.to_csv(f'{BASE}/results/n22c_cerqueira_gap.csv', index=False)
    tun = pd.read_csv(f'{BASE}/results/m_tuning.csv'); tun = tun[tun.selected.astype(bool)]
    set_rows = []
    for (ds, m), g in tun.groupby(['dataset', 'method'], sort=True):
        glob = g[g.fold.astype(str) == 'global']['config'].tolist()
        folds = g[g.fold.astype(str) != 'global']
        for c, n in folds['config'].value_counts().items():
            set_rows.append(dict(dataset=ds, method=m, config=c, n_folds=int(n), global_setting=(c in glob)))
        if folds.empty:
            for c in glob:
                set_rows.append(dict(dataset=ds, method=m, config=c, n_folds=0, global_setting=True))
    sets = pd.DataFrame(set_rows); sets.to_csv(f'{BASE}/results/n22c_settings.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 500, 'display.max_columns', 30):
        print('  endurance time by task (s), trials not excluded entirely:'); print(end.round(1).to_string(index=False))
        print('\n  within-trial change of each EMG feature, last 10% minus first 10% of windows (EMG-evaluable trials):')
        print(trend.round(3).to_string(index=False))
        print('\n  Cerqueira, label end minus EMG end per subject (s):'); print(gap.round(2).to_string(index=False))
        print('\n  settings selected (Rotation per fold; global setting marked):'); print(sets.to_string(index=False))
    print(f'\nTotal {(time.time() - t0) / 60:.1f} min')
    print('saved: results/n22a_choices.csv, n22a_tests.csv, n22b_fdr.csv, n22c_endurance.csv, n22c_emg_trends.csv, '
          'n22c_cerqueira_gap.csv, n22c_settings.csv')
print(f'\nSaved full output to {LOG_PATH}')
