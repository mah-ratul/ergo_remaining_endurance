# ===== Step 6: Confirmatory statistics (H1 to H4, Holm), replication, secondary and exploratory comparisons =====
# Analysis Plan v1.6, Section 9 and note N12 (written before this code was run on real data).
# Reads  Drive/fatigue_data/results/baselines_predictions_{dataset}.csv.gz and m_predictions_{dataset}.csv.gz
# Writes Drive/fatigue_data/results/stats_tests.csv, stats_subject_level.csv
# Log:   Drive/fatigue_data/logs/stats.txt

import os, sys, json, datetime, platform, contextlib, warnings
import numpy as np, pandas as pd
import scipy
from scipy.stats import wilcoxon, spearmanr, rankdata
warnings.filterwarnings('ignore', category=RuntimeWarning)

IN_COLAB = os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/fatigue_data'
else:
    BASE = os.environ.get('FE_BASE', './base')
LOG_PATH = f'{BASE}/logs/stats.txt'

SEED, N_BOOT, COV_TARGET, SUBJ_COV = 20261202, 10000, 0.88, 0.80
CK = 'frac_0.3'                                   # primary checkpoint (Section 2)
COMPARATOR = 'B1'                                 # fixed in R3
DATASETS = ['rotation', 'swifties', 'cerqueira']  # Rotation primary; the others are replication
FRACS = [round(0.1 * k, 1) for k in range(1, 10)]
L1 = lambda r: np.log(np.maximum(r, 0.0) + 1.0)

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x); st.flush()
    def flush(self):
        for st in self.s: st.flush()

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

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj

def paired_test(cp, a, b, metric, rng):
    """Subject-level paired comparison of method a against b at one checkpoint. metric: 'ae' (absolute error, s),
    'width' (interval width, s). Returns dict with Wilcoxon p, rank-biserial r and hierarchical-bootstrap CIs."""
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
    for i in range(N_BOOT):                                     # subjects, then trials within subject
        pick = rng.integers(0, len(groups), len(groups))
        sm = np.array([groups[j][rng.integers(0, len(groups[j]), len(groups[j]))].mean() for j in pick])
        med_b[i], mean_b[i] = np.median(sm), sm.mean()
    return dict(n_subjects=len(subj), n_trials=len(t), mean_a=subj['a'].mean(), mean_b=subj['b'].mean(),
                median_diff=float(np.median(dif)), median_diff_lo=float(np.quantile(med_b, 0.025)),
                median_diff_hi=float(np.quantile(med_b, 0.975)), mean_diff=float(dif.mean()),
                mean_diff_lo=float(np.quantile(mean_b, 0.025)), mean_diff_hi=float(np.quantile(mean_b, 0.975)),
                pct_change_of_means=float(100 * (subj['a'].mean() - subj['b'].mean()) / subj['b'].mean()),
                subjects_a_better=int((dif < 0).sum()), rank_biserial=r_rb, p=p)

def coverage_test(d, m, rng):
    """H2: coverage pooled over all test steps of method m; hierarchical bootstrap over subjects, then trials."""
    cov = ((d['remaining_s'] >= d[f'lo_{m}']) & (d['remaining_s'] <= d[f'hi_{m}'])).astype(float)
    tr = pd.DataFrame({'subject': d['subject'], 'task': d['task'], 'c': cov}).groupby(['subject', 'task'])['c'].agg(['sum', 'size'])
    by_s = [g[['sum', 'size']].values for _, g in tr.groupby(level=0, sort=True)]
    subj_cov = np.array([x[:, 0].sum() / x[:, 1].sum() for x in by_s])
    est = float(cov.mean()); boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = rng.integers(0, len(by_s), len(by_s)); num = den = 0.0
        for j in pick:
            x = by_s[j][rng.integers(0, len(by_s[j]), len(by_s[j]))]; num += x[:, 0].sum(); den += x[:, 1].sum()
        boot[i] = num / den
    return dict(n_subjects=len(by_s), n_steps=len(d), coverage=est, ci_lo=float(np.quantile(boot, 0.025)),
                ci_hi=float(np.quantile(boot, 0.975)), share_subjects_cov_ge_080=float((subj_cov >= SUBJ_COV).mean()),
                p=float((boot < COV_TARGET).mean()))          # one-sided: evidence that coverage is at least 0.88

def h4_test(d, cp, rng):
    """H4: Spearman correlation between each subject's gain (B2 error minus M error at 30%) and the subject's mean
    absolute log ratio of actual endurance to B2's prediction of endurance at the first step of each trial."""
    first = d.groupby(['subject', 'task'], sort=True).first().reset_index()
    first['dev'] = np.abs(np.log(first['T_end'] / (first['pt_B2'] + first['t'])))
    dev = first.groupby('subject')['dev'].mean()
    gain = (np.abs(cp['pt_B2'] - cp['remaining_s']) - np.abs(cp['pt_M'] - cp['remaining_s'])).groupby(cp['subject']).mean()
    j = pd.concat([gain.rename('gain'), dev.rename('dev')], axis=1).dropna()
    rho, p = spearmanr(j['gain'], j['dev'])
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        s = j.iloc[rng.integers(0, len(j), len(j))]
        boot[i] = spearmanr(s['gain'], s['dev'])[0]
    return dict(n_subjects=len(j), rho=float(rho), ci_lo=float(np.nanquantile(boot, 0.025)),
                ci_hi=float(np.nanquantile(boot, 0.975)), p=float(p))

rows, subj_rows = [], []
with open(LOG_PATH, 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Statistics run at', datetime.datetime.now().isoformat())
    print('Settings:', json.dumps(dict(seed=SEED, n_boot=N_BOOT, checkpoint=CK, comparator=COMPARATOR,
                                       coverage_target=COV_TARGET)))
    print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '| scipy',
          scipy.__version__, '|', platform.platform())
    for ds_i, ds in enumerate(DATASETS):
        role = 'confirmatory' if ds == 'rotation' else 'replication'
        d = load(ds); cp = checkpoint_rows(d, CK)
        rng = lambda k: np.random.default_rng([SEED, 6, ds_i, k])
        print('\n' + '=' * 100 + f'\n{ds.upper()} ({role}) | test steps {len(d)} | trials at {CK}: {len(cp)} | '
              f'subjects {cp.subject.nunique()}\n' + '=' * 100)
        res = {}
        res['H1'] = paired_test(cp, 'M', COMPARATOR, 'ae', rng(1))
        res['H2'] = coverage_test(d, 'M', rng(2))
        res['H3'] = paired_test(cp, 'M', COMPARATOR, 'width', rng(3))
        res['H4'] = h4_test(d, cp, rng(4))
        if ds == 'rotation':
            adj = holm([res[h]['p'] for h in ['H1', 'H2', 'H3', 'H4']])
            for h, a in zip(['H1', 'H2', 'H3', 'H4'], adj): res[h]['p_holm'] = float(a)
        for h in ['H1', 'H2', 'H3', 'H4']:
            rows.append(dict(dataset=ds, role=role, test=h, **res[h]))
        r = res['H1']
        print(f"H1  MAE at 30%: M {r['mean_a']:.1f} s vs {COMPARATOR} {r['mean_b']:.1f} s | median subject difference "
              f"{r['median_diff']:+.2f} s (95% CI {r['median_diff_lo']:+.2f} to {r['median_diff_hi']:+.2f}) | mean difference "
              f"{r['mean_diff']:+.2f} s (95% CI {r['mean_diff_lo']:+.2f} to {r['mean_diff_hi']:+.2f}) | change {r['pct_change_of_means']:+.1f}% | "
              f"M better in {r['subjects_a_better']}/{r['n_subjects']} subjects | rank-biserial {r['rank_biserial']:+.2f} | "
              f"Wilcoxon p = {r['p']:.4f}" + (f" | Holm p = {r['p_holm']:.4f}" if 'p_holm' in r else ''))
        r = res['H2']
        print(f"H2  coverage of M over all test steps {r['coverage']:.3f} (95% CI {r['ci_lo']:.3f} to {r['ci_hi']:.3f}) | "
              f"subjects with coverage >= 0.80: {100 * r['share_subjects_cov_ge_080']:.0f}% | one-sided bootstrap p (coverage < 0.88) "
              f"= {r['p']:.4f}" + (f" | Holm p = {r['p_holm']:.4f}" if 'p_holm' in r else ''))
        r = res['H3']
        print(f"H3  interval width at 30%: M {r['mean_a']:.1f} s vs {COMPARATOR} {r['mean_b']:.1f} s | median subject difference "
              f"{r['median_diff']:+.1f} s (95% CI {r['median_diff_lo']:+.1f} to {r['median_diff_hi']:+.1f}) | M narrower in "
              f"{r['subjects_a_better']}/{r['n_subjects']} subjects | Wilcoxon p = {r['p']:.4f}"
              + (f" | Holm p = {r['p_holm']:.4f}" if 'p_holm' in r else ''))
        r = res['H4']
        print(f"H4  Spearman rho {r['rho']:+.3f} (95% CI {r['ci_lo']:+.3f} to {r['ci_hi']:+.3f}), n = {r['n_subjects']}, "
              f"p = {r['p']:.4f}" + (f" | Holm p = {r['p_holm']:.4f}" if 'p_holm' in r else ''))

        print('\nSecondary comparisons at 30% (Section 9; outside the Holm family): MAE, M against each')
        for k_, other in enumerate(['M0', 'B3', 'B4']):
            r = paired_test(cp, 'M', other, 'ae', rng(10 + k_))
            rows.append(dict(dataset=ds, role='secondary', test=f'M vs {other}', **r))
            print(f"  M vs {other}: {r['mean_a']:.1f} vs {r['mean_b']:.1f} s | median difference {r['median_diff']:+.2f} s "
                  f"(95% CI {r['median_diff_lo']:+.2f} to {r['median_diff_hi']:+.2f}) | M better in {r['subjects_a_better']}/"
                  f"{r['n_subjects']} | p = {r['p']:.4f}")

        print('\nExploratory comparisons (specified after M results were seen; reported as exploratory): MAE')
        for k_, (a, b, ck) in enumerate([('B4', COMPARATOR, 'frac_0.3'), ('B4', 'M', 'frac_0.7'),
                                         ('B4', COMPARATOR, 'frac_0.7'), ('M', COMPARATOR, 'frac_0.7')]):
            cpx = cp if ck == CK else checkpoint_rows(d, ck)
            r = paired_test(cpx, a, b, 'ae', rng(20 + k_))
            rows.append(dict(dataset=ds, role='exploratory', test=f'{a} vs {b} at {ck}', **r))
            print(f"  {a} vs {b} at {ck}: {r['mean_a']:.1f} vs {r['mean_b']:.1f} s | median difference {r['median_diff']:+.2f} s "
                  f"(95% CI {r['median_diff_lo']:+.2f} to {r['median_diff_hi']:+.2f}) | {a} better in {r['subjects_a_better']}/"
                  f"{r['n_subjects']} | p = {r['p']:.4f}")

        for m_ in ['B0', 'B1', 'B2', 'B3', 'B4', 'M0', 'M']:
            for f in FRACS:
                c = cp if f == 0.3 else checkpoint_rows(d, f'frac_{f:.1f}')
                e = np.abs(c[f'pt_{m_}'] - c['remaining_s']).groupby(c['subject']).mean()
                for s_, v in e.items():
                    subj_rows.append(dict(dataset=ds, method=m_, checkpoint=f'frac_{f:.1f}', subject=s_, mae_s=v))

    pd.DataFrame(rows).to_csv(f'{BASE}/results/stats_tests.csv', index=False)
    pd.DataFrame(subj_rows).to_csv(f'{BASE}/results/stats_subject_level.csv', index=False)
    print('\nsaved: results/stats_tests.csv, results/stats_subject_level.csv')
print(f'\nSaved full output to {LOG_PATH}')
