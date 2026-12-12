# ===== Step 13b: Cerqueira part of S7 with time keys that do not depend on CSV round trips; recheck of E5 (Cerqueira) =====
# Run in the same Colab session, right after the Step 13 cell (it uses the functions and MVC references defined there).
# Cause of the Step 13 failure: Cerqueira step times are not whole seconds (0.99979-s steps). pandas' default CSV parser
# does not always return the exact float that was written, so a time read once (from the feature file) and the same time
# written and read again (from a predictions file) can differ in the last binary digit, and an exact merge on 't' drops
# those steps. Here steps are matched on time rounded to the millisecond, which is unique (steps are about 1 s apart).
# Writes Drive/fatigue_data/results/s7_predictions_cerqueira.csv.gz, s7_tests.csv (Cerqueira rows replaced),
#        e5_tests_cerqueira_recheck.csv
# Log:   Drive/fatigue_data/logs/step13b.txt

need = ['refs', 'prepare', 'mvc_ratio', 'apply_s7', 'run_fold_m', 'b3_inputs', 'b3_fold', 'b3_matrix', 'load',
        'checkpoint_rows', 'paired_test', 'coverage_test', 'primary_settings', 'uses_amplitude']
missing = [n for n in need if n not in globals()]
assert not missing, f'run the Step 13 cell first in this session (missing: {missing})'

def tk(df):
    """Millisecond time key, used for every merge between tables."""
    df = df.copy(); df['tk'] = np.round(df['t'].astype(float) * 1000).astype(np.int64); return df

def kmerge(a, b, cols_b, how='inner'):
    return tk(a).merge(tk(b)[['subject', 'task', 'tk'] + cols_b], on=['subject', 'task', 'tk'], how=how,
                       validate='one_to_one')

with open(f'{BASE}/logs/step13b.txt', 'w') as logf, contextlib.redirect_stdout(Tee(sys.stdout, logf)):
    print('Step 13b run at', datetime.datetime.now().isoformat())
    ds, ds_i = 'cerqueira', DS_INDEX['cerqueira']
    try:
        # ---------------------------------------------------------- diagnosis
        w = pd.read_csv(f'{BASE}/features/{ds}_windows.csv.gz', usecols=['subject', 'task', 't', 'emg_evaluable'])
        w = w[w['emg_evaluable'].astype(bool)]
        bp = pd.read_csv(f'{BASE}/results/baselines_predictions_{ds}.csv.gz')
        j = kmerge(w, bp.rename(columns={'t': 't_pred'}).assign(t=lambda x: x['t_pred']), ['t_pred'])
        dif = np.abs(j['t'].values - j['t_pred'].values)
        print(f'  steps matched by millisecond key: {len(j)} of {len(bp)} predictions | times differing between the feature '
              f'file and the predictions file: {(dif > 0).sum()} ({(dif > 0).mean():.1%}), largest difference {dif.max():.1e} s')

        # ---------------------------------------------------------- S7, Cerqueira
        print('\n' + '=' * 100 + '\n(2) S7 CERQUEIRA: amplitude as RMS / MVC (time-key merges)\n' + '=' * 100)
        t0 = time.time()
        cfg = DATASETS[ds]
        trials, win, muscles = prepare(ds, cfg)
        ratio = mvc_ratio(ds, win, trials, refs[ds], muscles)
        ev_mask = win['emg_evaluable'].astype(bool).values
        trials['key'] = list(zip(trials['subject'], trials['task']))
        trial_rows = {k: r for k, r in zip(trials['key'], trials.to_dict('records'))}
        pool = trials[~trials['excluded_entirely'].astype(bool)].copy()
        w_s7 = apply_s7(win.copy(), ratio, with_log=True)[ev_mask].copy()
        subjects = sorted(win[ev_mask]['subject'].unique())
        by_subj, glob = primary_settings(ds)
        conf_of = {s: glob for s in subjects}
        amp = [k for k, s in enumerate(subjects) if uses_amplitude(conf_of[s])]
        mp = pd.read_csv(f'{BASE}/results/m_predictions_{ds}.csv.gz')
        done, todo = {}, []
        for k, s in enumerate(subjects):
            if k not in amp:
                done[k] = mp.loc[mp['subject'] == s, ['subject', 'task', 't', 'pt_M', 'lo_M', 'hi_M']].rename(
                    columns={'pt_M': 'pt', 'lo_M': 'lo', 'hi_M': 'hi'}).assign(fold=k)
                continue
            fp = f'{PARTS}/{ds}_fold{k:02d}.pkl'
            if os.path.exists(fp):
                part = pd.read_pickle(fp)
                if part.get('stamp') == STAMP:
                    done[k] = part['pred']; continue
            todo.append((k, s))
        jobs = (delayed(run_fold_m)(ds, cfg, k, s, pool, w_s7, muscles, trial_rows, conf_of[s]) for k, s in todo)
        for k, fp_ in Parallel(n_jobs=N_JOBS, return_as='generator_unordered')(jobs):
            pd.to_pickle(dict(stamp=STAMP, pred=fp_), f'{PARTS}/{ds}_fold{k:02d}.pkl'); done[k] = fp_
        m7 = pd.concat([done[k] for k in sorted(done)], ignore_index=True)
        print(f'  M: {len(todo)} folds computed, {len(amp) - len(todo)} resumed from Step 13')

        btr, bwin, feat_cols, type_levels, bpool = b3_inputs(ds)
        bsub = sorted(bwin['subject'].unique())
        chk = b3_fold(0, bsub[0], bwin, b3_matrix(bwin, B3_TYPES[ds], feat_cols, type_levels), bpool)
        j = kmerge(chk, bp, ['pt_B3', 'lo_B3', 'hi_B3'])
        dmax = float(np.max(np.abs(j[['pt', 'lo', 'hi']].values - j[['pt_B3', 'lo_B3', 'hi_B3']].values)))
        print(f'  code check, B3 (fold 0, primary features): {len(j)} of {len(chk)} steps matched, largest difference '
              f'{dmax:.2e} s -> {"PASSED" if len(j) == len(chk) and dmax < 1e-6 else "FAILED"}')
        bwin7 = apply_s7(bwin.copy(), mvc_ratio(ds, bwin, btr, refs[ds], muscles), with_log=False)
        X7 = b3_matrix(bwin7, B3_TYPES[ds], feat_cols, type_levels)
        b7 = pd.concat([b3_fold(k, s, bwin7, X7, bpool) for k, s in enumerate(bsub)], ignore_index=True)

        s7 = kmerge(m7.rename(columns={'pt': 'pt_Ms7', 'lo': 'lo_Ms7', 'hi': 'hi_Ms7'}).drop(columns='fold'),
                    b7.rename(columns={'pt': 'pt_B3s7', 'lo': 'lo_B3s7', 'hi': 'hi_B3s7'}),
                    ['pt_B3s7', 'lo_B3s7', 'hi_B3s7'], how='outer').drop(columns='tk')
        s7.to_csv(f'{BASE}/results/s7_predictions_{ds}.csv.gz', index=False, compression='gzip')
        prim = load(ds)
        d = kmerge(prim, s7, ['pt_Ms7', 'lo_Ms7', 'hi_Ms7', 'pt_B3s7', 'lo_B3s7', 'hi_B3s7']).drop(columns='tk')
        assert len(d) == len(prim) == len(s7), f'S7 steps {len(s7)}, primary {len(prim)}, matched {len(d)}'
        print(f'  all {len(d)} primary test steps matched')
        dm = np.abs(d['pt_Ms7'] - d['pt_M']); db = np.abs(d['pt_B3s7'] - d['pt_B3'])
        print(f'  steps changed by more than 0.01 s: M {(dm > 0.01).mean():.1%}, B3 {(db > 0.01).mean():.1%}')
        covs = {m: float(((d.remaining_s >= d[f'lo_{m}']) & (d.remaining_s <= d[f'hi_{m}'])).mean())
                for m in ['Ms7', 'M', 'B3s7', 'B3']}
        cv = coverage_test(d, 'Ms7', np.random.default_rng([SEED, 19, ds_i, 9]))
        print(f"  coverage over all steps: M under S7 {cv['coverage']:.3f} (95% CI {cv['ci_lo']:.3f} to {cv['ci_hi']:.3f}), "
              f"M primary {covs['M']:.3f}, B3 under S7 {covs['B3s7']:.3f}, B3 primary {covs['B3']:.3f}")
        tests = []
        for c_i, ck in enumerate(['frac_0.3', 'frac_0.7']):
            cp = checkpoint_rows(d, ck)
            mae = {m: float(np.abs(cp[f'pt_{m}'] - cp['remaining_s']).groupby(cp['subject']).mean().mean())
                   for m in ['Ms7', 'M', 'B3s7', 'B3', 'B1', 'M0', 'B4']}
            print(f'  {ck}: MAE (s) M under S7 {mae["Ms7"]:.2f}, M {mae["M"]:.2f}, B3 under S7 {mae["B3s7"]:.2f}, '
                  f'B3 {mae["B3"]:.2f} | unchanged: B1 {mae["B1"]:.1f}, M0 {mae["M0"]:.1f}, B4 {mae["B4"]:.1f}')
            pairs = [('Ms7', 'M'), ('B3s7', 'B3')] + ([('Ms7', 'B1')] if ck == 'frac_0.3' else [])
            for q, (a, b_) in enumerate(pairs):
                r = paired_test(cp, a, b_, 'ae', np.random.default_rng([SEED, 19, ds_i, c_i, q]))
                name = {'Ms7': 'M under S7', 'B3s7': 'B3 under S7'}[a] + ' vs ' + {'M': 'M primary', 'B3': 'B3 primary',
                                                                                 'B1': 'B1'}[b_]
                tests.append(dict(dataset=ds, checkpoint=ck, comparison=name, **r,
                                  coverage_Ms7=cv['coverage'], coverage_Ms7_lo=cv['ci_lo'], coverage_Ms7_hi=cv['ci_hi'],
                                  **{f'coverage_pooled_{m}': v for m, v in covs.items()},
                                  **{f'MAE_{m}': v for m, v in mae.items()}))
                print(f"    {name}: mean difference {r['mean_diff']:+.2f} s (95% CI {r['mean_diff_lo']:+.2f} to "
                      f"{r['mean_diff_hi']:+.2f}) | better in {r['subjects_a_better']}/{r['n_subjects']} | p = {r['p']:.4f}")
        old = pd.read_csv(f'{BASE}/results/s7_tests.csv') if os.path.exists(f'{BASE}/results/s7_tests.csv') else pd.DataFrame()
        old = old[old['dataset'] != ds] if len(old) else old
        pd.concat([old, pd.DataFrame(tests)], ignore_index=True).to_csv(f'{BASE}/results/s7_tests.csv', index=False)
        print(f'  {(time.time() - t0) / 60:.1f} min')
    except Exception:
        traceback.print_exc(file=sys.stdout)

    # ---------------------------------------------------------- E5 recheck (same merge, Step 11)
    print('\n' + '=' * 100 + '\nE5 CERQUEIRA recheck: Step 11 merged E5 (times read once) with the primary files (read twice)\n'
          + '=' * 100)
    try:
        e5 = pd.read_csv(f'{BASE}/results/e5_predictions_{ds}.csv.gz')
        prim = load(ds)
        d = kmerge(prim, e5, ['pt_E5', 'lo_E5', 'hi_E5']).drop(columns='tk')
        print(f'  steps: E5 {len(e5)}, primary {len(prim)}, matched {len(d)} | coverage of E5 over all steps '
              f'{((d.remaining_s >= d.lo_E5) & (d.remaining_s <= d.hi_E5)).mean():.3f}')
        rows = []
        for c_i, ck in enumerate(['frac_0.3', 'frac_0.7']):
            cp = checkpoint_rows(d, ck)
            for q, (a, b_) in enumerate([('E5', 'M'), ('E5', 'B4'), ('E5', 'B1')]):        # order and seeds of Step 11
                r = paired_test(cp, a, b_, 'ae', np.random.default_rng([SEED, 15, ds_i, c_i, q]))
                rows.append(dict(dataset=ds, checkpoint=ck, comparison=f'{a} vs {b_}', **r))
                print(f"  {ck} {a} vs {b_}: mean difference {r['mean_diff']:+.2f} s (95% CI {r['mean_diff_lo']:+.2f} to "
                      f"{r['mean_diff_hi']:+.2f}) | {a} better in {r['subjects_a_better']}/{r['n_subjects']} | p = {r['p']:.4f}")
        pd.DataFrame(rows).to_csv(f'{BASE}/results/e5_tests_cerqueira_recheck.csv', index=False)
    except Exception:
        traceback.print_exc(file=sys.stdout)
    print('\nsaved: results/s7_predictions_cerqueira.csv.gz, s7_tests.csv, e5_tests_cerqueira_recheck.csv')
print(f'\nSaved full output to {BASE}/logs/step13b.txt')
