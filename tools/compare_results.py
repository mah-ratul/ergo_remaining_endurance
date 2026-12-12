# Compare two results folders (for example the original run and a clean re-run) file by file.
#
# Usage:  python compare_results.py ORIGINAL_RESULTS_DIR RERUN_RESULTS_DIR [--tol 1e-6] [--out report.csv]
#
# Every .csv and .csv.gz file present in either folder is compared: presence, number of rows, column names, text
# columns (exact match after sorting both tables the same way) and numeric columns (largest absolute and relative
# difference). A file passes when its shape and columns match, its text columns are identical and every numeric
# difference is within the tolerance (absolute OR relative). Part files (*.pkl) and figures are not compared.
# Exit code 0 when every file passes, 1 otherwise.

import os, sys, argparse
import numpy as np, pandas as pd


def tables(d):
    out = {}
    for root, _, files in os.walk(d):
        for f in files:
            if f.endswith(('.csv', '.csv.gz')):
                p = os.path.join(root, f)
                out[os.path.relpath(p, d)] = p
    return out


def compare(pa, pb, tol):
    a, b = pd.read_csv(pa), pd.read_csv(pb)
    r = dict(rows_original=len(a), rows_rerun=len(b), status='PASS', note='', max_abs=0.0, max_rel=0.0)
    if list(a.columns) != list(b.columns):
        r.update(status='FAIL', note=f'columns differ: only original {sorted(set(a.columns) - set(b.columns))}, '
                                     f'only rerun {sorted(set(b.columns) - set(a.columns))}')
        return r
    if len(a) != len(b):
        r.update(status='FAIL', note='row counts differ')
        return r
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
    txt = [c for c in a.columns if c not in num]
    if txt:                                         # sort both the same way so that row order does not matter
        a = a.sort_values(txt + num, kind='mergesort').reset_index(drop=True)
        b = b.sort_values(txt + num, kind='mergesort').reset_index(drop=True)
        same = lambda x, y: (x.astype(object).where(x.notna(), '<missing>').astype(str).to_numpy()
                             == y.astype(object).where(y.notna(), '<missing>').astype(str).to_numpy()).all()
        bad = [c for c in txt if not same(a[c], b[c])]
        if bad:
            r.update(status='FAIL', note=f'text columns differ: {bad[:5]}')
            return r
    worst = ''
    for c in num:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        nan_a, nan_b = np.isnan(x), np.isnan(y)
        if (nan_a != nan_b).any():
            r.update(status='FAIL', note=f'missing values differ in column {c}')
            return r
        inf = np.isinf(x) | np.isinf(y)
        if (x[inf] != y[inf]).any():
            r.update(status='FAIL', note=f'infinite values differ in column {c}')
            return r
        ok = ~(nan_a | inf)
        if not ok.any():
            continue
        d = np.abs(x[ok] - y[ok])
        rel = d / np.maximum(np.abs(x[ok]), 1e-12)
        if d.max() > r['max_abs']:
            r['max_abs'], worst = float(d.max()), c
        r['max_rel'] = max(r['max_rel'], float(rel.max()))
        if ((d > tol) & (rel > tol)).any():
            r['status'] = 'FAIL'
            r['note'] = f'numeric difference above tolerance in column {c}'
    if r['status'] == 'PASS' and worst:
        r['note'] = f'largest absolute difference in column {worst}'
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('original'); ap.add_argument('rerun')
    ap.add_argument('--tol', type=float, default=1e-6)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    ta, tb = tables(a.original), tables(a.rerun)
    rows = []
    for f in sorted(set(ta) | set(tb)):
        if f not in ta:
            rows.append(dict(file=f, status='FAIL', note='only in rerun'))
        elif f not in tb:
            rows.append(dict(file=f, status='FAIL', note='only in original'))
        else:
            try:
                rows.append(dict(file=f, **compare(ta[f], tb[f], a.tol)))
            except Exception as e:
                rows.append(dict(file=f, status='FAIL', note=f'could not compare: {e}'))
    rep = pd.DataFrame(rows)
    with pd.option_context('display.width', 250, 'display.max_rows', 1000, 'display.max_colwidth', 90):
        print(rep.to_string(index=False))
    n_fail = int((rep['status'] != 'PASS').sum())
    print(f'\n{len(rep)} files compared, {len(rep) - n_fail} passed, {n_fail} failed (tolerance {a.tol:g}, '
          f'absolute or relative)')
    if a.out:
        rep.to_csv(a.out, index=False)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == '__main__':
    main()
