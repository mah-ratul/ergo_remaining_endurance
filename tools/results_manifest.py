# Write a manifest of every file in a results folder: path, size, md5, and for tables the number of rows and columns.
#
# Usage:  python results_manifest.py RESULTS_DIR OUTPUT_CSV
#
# Run it once on the original results (Drive/fatigue_data/results) and keep the output in results_reference/, so that
# anyone can check that the archived results are the ones the paper reports. Byte-identical files are not expected
# after a re-run (compressed files store a time stamp); use compare_results.py to compare values.

import os, sys, hashlib
import pandas as pd


def md5(path, chunk=2**20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def main(d, out):
    rows = []
    for root, _, files in os.walk(d):
        for f in sorted(files):
            p = os.path.join(root, f)
            r = dict(file=os.path.relpath(p, d), bytes=os.path.getsize(p), md5=md5(p), rows=None, columns=None)
            if f.endswith(('.csv', '.csv.gz')):
                try:
                    t = pd.read_csv(p)
                    r['rows'], r['columns'] = len(t), t.shape[1]
                except Exception:
                    pass
            rows.append(r)
    m = pd.DataFrame(rows).sort_values('file')
    m.to_csv(out, index=False)
    print(f'{len(m)} files listed in {out}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python results_manifest.py RESULTS_DIR OUTPUT_CSV')
    main(sys.argv[1], sys.argv[2])
