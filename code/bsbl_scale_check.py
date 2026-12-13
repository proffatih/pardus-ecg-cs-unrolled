"""bsbl_scale_check.py -- sensitivity of BSBL-EM to the amplitude normalisation
of classical2.bsbl_bo: PRD on the first 600 fold-0 validation windows for the
target RMS amplitudes 10, 30, 100 (benchmark) and 1000, and without
normalisation.  Output: results/bsbl_scale_check.csv"""
import os, csv
import numpy as np
from cs_common2 import CRS, m_for_cr, make_phi, summarize
import classical2 as C
from run_jbhi import fold_data, ROOT

tr, te, Xval, Xfit = fold_data(0, 0)
X = Xval[:600].astype(np.float64)
rows = []
for cr in CRS:
    Phi = make_phi(m_for_cr(cr), seed=0)
    Y = X @ Phi.T
    for t in (None, 10.0, 30.0, 100.0, 1000.0):
        p = summarize(X, C.bsbl_bo(Y, Phi, block_size=16, max_iter=80, scale_rms=t))["PRDN"]
        rows.append([cr, "none" if t is None else t, f"{p:.4f}"])
        print(rows[-1], flush=True)
with open(os.path.join(ROOT, "results", "bsbl_scale_check.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cr", "scale_rms", "val_PRDN"]); w.writerows(rows)
