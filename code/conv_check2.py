"""conv_check2.py — convergence of FISTA under the JBHI protocol: lambda selected
on the fold-0 validation split from the extended grid, 5000 iterations
(benchmark) against 20 000, on the same 400 test windows as conv_check.py.
Output: results/convergence_jbhi.csv"""
import os, csv, numpy as np
from cs_common2 import CRS, m_for_cr, make_phi, summarize
import classical2 as C, protocol_jbhi as P
from run_jbhi import fold_data, subsample, WIN, ROOT
tr, te, Xval, Xfit = fold_data(0, 0)
Xval = Xval.astype(np.float64)
X = np.concatenate([subsample(np.load(os.path.join(WIN, f"{r}.npy")), 1000, 0) for r in te])
X = X[np.random.default_rng(0).choice(len(X), 400, replace=False)].astype(np.float64)
W = C.wavelet_matrix(); rows = []
for cr in CRS:
    m = m_for_cr(cr); Phi = make_phi(m, seed=0)
    lam, _ = P.tune_fista(Xval @ Phi.T, Xval, Phi, W)
    for it in (5000, 20000):
        v = summarize(X, P.fista(X @ Phi.T, Phi, W, lam, it))["PRDN"]
        rows.append([cr, lam, it, v]); print(cr, lam, it, round(v, 4), flush=True)
with open(os.path.join(ROOT, "results", "convergence_jbhi.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cr", "lam", "iters", "PRDN"]); w.writerows(rows)
