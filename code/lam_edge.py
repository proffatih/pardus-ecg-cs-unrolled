"""lam_edge.py — is the lambda grid wide enough?  At CR = 0.25 the selected
value (0.005) is the smallest grid point; extend the grid downwards on the same
fold-0 validation split, at 300 and 3000 iterations.  Output: results/lambda_edge.csv"""
import os, csv, numpy as np
from cs_common2 import m_for_cr, make_phi, prdn
import classical2 as C
from run_jbhi import fold_data, ROOT
tr, te, Xval, Xfit = fold_data(0, 0)
Xv = Xval.astype(np.float64)
W = C.wavelet_matrix(); rows = []
for cr in (0.25, 0.5):
    m = m_for_cr(cr); Phi = make_phi(m, seed=0); Y = Xv @ Phi.T
    for lam in (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02):
        for it in (300, 3000):
            v = float(np.mean(prdn(Xv, C.fista_l1(Y, Phi, W, lam=lam, n_iter=it))))
            rows.append([cr, lam, it, v]); print(cr, lam, it, round(v, 3), flush=True)
with open(os.path.join(ROOT, "results", "lambda_edge.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cr", "lam", "iters", "PRDN_val"]); w.writerows(rows)
