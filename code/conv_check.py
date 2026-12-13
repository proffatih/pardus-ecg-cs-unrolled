"""
conv_check.py — convergence of the iterative classical decoders at the budgets
used in the benchmark (two-budget agreement).

For each CR, on 400 test windows of fold 0, with lambda tuned exactly as in the
main run (fold-0 validation split):
  * FISTA at 300 (benchmark) vs 3000 iterations;
  * ISTA with the same lambda at 300, 3000 and 20000 iterations — ISTA
    minimises the same objective as FISTA, so at convergence the two coincide;
  * BSBL at 80 (benchmark) vs 200 iterations (200 windows).
Output: results/convergence.csv
"""
import os, csv
import numpy as np
from cs_common2 import CRS, m_for_cr, make_phi, summarize
import classical2 as C
from run_jbhi import fold_data, subsample, WIN, ROOT

tr, te, Xval, Xfit = fold_data(0, 0)
X = np.concatenate([subsample(np.load(os.path.join(WIN, f"{r}.npy")), 1000, 0)
                    for r in te])
X = X[np.random.default_rng(0).choice(len(X), 400, replace=False)].astype(np.float64)
W = C.wavelet_matrix()
rows = []
for cr in CRS:
    m = m_for_cr(cr)
    Phi = make_phi(m, seed=0)
    Y = X @ Phi.T
    lam, _ = C.tune_lambda(Xval @ Phi.T, Xval, Phi, W, C.fista_l1)
    for it in (300, 3000):
        rows.append([cr, "fista", lam, it, summarize(X, C.fista_l1(Y, Phi, W, lam=lam, n_iter=it))["PRDN"]])
    for it in (300, 3000, 20000):
        rows.append([cr, "ista", lam, it, summarize(X, C.ista_l1(Y, Phi, W, lam=lam, n_iter=it))["PRDN"]])
    for it in (80, 200):
        rows.append([cr, "bsbl", "", it, summarize(X[:200], C.bsbl_bo(Y[:200], Phi, block_size=16, max_iter=it))["PRDN"]])
    for r in rows[-7:]:
        print(r, flush=True)
with open(os.path.join(ROOT, "results", "convergence.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cr", "method", "lam", "iters", "PRDN"]); w.writerows(rows)
