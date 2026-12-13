"""conv_bsbl.py -- two-budget convergence check of BSBL-EM as benchmarked
(amplitude normalisation scale_rms=100): 80 (benchmark) vs 200 iterations on
the 200 fold-0 test windows of conv_check.py.  Replaces the BSBL rows of
results/convergence.csv."""
import os, csv
import numpy as np
import pandas as pd
from cs_common2 import CRS, m_for_cr, make_phi, summarize
import classical2 as C
from run_jbhi import fold_data, subsample, WIN, ROOT

tr, te, Xval, Xfit = fold_data(0, 0)
X = np.concatenate([subsample(np.load(os.path.join(WIN, f"{r}.npy")), 1000, 0)
                    for r in te])
X = X[np.random.default_rng(0).choice(len(X), 400, replace=False)].astype(np.float64)
rows = []
for cr in CRS:
    Phi = make_phi(m_for_cr(cr), seed=0)
    Y = X @ Phi.T
    for it in (80, 200):
        rows.append([cr, "bsbl", "", it, summarize(X[:200], C.bsbl_bo(
            Y[:200], Phi, block_size=16, max_iter=it))["PRDN"]])
        print(rows[-1], flush=True)
p = os.path.join(ROOT, "results", "convergence.csv")
old = pd.read_csv(p)
old = old[old.method != "bsbl"]
new = pd.DataFrame(rows, columns=["cr", "method", "lam", "iters", "PRDN"])
pd.concat([old, new], ignore_index=True).to_csv(p, index=False)
