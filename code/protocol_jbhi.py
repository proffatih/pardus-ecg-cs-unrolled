"""
protocol_jbhi.py — tuning protocol of the classical decoders (JBHI version).

Letter version: FISTA used 300 iterations and a lambda grid whose smallest point
(0.005) was selected at CR = 0.25, i.e. the optimum could lie below the grid;
OMP used a fixed sparsity heuristic (0.5 M, or 0.3 M at CR = 0.75).  Both are
baseline handicaps.  Here:

  FISTA  lambda grid extended downwards by a decade, 5000 iterations for both
         tuning and evaluation (convergence verified at 20 000, conv_check);
         a float64 GPU implementation of exactly the same iteration is used
         when a GPU is present (equality to the NumPy reference checked in
         `selftest()`).
  OMP    sparsity level tuned on the validation split from a grid, for the
         wavelet basis and for the learned dictionary separately; batched
         Gram-matrix OMP (scikit-learn orthogonal_mp, same algorithm as the
         per-window solver, equality checked in `selftest()`).
"""
import os
import numpy as np
from sklearn.linear_model import orthogonal_mp
from cs_common2 import prdn
import classical2 as C

LAM_GRID = [0.0002, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20]
FISTA_ITERS = 5000
K_FRAC = [1/16, 1/8, 1/6, 1/4, 1/3, 1/2, 2/3, 3/4, 5/6]   # of M
N_VAL_OMP = 1000

try:
    import torch
    _DEV = "cuda" if torch.cuda.is_available() else None
except Exception:                                            # pragma: no cover
    torch, _DEV = None, None


def fista(Y, Phi, D, lam, n_iter=FISTA_ITERS):
    """min_s 0.5||Phi D s - y||^2 + lam||s||_1, FISTA (Beck & Teboulle 2009)."""
    if _DEV is None or os.environ.get("FISTA_GPU", "1") != "1":
        return C.fista_l1(Y, Phi, D, lam=lam, n_iter=n_iter)
    A = np.asarray(Phi, np.float64) @ np.asarray(D, np.float64)
    L = np.linalg.norm(A, 2) ** 2
    step = 1.0 / L
    At = torch.tensor(A, dtype=torch.float64, device=_DEV)
    Yt = torch.tensor(np.asarray(Y, np.float64), dtype=torch.float64, device=_DEV)
    S = torch.zeros((Yt.shape[0], At.shape[1]), dtype=torch.float64, device=_DEV)
    Z = S.clone()
    t = 1.0
    thr = lam * step
    for _ in range(n_iter):
        G = Z - step * ((Z @ At.T - Yt) @ At)
        S_new = torch.sign(G) * torch.clamp(G.abs() - thr, min=0.0)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        Z = S_new + ((t - 1.0) / t_new) * (S_new - S)
        S, t = S_new, t_new
    return (S @ torch.tensor(np.asarray(D, np.float64).T, dtype=torch.float64,
                             device=_DEV)).cpu().numpy()


def tune_fista(Yval, Xval, Phi, D, grid=LAM_GRID, n_iter=FISTA_ITERS):
    table = []
    for lam in grid:
        v = float(np.mean(prdn(Xval, fista(Yval, Phi, D, lam, n_iter))))
        table.append((lam, v))
    return min(table, key=lambda r: r[1])[0], table


def omp(Y, Phi, D, k):
    A = np.asarray(Phi, np.float64) @ np.asarray(D, np.float64)
    k = int(min(k, A.shape[0] - 1))
    S = orthogonal_mp(A, np.asarray(Y, np.float64).T, n_nonzero_coefs=k,
                      precompute=True)
    S = S.reshape(A.shape[1], -1)
    return (np.asarray(D, np.float64) @ S).T


def tune_omp(Yval, Xval, Phi, D, frac=K_FRAC):
    Yv, Xv = Yval[:N_VAL_OMP], Xval[:N_VAL_OMP]
    M = Phi.shape[0]
    table = []
    for k in sorted({max(1, int(round(f * M))) for f in frac}):
        table.append((k, float(np.mean(prdn(Xv, omp(Yv, Phi, D, k))))))
    return min(table, key=lambda r: r[1])[0], table


def selftest():
    from cs_common2 import make_phi
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 256)).cumsum(1) / 10
    Phi = make_phi(128, seed=0)
    W = C.wavelet_matrix()
    Y = X @ Phi.T
    a = C.fista_l1(Y, Phi, W, lam=0.01, n_iter=400)
    b = fista(Y, Phi, W, 0.01, n_iter=400)
    c = C.omp_dict(Y[:10], Phi, W, n_nonzero=24)
    d = omp(Y[:10], Phi, W, 24)
    return float(np.max(np.abs(a - b))), float(np.max(np.abs(c - d)))


if __name__ == "__main__":
    print("max |FISTA_gpu - FISTA_numpy| = %.3g ; max |OMP_batch - OMP_loop| = %.3g"
          % selftest())
