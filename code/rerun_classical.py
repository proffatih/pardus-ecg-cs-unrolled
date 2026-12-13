"""
rerun_classical.py — main-table rows of FISTA, OMP and dictionary+OMP under the
JBHI tuning protocol (protocol_jbhi.py), on exactly the windows of the main run.

Everything else is identical to run_cv3.py (seed 0): same folds, same 30 000
training windows and 2 000 validation windows, same dictionary fit, same
Gaussian sensing matrix (seed 0), same 1 000 evaluation windows per record and
the same 120-s contiguous stretch for the two clinical readouts.

Outputs (RUN_OUT): jbhi_cv_classical.csv, jbhi_qrs_classical.csv,
jbhi_morph_classical.csv, jbhi_tuning.csv
"""
import os
import csv
import time
import numpy as np

from cs_common2 import CRS, folds, m_for_cr, make_phi, summarize
import classical2 as C
import protocol_jbhi as P
import qrs_eval as Q
from morph_eval import beat_features
from run_jbhi import fold_data, subsample, WIN, RES

METHODS = ["fista", "omp", "ksvd_omp"]


def recon(meth, Y, Phi, W, D, par):
    if meth == "fista":
        return P.fista(Y, Phi, W, par["fista"])
    if meth == "omp":
        return P.omp(Y, Phi, W, par["omp"])
    return P.omp(Y, Phi, D, par["ksvd_omp"])


def main():
    def opener(name, header):
        f = open(os.path.join(RES, name), "w", newline="")
        w = csv.writer(f)
        w.writerow(header)
        return f, w
    fc, wc = opener("jbhi_cv_classical.csv",
                    ["fold", "cr", "m", "phi", "bits", "seed", "method", "record",
                     "scope", "PRDN", "PRDN_std", "PRD_raw", "SNR", "RMSE",
                     "n_win", "sec"])
    fq, wq = opener("jbhi_qrs_classical.csv",
                    ["fold", "cr", "seed", "method", "record", "n_beats",
                     "se_orig", "ppv_orig", "f1_orig", "se_rec", "ppv_rec",
                     "f1_rec", "f1_drop"])
    fm, wm = opener("jbhi_morph_classical.csv",
                    ["fold", "cr", "method", "record", "n_beats", "st_mae",
                     "st_frac_gt_0p1", "ramp_mape", "qrs_width_mae_ms"])
    ft, wt = opener("jbhi_tuning.csv", ["fold", "cr", "method", "param",
                                        "selected", "val_PRDN"])
    W = C.wavelet_matrix()
    t0 = time.time()
    for fi in range(5):
        tr, te, Xval, Xfit = fold_data(fi, 0)
        Xval = Xval.astype(np.float64)
        D = C.ksvd_fit(Xfit, n_atoms=256, sparsity=16, seed=0)
        for cr in CRS:
            m = m_for_cr(cr)
            Phi = make_phi(m, seed=0, kind="gaussian")
            Yv = Xval @ Phi.T
            par = {}
            par["fista"], tab = P.tune_fista(Yv, Xval, Phi, W)
            for v, e in tab:
                wt.writerow([fi, cr, "fista", "lambda", v, f"{e:.4f}"])
            par["omp"], tab = P.tune_omp(Yv, Xval, Phi, W)
            for v, e in tab:
                wt.writerow([fi, cr, "omp", "k", v, f"{e:.4f}"])
            par["ksvd_omp"], tab = P.tune_omp(Yv, Xval, Phi, D)
            for v, e in tab:
                wt.writerow([fi, cr, "ksvd_omp", "k", v, f"{e:.4f}"])
            ft.flush()
            print(f"fold {fi} CR={cr}: {par}  ({time.time()-t0:.0f}s)", flush=True)
            for rec in te:
                X = subsample(np.load(os.path.join(WIN, f"{rec}.npy")), 1000, 0)
                Y = X.astype(np.float64) @ Phi.T
                for meth in METHODS:
                    ts = time.time()
                    Xh = recon(meth, Y, Phi, W, D, par)
                    s = summarize(X, Xh)
                    wc.writerow([fi, cr, m, "gaussian", "none", 0, meth, rec,
                                 "common", f"{s['PRDN']:.4f}", f"{s['PRDN_std']:.4f}",
                                 f"{s['PRD_raw']:.4f}", f"{s['SNR']:.4f}",
                                 f"{s['RMSE']:.6f}", s["n_win"],
                                 f"{time.time()-ts:.2f}"])
                fc.flush()
                seg, ref, fs = Q.load_segment(rec, seconds=120.0)
                if seg is None or len(ref) <= 5:
                    continue
                Ys = seg.astype(np.float64) @ Phi.T
                x0 = np.concatenate(seg)
                st0, ra0, wd0 = beat_features(x0, ref)
                for meth in METHODS:
                    Xh = recon(meth, Ys, Phi, W, D, par)
                    sc = Q.score(seg, Xh, ref, fs)
                    wq.writerow([fi, cr, 0, meth, rec, sc["n_beats"]] +
                                [f"{sc[k]:.4f}" for k in ("se_orig", "ppv_orig",
                                 "f1_orig", "se_rec", "ppv_rec", "f1_rec",
                                 "f1_drop")])
                    xr = np.concatenate(Xh)
                    st1, ra1, wd1 = beat_features(xr, ref)
                    k = min(len(st0), len(st1))
                    wm.writerow([fi, cr, meth, rec, k,
                                 f"{np.mean(np.abs(st0[:k]-st1[:k])):.5f}",
                                 f"{np.mean(np.abs(st0[:k]-st1[:k]) > 0.1):.4f}",
                                 f"{np.mean(np.abs(ra0[:k]-ra1[:k])/(np.abs(ra0[:k])+1e-9))*100:.3f}",
                                 f"{np.mean(np.abs(wd0[:k]-wd1[:k])):.3f}"])
                fq.flush(); fm.flush()
            print(f"  fold {fi} CR={cr} records done ({time.time()-t0:.0f}s)",
                  flush=True)
    for f in (fc, fq, fm, ft):
        f.close()
    print(f"TOTAL {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
