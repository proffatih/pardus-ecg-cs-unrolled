"""
rerun_bsbl.py -- main-table rows and clinical readouts of BSBL-EM with the
amplitude normalisation of classical2.bsbl_bo (scale_rms=100), on exactly the
windows, folds and sensing matrix of rerun_classical.py (seed-0 Gaussian Phi,
1 000 evaluation windows per record, the same 120-s stretch for the clinical
readouts).  BSBL has no hyper-parameter selected on validation data, so the
result does not depend on the fold; it is written per fold for uniformity.

Outputs (RUN_OUT): jbhi_cv_bsbl.csv, jbhi_qrs_bsbl.csv, jbhi_morph_bsbl.csv
"""
import os
import csv
import time
import numpy as np

from cs_common2 import CRS, m_for_cr, make_phi, summarize
import classical2 as C
import qrs_eval as Q
from morph_eval import beat_features
from run_jbhi import fold_data, subsample, WIN, RES


def recon(Y, Phi):
    return C.bsbl_bo(Y, Phi, block_size=16, max_iter=80)


def main():
    def opener(name, header):
        f = open(os.path.join(RES, name), "w", newline="")
        w = csv.writer(f)
        w.writerow(header)
        return f, w
    fc, wc = opener("jbhi_cv_bsbl.csv",
                    ["fold", "cr", "m", "phi", "bits", "seed", "method", "record",
                     "scope", "PRDN", "PRDN_std", "PRD_raw", "SNR", "RMSE",
                     "n_win", "sec"])
    fq, wq = opener("jbhi_qrs_bsbl.csv",
                    ["fold", "cr", "seed", "method", "record", "n_beats",
                     "se_orig", "ppv_orig", "f1_orig", "se_rec", "ppv_rec",
                     "f1_rec", "f1_drop"])
    fm, wm = opener("jbhi_morph_bsbl.csv",
                    ["fold", "cr", "method", "record", "n_beats", "st_mae",
                     "st_frac_gt_0p1", "ramp_mape", "qrs_width_mae_ms"])
    t0 = time.time()
    for fi in range(5):
        tr, te, Xval, Xfit = fold_data(fi, 0)
        for cr in CRS:
            m = m_for_cr(cr)
            Phi = make_phi(m, seed=0, kind="gaussian")
            for rec in te:
                X = subsample(np.load(os.path.join(WIN, f"{rec}.npy")), 1000, 0)
                Y = X.astype(np.float64) @ Phi.T
                ts = time.time()
                s = summarize(X, recon(Y, Phi))
                wc.writerow([fi, cr, m, "gaussian", "none", 0, "bsbl", rec,
                             "common", f"{s['PRDN']:.4f}", f"{s['PRDN_std']:.4f}",
                             f"{s['PRD_raw']:.4f}", f"{s['SNR']:.4f}",
                             f"{s['RMSE']:.6f}", s["n_win"], f"{time.time()-ts:.2f}"])
                fc.flush()
                seg, ref, fs = Q.load_segment(rec, seconds=120.0)
                if seg is None or len(ref) <= 5:
                    continue
                Xh = recon(seg.astype(np.float64) @ Phi.T, Phi)
                sc = Q.score(seg, Xh, ref, fs)
                wq.writerow([fi, cr, 0, "bsbl", rec, sc["n_beats"]] +
                            [f"{sc[k]:.4f}" for k in ("se_orig", "ppv_orig",
                             "f1_orig", "se_rec", "ppv_rec", "f1_rec", "f1_drop")])
                st0, ra0, wd0 = beat_features(np.concatenate(seg), ref)
                st1, ra1, wd1 = beat_features(np.concatenate(Xh), ref)
                k = min(len(st0), len(st1))
                wm.writerow([fi, cr, "bsbl", rec, k,
                             f"{np.mean(np.abs(st0[:k]-st1[:k])):.5f}",
                             f"{np.mean(np.abs(st0[:k]-st1[:k]) > 0.1):.4f}",
                             f"{np.mean(np.abs(ra0[:k]-ra1[:k])/(np.abs(ra0[:k])+1e-9))*100:.3f}",
                             f"{np.mean(np.abs(wd0[:k]-wd1[:k])):.3f}"])
                fq.flush(); fm.flush()
            print(f"fold {fi} CR={cr} done ({time.time()-t0:.0f}s)", flush=True)
    for f in (fc, fq, fm):
        f.close()
    print(f"TOTAL {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
