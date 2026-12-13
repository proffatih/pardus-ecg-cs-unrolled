"""
run_jbhi.py — the three secondary experiments, re-run under the MAIN protocol.

In the letter version these experiments (cross-database test, ablation,
quantisation) were run on fold 0 only, with one seed, a fixed 20-epoch budget
and a different window cap, so their MIT-BIH numbers could not match the main
table.  Here every one of them uses the protocol of `run_cv3.py`:

  * record-wise 5-fold split from `cs_common2.folds()`;
  * per fold, the same 30 000-window training subsample, the same 2 000-window
    validation split for lambda tuning, early stopping (patience 12,
    at most 120 epochs) inside the remaining windows;
  * every decoder scored on the same windows of every test record.

Tasks
  crossdb   models of the main table (5 folds x 3 CR x 3 seeds, no retraining)
            and the classical decoders (per fold) applied to 40 PTB patients.
  ablation  ISTA-Net+ depth (1, 2, 4, 8, 12 stages), frozen proximal operator,
            frozen threshold; 5 folds x 3 CR, seed 0.  The 8-stage model is
            the main-table model itself.
  quant     3 sensing matrices x 6 word lengths x 3 CR x 5 folds, seed 0;
            FISTA, BSBL, ISTA-Net+ and the dilated unrolled decoder.  Decoders
            are trained on unquantised measurements; measurements are
            quantised at the node at test time (one decoder for every word
            length).  Scored on a common 250-window subset of each record.

Outputs (RUN_OUT, outside git): jbhi_crossdb.csv, jbhi_ablation.csv,
jbhi_quant.csv
"""
import os
import csv
import time
import argparse
import numpy as np
import torch

from cs_common2 import (N, CRS, folds, m_for_cr, make_phi, quantize, summarize,
                        bit_rate, phi_node_cost)
import classical2 as C
import protocol_jbhi as P
import learned2 as L
from run_crossdb import ptb_windows
import run_crossdb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WIN = os.path.join(ROOT, "data", "windows")
RES = os.environ.get("RUN_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))
MOD = os.environ.get("RUN_MODELS", os.path.join(ROOT, "models"))
os.makedirs(RES, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BITS = [None, 12, 10, 8, 6, 4]
PHIS = ["gaussian", "bernoulli", "sparse_binary"]
EVAL_CAP = 1000


def subsample(X, cap, seed=0):
    if len(X) <= cap:
        return X
    idx = np.random.default_rng(seed).choice(len(X), cap, replace=False)
    idx.sort()
    return X[idx]


def fold_data(fi, seed=0):
    """Identical to run_cv3.py: 30k training subsample, first 2k = validation."""
    tr, te = folds()[fi]
    Xtr = np.concatenate([np.load(os.path.join(WIN, f"{r}.npy")) for r in tr])
    rng = np.random.default_rng(seed)
    if len(Xtr) > 30000:
        Xtr = Xtr[rng.choice(len(Xtr), 30000, replace=False)]
    Xtr = Xtr.astype(np.float32)
    n_val = min(2000, len(Xtr) // 10)
    return tr, te, Xtr[:n_val], Xtr[n_val:]


def make_net(name, Phi, m, stages=8):
    if name == "istanet":
        return L.ISTANetPlus(Phi, n_stages=stages, n_feat=32)
    if name == "dilated":
        return L.DilatedUnrolled(Phi, n_stages=6, n_feat=32)
    return L.HuaNet(Phi=Phi, n=N, m=m, sensing="fixed")


def get_net(name, tag, Phi, m, Xfit, seed, train=True, stages=8, freeze=None,
            log=None):
    path = os.path.join(MOD, tag + ".pt")
    net = make_net(name, Phi, m, stages)
    if freeze == "prox":
        for b in net.blocks:
            for p in list(b.F.parameters()) + list(b.G.parameters()):
                p.requires_grad_(False)
    elif freeze == "thr":
        for b in net.blocks:
            b.thr.requires_grad_(False)
    if os.path.exists(path):
        net.load_state_dict(torch.load(path, map_location=DEV))
        return net.to(DEV).eval(), "loaded", None
    if not train:
        raise FileNotFoundError(path)
    t0 = time.time()
    net, _ = L.train_model(net, Xfit, Phi, dev=DEV, seed=seed, patience=12,
                           max_epochs=120)
    torch.save(net.state_dict(), path)
    msg = (f"trained {tag}: {time.time()-t0:.0f}s ({net.epochs_run} ep, "
           f"best@{net.best_epoch})")
    if log:
        print("    " + msg, flush=True)
    return net, "trained", net.epochs_run


def writer(fname, header):
    p = os.path.join(RES, fname)
    f = open(p, "a", newline="")
    w = csv.writer(f)
    if f.tell() == 0:
        w.writerow(header)
        f.flush()
    return f, w


def done_keys(fname, cols):
    p = os.path.join(RES, fname)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return set()
    import pandas as pd
    d = pd.read_csv(p, dtype=str)
    return set(map(tuple, d[cols].values.tolist()))


# ------------------------------------------------------------------ crossdb
def tuned(fi, cr):
    """Hyper-parameters selected on fold fi's validation split (rerun_classical)."""
    import pandas as pd
    t = pd.read_csv(os.path.join(RES, "jbhi_tuning.csv"))
    t = t[(t.fold == fi) & (np.isclose(t.cr, cr))]
    return {m: g.loc[g.val_PRDN.idxmin(), "selected"] for m, g in t.groupby("method")}


def task_crossdb():
    run_crossdb.PTB = os.path.join(ROOT, "data", "ptbdb_jbhi")
    ptb = ptb_windows(max_rec=1000)
    ptb = {k: subsample(v, EVAL_CAP, 0) for k, v in ptb.items()}
    print(f"PTB: {len(ptb)} records, {sum(len(v) for v in ptb.values())} windows",
          flush=True)
    f, w = writer("jbhi_crossdb.csv", ["fold", "cr", "seed", "method", "record",
                                       "PRDN", "PRD_raw", "SNR", "n_win"])
    done = done_keys("jbhi_crossdb.csv", ["fold", "cr", "seed", "method"])
    W = C.wavelet_matrix()
    for fi in range(5):
        tr, te, Xval, Xfit = fold_data(fi, 0)
        D_ksvd = None
        for cr in CRS:
            m = m_for_cr(cr)
            k = max(1, int(0.5 * m)) if cr < 0.75 else max(1, int(0.3 * m))
            # learned decoders: all three seeds, main-table models
            for seed in (0, 1, 2):
                Phi = make_phi(m, seed=seed, kind="gaussian")
                for name in ("istanet", "hua", "dilated"):
                    key = (str(fi), str(cr), str(seed), name)
                    if key in done:
                        continue
                    tag = f"{name}_f{fi}_cr{int(cr*100)}_s{seed}_gaussian"
                    net, _, _ = get_net(name, tag, Phi, m, None, seed, train=False)
                    for rec, X in ptb.items():
                        s = summarize(X, L.reconstruct(net, X, Phi, dev=DEV))
                        w.writerow([fi, cr, seed, name, rec, f"{s['PRDN']:.4f}",
                                    f"{s['PRD_raw']:.4f}", f"{s['SNR']:.4f}",
                                    s["n_win"]])
                    f.flush()
                    del net
                    torch.cuda.empty_cache()
            # classical decoders: seed 0 matrix and the hyper-parameters that
            # rerun_classical.py selected on this fold's validation split
            Phi = make_phi(m, seed=0, kind="gaussian")
            par = tuned(fi, cr)
            for name in ("fista", "omp", "ksvd_omp", "bsbl"):
                key = (str(fi), str(cr), "0", name)
                if key in done:
                    continue
                if name == "ksvd_omp" and D_ksvd is None:
                    D_ksvd = C.ksvd_fit(Xfit, n_atoms=256, sparsity=16, seed=0)
                for rec, X in ptb.items():
                    Y = X.astype(np.float64) @ Phi.T
                    if name == "fista":
                        Xh = P.fista(Y, Phi, W, par["fista"])
                    elif name == "omp":
                        Xh = P.omp(Y, Phi, W, int(par["omp"]))
                    elif name == "ksvd_omp":
                        Xh = P.omp(Y, Phi, D_ksvd, int(par["ksvd_omp"]))
                    else:
                        Xh = C.bsbl_bo(Y, Phi, block_size=16, max_iter=80)
                    s = summarize(X, Xh)
                    w.writerow([fi, cr, 0, name, rec, f"{s['PRDN']:.4f}",
                                f"{s['PRD_raw']:.4f}", f"{s['SNR']:.4f}",
                                s["n_win"]])
                f.flush()
                print(f"  crossdb fold {fi} CR={cr} {name} done", flush=True)
    f.close()


# ----------------------------------------------------------------- ablation
VARIANTS = [("stages1", 1, None), ("stages2", 2, None), ("stages4", 4, None),
            ("stages8", 8, None), ("stages12", 12, None),
            ("noprox", 8, "prox"), ("fixthr", 8, "thr")]


ABL_CRS = (0.75,)   # the ratio at which ISTA-Net+ and BSBL tie (main result)


def task_ablation():
    f, w = writer("jbhi_ablation.csv", ["fold", "cr", "variant", "stages", "params",
                                        "epochs", "record", "PRDN", "SNR", "n_win"])
    done = done_keys("jbhi_ablation.csv", ["fold", "cr", "variant"])
    for fi in range(5):
        tr, te, Xval, Xfit = fold_data(fi, 0)
        for cr in ABL_CRS:
            m = m_for_cr(cr)
            Phi = make_phi(m, seed=0, kind="gaussian")
            for var, ns, frz in VARIANTS:
                if (str(fi), str(cr), var) in done:
                    continue
                if var == "stages8":           # the main-table model itself
                    tag = f"istanet_f{fi}_cr{int(cr*100)}_s0_gaussian"
                else:
                    tag = f"abl-{var}_f{fi}_cr{int(cr*100)}_s0_gaussian"
                net, how, ep = get_net("istanet", tag, Phi, m, Xfit, 0,
                                       stages=ns, freeze=frz, log=True)
                npar = L.count_params(net)
                for rec in te:
                    X = subsample(np.load(os.path.join(WIN, f"{rec}.npy")),
                                  EVAL_CAP, 0)
                    s = summarize(X, L.reconstruct(net, X, Phi, dev=DEV))
                    w.writerow([fi, cr, var, ns, npar, ep if ep else "",
                                rec, f"{s['PRDN']:.4f}", f"{s['SNR']:.4f}",
                                s["n_win"]])
                f.flush()
                print(f"  ablation fold {fi} CR={cr} {var} ({how})", flush=True)
                del net
                torch.cuda.empty_cache()
    f.close()


# -------------------------------------------------------------------- quant
def task_quant():
    f, w = writer("jbhi_quant.csv", ["fold", "cr", "m", "phi", "bits", "method",
                                     "record", "PRDN", "SNR", "n_win",
                                     "bit_rate_bps", "node_mults", "node_adds",
                                     "lam"])
    done = done_keys("jbhi_quant.csv", ["fold", "cr", "phi", "bits", "method"])
    W = C.wavelet_matrix()
    for fi in range(5):
        tr, te, Xval, Xfit = fold_data(fi, 0)
        Xte = {r: subsample(subsample(np.load(os.path.join(WIN, f"{r}.npy")),
                                      EVAL_CAP, 0), 250, 1) for r in te}
        for cr in CRS:
            m = m_for_cr(cr)
            for phi in PHIS:
                Phi = make_phi(m, seed=0, kind=phi)
                nets = {}
                for name in ("istanet", "dilated"):
                    tag = f"{name}_f{fi}_cr{int(cr*100)}_s0_{phi}"
                    nets[name], _, _ = get_net(name, tag, Phi, m, Xfit, 0, log=True)
                mults, adds = phi_node_cost(phi, m)
                for bits in BITS:
                    bl = "none" if bits is None else str(bits)
                    br = bit_rate(m, bits)
                    lam = None
                    for meth in ("bsbl", "istanet", "dilated"):
                        if (str(fi), str(cr), phi, bl, meth) in done:
                            continue
                        if meth == "fista":
                            Yv = quantize(Xval @ Phi.T, bits)
                            lam, _ = C.tune_lambda(Yv, Xval, Phi, W, C.fista_l1)
                        for rec, X in Xte.items():
                            Y = quantize(X @ Phi.T, bits)
                            if meth == "fista":
                                Xh = C.fista_l1(Y, Phi, W, lam=lam)
                            elif meth == "bsbl":
                                Xh = C.bsbl_bo(Y, Phi, block_size=16, max_iter=80)
                            else:
                                Xh = L.reconstruct(nets[meth], X, Phi, dev=DEV,
                                                   quant_bits=bits)
                            s = summarize(X, Xh)
                            w.writerow([fi, cr, m, phi, bl, meth, rec,
                                        f"{s['PRDN']:.4f}", f"{s['SNR']:.4f}",
                                        s["n_win"], f"{br:.1f}", mults, adds,
                                        lam if meth == "fista" else ""])
                        f.flush()
                    print(f"  quant fold {fi} CR={cr} {phi} bits={bl} done",
                          flush=True)
                del nets
                torch.cuda.empty_cache()
    f.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["crossdb", "ablation", "quant"])
    a = ap.parse_args()
    t0 = time.time()
    {"crossdb": task_crossdb, "ablation": task_ablation, "quant": task_quant}[a.task]()
    print(f"TOTAL {time.time()-t0:.0f}s", flush=True)
