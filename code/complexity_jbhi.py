"""
complexity_jbhi.py — receiver-side cost of each decoder, counted exactly.

MACs are counted with forward hooks on every Conv1d / Linear / LSTM layer plus
the explicit operator products of the unrolled stages (Phi x and Phi^T r,
M*N MACs each); parameters are counted from the models of the main table
(fold 0, seed 0).  Latency is the GPU time per window for a batch of 1000
windows (float32, after warm-up).  Classical decoders are timed on the same
1000 windows with the implementations and hyper-parameters of the benchmark
(fold 0): FISTA float64 on the GPU, 5000 iterations; OMP and dictionary+OMP
with scikit-learn on the CPU; BSBL-EM batched on the GPU.  FISTA MACs are
counted analytically: 2MN per iteration plus N^2 for the synthesis.
Output: results/complexity_jbhi.csv
"""
import os, csv, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from cs_common2 import CRS, m_for_cr, make_phi, N
import learned2 as L
import classical2 as C
import protocol_jbhi as P
from run_jbhi import get_net, ROOT, fold_data, subsample, WIN, tuned

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def count_macs(net, y, m, n_stages):
    macs = [0]
    def conv(mod, i, o):
        macs[0] += o.numel() // o.shape[0] * mod.in_channels // mod.groups * mod.kernel_size[0]
    def lin(mod, i, o):
        macs[0] += mod.in_features * mod.out_features
    def lstm(mod, i, o):
        T = i[0].shape[1]
        macs[0] += T * 4 * (mod.input_size * mod.hidden_size + mod.hidden_size ** 2)
    hs = []
    for mod in net.modules():
        if isinstance(mod, nn.Conv1d): hs.append(mod.register_forward_hook(conv))
        elif isinstance(mod, nn.Linear): hs.append(mod.register_forward_hook(lin))
        elif isinstance(mod, nn.LSTM): hs.append(mod.register_forward_hook(lstm))
    with torch.no_grad():
        net(y[:1])
    for h in hs: h.remove()
    return macs[0] + n_stages * 2 * m * N + (m * N if n_stages else 0)


rows = []
for cr in CRS:
    m = m_for_cr(cr); Phi = make_phi(m, seed=0)
    y = torch.randn(1000, m, device=DEV)
    for name, ns in (("istanet", 8), ("dilated", 6), ("hua", 0)):
        net, _, _ = get_net(name, f"{name}_f0_cr{int(cr*100)}_s0_gaussian", Phi, m, None, 0, train=False)
        net = net.to(DEV).eval()
        macs = count_macs(net, y, m, ns)
        with torch.no_grad():
            for _ in range(5): net(y)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(20): net(y)
            torch.cuda.synchronize()
        ms = (time.time() - t0) / 20 / 1000 * 1e3
        rows.append([cr, name, L.count_params(net), macs, f"{ms:.4f}", "gpu"])
    W = C.wavelet_matrix()
    if cr == CRS[0]:
        tr, te, Xval, Xfit = fold_data(0, 0)
        D = C.ksvd_fit(Xfit, n_atoms=256, sparsity=16, seed=0)
        Xt = subsample(np.load(os.path.join(WIN, f"{sorted(te)[0]}.npy")), 1000, 0).astype(np.float64)
    par = tuned(0, cr)
    Y = Xt @ Phi.T
    runs = {"fista": lambda: P.fista(Y, Phi, W, float(par["fista"])),
            "omp": lambda: P.omp(Y, Phi, W, int(par["omp"])),
            "ksvd_omp": lambda: P.omp(Y, Phi, D, int(par["ksvd_omp"])),
            "bsbl": lambda: C.bsbl_bo(Y, Phi, block_size=16, max_iter=80)}
    for name, fn in runs.items():
        fn()
        if DEV == "cuda": torch.cuda.synchronize()
        t0 = time.time(); fn()
        if DEV == "cuda": torch.cuda.synchronize()
        ms = (time.time() - t0) / len(Xt) * 1e3
        macs = P.FISTA_ITERS * 2 * m * N + N * N if name == "fista" else ""
        rows.append([cr, name, 0, macs, f"{ms:.4f}",
                     "cpu" if name in ("omp", "ksvd_omp") else "gpu"])
        print(cr, name, f"{ms:.3f} ms/window", flush=True)
with open(os.path.join(ROOT, "results", "complexity_jbhi.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cr", "method", "params", "macs", "ms_per_window", "device"]); w.writerows(rows)
for r in rows: print(r)
