"""
make_jbhi.py — every number, table and figure of the JBHI manuscript and its
supplement, generated from results/*.csv.

Inputs (all in results/):
  cv_final.csv     main benchmark (5 folds, 3 seeds for learned decoders,
                   1000 common windows per record and CR)
  cv3_qrs.csv      beat-detection endpoint (seed 0, all folds)
  morph.csv        morphology endpoint (seed 0, all folds)
  convergence.csv  two-budget convergence check of the iterative solvers
  jbhi_crossdb.csv / jbhi_ablation.csv / jbhi_quant.csv  (run_jbhi.py)
  ptb_selection.csv

Outputs: manuscript/numbers.tex, manuscript/tab_*.tex, manuscript/fig_*.pdf
The manuscript never hard-codes a result.  ISTA is not reported as a separate
decoder: it minimises the FISTA objective and converges to the same solution
(convergence.csv), and at the 300-iteration budget used in the letter version
it had not converged.
"""
import os
import re
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "manuscript")
os.makedirs(OUT, exist_ok=True)
for _c in (os.environ.get("PRO_STYLE_DIR"),
           os.path.join(ROOT, "..", "..", "_templates")):
    if _c and os.path.isdir(_c):
        sys.path.insert(0, _c)
try:
    from pro_style import apply as _pa, PALETTE
    _pa()
except Exception:                                            # pragma: no cover
    PALETTE = ["#2E5A87", "#C44E52", "#55A868", "#CC8963", "#8172B3",
               "#64B5CD", "#8C8C8C"]

CRS = [0.25, 0.5, 0.75]
TAG = {0.25: "A", 0.5: "B", 0.75: "C"}
CLASSICAL = ["fista", "omp", "ksvd_omp", "bsbl"]
LEARNED = ["hua", "dilated", "istanet"]
METHODS = CLASSICAL + LEARNED
MAC = {"fista": "Fista", "omp": "Omp", "ksvd_omp": "Ksvd", "bsbl": "Bsbl",
       "istanet": "Net", "hua": "Hua", "dilated": "Dil"}
NICE = {"fista": r"FISTA ($\ell_1$, wavelet)", "omp": "OMP (wavelet)",
        "ksvd_omp": "Learned dict. + OMP", "bsbl": "BSBL-EM",
        "istanet": r"ISTA-Net$^{+}$", "hua": r"Hua \emph{et al.} (re-impl.)",
        "dilated": r"Dilated unrolled (re-impl.)"}
SHORT = {"fista": "FISTA", "omp": "OMP", "ksvd_omp": "Dict.+OMP",
         "bsbl": "BSBL", "istanet": "ISTA-Net$^+$", "hua": "Hua et al.",
         "dilated": "Dilated unrolled"}
COL = {"fista": PALETTE[6], "omp": PALETTE[5], "ksvd_omp": PALETTE[3],
       "bsbl": PALETTE[1], "istanet": PALETTE[0], "hua": PALETTE[4],
       "dilated": PALETTE[2]}

M = []                                   # numbers.tex lines


def mac(name, val):
    """Write one macro.  Signed numbers and intervals ([-1.6,\\,+0.6]) are
    wrapped in \\ensuremath so that they print with a true minus sign in
    running text as well as inside math; a signed zero prints as 0.00."""
    v = str(val)
    v = re.sub(r"(?<![0-9.])[+-](0\.0+)(?![0-9])", r"\1", v)
    if re.match(r"^[+-]?[0-9.]+$", v) and v[0] in "+-" or v.startswith("["):
        v = f"\\ensuremath{{{v}}}"
    M.append(f"\\newcommand{{\\{name}}}{{{v}}}")


def f2(x):
    return f"{x:.2f}"


def pfmt(p, eq=True):
    """p-value for math mode: '=0.081' / '<10^{-12}' (eq=False drops '=')."""
    if p < 1e-3:
        e = int(np.floor(np.log10(max(p, 1e-300))))
        return f"<10^{{{e + 1}}}" if e < -3 else "<0.001"
    if p > 0.999:
        return ("=" if eq else "") + "1.00"
    return ("=" if eq else "") + f"{p:.3f}"


def holm(pvals):
    keys = sorted(pvals, key=lambda k: pvals[k])
    out, prev, n = {}, 0.0, len(keys)
    for i, k in enumerate(keys):
        prev = max(prev, min(1.0, (n - i) * pvals[k]))
        out[k] = prev
    return out


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    meds = np.median(d[rng.integers(0, len(d), size=(n, len(d)))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def wil(d):
    d = np.asarray(d)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d).pvalue)


# ================================================================= loaders
RETUNED = ["fista", "omp", "ksvd_omp"]
# LaTeX macro names cannot contain digits
ABLNAME = {"stages1": "One", "stages2": "Two", "stages4": "Four", "stages8": "Eight",
           "stages12": "Twelve", "noprox": "Noprox", "fixthr": "Fixthr"}
RERUN = RETUNED + ["bsbl"]      # rows replaced by rerun_classical.py / rerun_bsbl.py


def load_cv():
    """cv_final.csv with the FISTA / OMP / dictionary+OMP rows replaced by the
    re-tuned rows of rerun_classical.py and the BSBL rows by those of
    rerun_bsbl.py (amplitude-normalised BSBL; same windows, same folds)."""
    cv = pd.read_csv(os.path.join(RES, "cv_final.csv"))
    cv = cv[~cv.method.isin(RERUN + ["ista"])]
    out = pd.concat([cv] + [pd.read_csv(os.path.join(RES, f"jbhi_cv_{k}.csv"))
                            for k in ("classical", "bsbl")], ignore_index=True)
    # cv_final.csv holds the fold-0 rows of seeds 1 and 2 twice (identical
    # values, appended by two runs); keep one so that every seed has weight 1
    key = ["fold", "cr", "phi", "bits", "seed", "method", "record"]
    out["bits"] = out["bits"].astype(str)
    return out.drop_duplicates(subset=key, keep="last")


def load_clin():
    q = pd.read_csv(os.path.join(RES, "cv3_qrs.csv")).drop_duplicates(
        subset=["fold", "cr", "seed", "method", "record"], keep="last")
    q = pd.concat([q[~q.method.isin(RERUN + ["ista"])]] +
                  [pd.read_csv(os.path.join(RES, f"jbhi_qrs_{k}.csv"))
                   for k in ("classical", "bsbl")], ignore_index=True)
    mo = pd.read_csv(os.path.join(RES, "morph.csv"))
    mo = pd.concat([mo[~mo.method.isin(RERUN + ["ista"])]] +
                   [pd.read_csv(os.path.join(RES, f"jbhi_morph_{k}.csv"))
                    for k in ("classical", "bsbl")], ignore_index=True)
    mo = mo.drop_duplicates(subset=["fold", "cr", "method", "record"], keep="last")
    return q, mo


# ============================================================ BSBL scaling
def bsbl_scale():
    """Supplementary S1: BSBL-EM validation PRD with and without the amplitude
    normalisation, and its spread over target amplitudes 10 ... 1000."""
    p = os.path.join(RES, "bsbl_scale_check.csv")
    if not os.path.exists(p):
        print("  bsbl_scale: missing"); return
    b = pd.read_csv(p, dtype={"scale_rms": str})
    for c, tag in zip(CRS, "ABC"):
        r = b[np.isclose(b.cr, c)]
        mac(f"bsblNoScale{tag}", f2(r[r.scale_rms == "none"].val_PRDN.iloc[0]))
        mac(f"bsblScale{tag}", f2(r[r.scale_rms == "100.0"].val_PRDN.iloc[0]))
    sc = b[b.scale_rms != "none"]
    spread = sc.groupby("cr").val_PRDN.agg(lambda v: v.max() - v.min()).max()
    mac("bsblScaleSpread", f"{spread:.3f}")


# ====================================================================== main
def main_benchmark():
    cv = load_cv()
    cv = cv[(cv.phi == "gaussian") & (cv.bits.astype(str) == "none")
            & (cv.method.isin(METHODS))]
    assert set(cv.n_win.unique()) == {1000}, cv.n_win.unique()
    per = (cv.groupby(["cr", "method", "record"])
             .agg(PRDN=("PRDN", "mean"), SNR=("SNR", "mean"),
                  PRDr=("PRD_raw", "mean")).reset_index())
    summ = per.groupby(["cr", "method"]).agg(
        PRDN=("PRDN", "mean"), sd=("PRDN", "std"), med=("PRDN", "median"),
        SNR=("SNR", "mean"), PRDr=("PRDr", "mean"),
        n=("record", "nunique")).reset_index()
    mac("NRECORDS", int(per.record.nunique()))
    mac("NFOLDS", int(cv.fold.nunique()))
    mac("NWINREC", 1000)
    mac("NDECODERS", len(METHODS))
    mac("NWINTOT", f"{int(cv[cv.seed == 0].n_win.sum()):,}".replace(",", "\\,"))
    for cr in CRS:
        s = summ[summ.cr == cr].set_index("method")
        for m in METHODS:
            mac(f"prd{MAC[m]}{TAG[cr]}", f2(s.loc[m, "PRDN"]))
            mac(f"snr{MAC[m]}{TAG[cr]}", f2(s.loc[m, "SNR"]))
            mac(f"sd{MAC[m]}{TAG[cr]}", f2(s.loc[m, "sd"]))

    # family A: every decoder against ISTA-Net+ ; family B: BSBL against the
    # two published learned decoders.  Holm within each family and CR.
    sig = []
    for cr in CRS:
        w = per[per.cr == cr].pivot(index="record", columns="method",
                                    values="PRDN")
        famA = {m: wil(w["istanet"] - w[m]) for m in METHODS if m != "istanet"}
        hA = holm(famA)
        for m in famA:
            d = (w["istanet"] - w[m]).values
            lo, hi = boot_ci(d)
            sig.append(dict(cr=cr, family="A", ref="istanet", method=m,
                            med=np.median(d), lo=lo, hi=hi, p=famA[m],
                            p_holm=hA[m]))
        famB = {m: wil(w[m] - w["bsbl"]) for m in ("hua", "dilated")}
        hB = holm(famB)
        for m in famB:
            d = (w[m] - w["bsbl"]).values
            lo, hi = boot_ci(d)
            sig.append(dict(cr=cr, family="B", ref="bsbl", method=m,
                            med=np.median(d), lo=lo, hi=hi, p=famB[m],
                            p_holm=hB[m]))
    sig = pd.DataFrame(sig)
    sig.to_csv(os.path.join(RES, "jbhi_significance.csv"), index=False)
    for _, r in sig.iterrows():
        t = TAG[r.cr]
        if r.family == "A":
            mac(f"p{MAC[r.method]}{t}", pfmt(r.p_holm))
            if r.method == "bsbl":
                mac(f"dNetBsbl{t}", f"{r.med:+.2f}")
                mac(f"ciNetBsbl{t}", f"[{r.lo:+.2f},\\,{r.hi:+.2f}]")
                mac(f"pNetBsbl{t}", pfmt(r.p_holm))
        else:
            mac(f"d{MAC[r.method]}Bsbl{t}", f"{r.med:+.2f}")
            mac(f"ci{MAC[r.method]}Bsbl{t}", f"[{r.lo:+.2f},\\,{r.hi:+.2f}]")
            mac(f"p{MAC[r.method]}Bsbl{t}", pfmt(r.p_holm))
    # largest p of the two published decoders against ISTA-Net+
    pub = sig[(sig.family == "A") & sig.method.isin(["hua", "dilated"])]
    mac("pPubNetMax", pfmt(pub.p_holm.max()))
    mac("nPubBetter", int((pub.med > 0).sum()))

    # training-seed variability: s.d. across seeds of the recording-averaged PRD
    lv = cv[cv.method.isin(LEARNED)]
    sm = lv.groupby(["cr", "method", "seed", "record"]).PRDN.mean() \
           .groupby(level=[0, 1, 2]).mean()
    sd_seed = sm.groupby(level=[0, 1]).std()
    rng_seed = sm.groupby(level=[0, 1]).agg(lambda x: x.max() - x.min())
    for cr in CRS:
        for m in LEARNED:
            mac(f"sdSeed{MAC[m]}{TAG[cr]}", f2(sd_seed.loc[(cr, m)]))
            mac(f"rgSeed{MAC[m]}{TAG[cr]}", f2(rng_seed.loc[(cr, m)]))
    mac("sdSeedPubMax", f2(max(sd_seed.loc[(c, m)] for c in CRS
                               for m in ("hua", "dilated"))))
    mac("sdSeedNetMax", f2(max(sd_seed.loc[(c, "istanet")] for c in CRS)))
    # single-seed tests at CR 0.75 (why three seeds are needed)
    w0 = per[per.cr == 0.75].pivot(index="record", columns="method", values="PRDN")
    single = []
    for s in (0, 1, 2):
        net = lv[(lv.cr == 0.75) & (lv.method == "istanet") & (lv.seed == s)] \
            .groupby("record").PRDN.mean()
        d = net - w0["bsbl"].loc[net.index]
        single.append((s, np.median(d), wil(d)))
    for s, med, p in single:
        mac(f"dNetBsblSeed{'ABC'[s]}", f"{med:+.2f}")
        mac(f"pNetBsblSeed{'ABC'[s]}", pfmt(p))
    mac("nSingleSig", sum(p < 0.05 for _, _, p in single))
    with open(os.path.join(RES, "jbhi_single_seed.csv"), "w") as fh:
        fh.write("seed,median_diff,p_raw\n")
        for s, med, p in single:
            fh.write(f"{s},{med:.4f},{p:.3g}\n")

    # ---- Table: main benchmark --------------------------------------------
    sigA = {(r.cr, r.method): r.p_holm for _, r in sig[sig.family == "A"].iterrows()}
    L = [r"\begin{tabular}{l" + "ccc" * 3 + "}", r"\toprule",
         r" & \multicolumn{3}{c}{CR $=0.25$ ($M=192$)} & \multicolumn{3}{c}"
         r"{CR $=0.50$ ($M=128$)} & \multicolumn{3}{c}{CR $=0.75$ ($M=64$)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Decoder & PRD & SNR & $p$ & PRD & SNR & $p$ & PRD & SNR & $p$ \\",
         r"\midrule"]
    best = {c: summ[summ.cr == c].set_index("method").PRDN.idxmin() for c in CRS}
    for i, m in enumerate(METHODS):
        if m == LEARNED[0]:
            L.append(r"\midrule")
        cells = []
        for c in CRS:
            r = summ[(summ.cr == c) & (summ.method == m)].iloc[0]
            prd = f"{r.PRDN:.2f}\\,({r.sd:.2f})"
            snr = f"{r.SNR:.1f}"
            if best[c] == m:
                prd, snr = r"\textbf{" + prd + "}", r"\textbf{" + snr + "}"
            p = "ref." if m == "istanet" else f"${pfmt(sigA[(c, m)], eq=False)}$"
            cells += [prd, snr, p]
        L.append(f"{NICE[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_main.tex"), "w").write("\n".join(L) + "\n")

    # ---- Supplement: raw PRD convention + per-record table at CR 0.75 ------
    L = [r"\begin{tabular}{lccc}", r"\toprule",
         r"Decoder & CR $=0.25$ & CR $=0.50$ & CR $=0.75$ \\", r"\midrule"]
    for m in METHODS:
        L.append(f"{NICE[m]} & " + " & ".join(
            f2(summ[(summ.cr == c) & (summ.method == m)].PRDr.iloc[0])
            for c in CRS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tabS_prdraw.tex"), "w").write("\n".join(L) + "\n")

    w = per[per.cr == 0.75].pivot(index="record", columns="method", values="PRDN")
    cols = ["fista", "bsbl", "hua", "dilated", "istanet"]
    L = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
         "Record & " + " & ".join(SHORT[c] for c in cols) + r" \\", r"\midrule"]
    for rec in sorted(w.index, key=lambda x: int(x)):
        L.append(f"{rec} & " + " & ".join(f2(w.loc[rec, c]) for c in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tabS_perrecord.tex"), "w").write("\n".join(L) + "\n")

    # seed table (supplement)
    L = [r"\begin{tabular}{lccc}", r"\toprule",
         r"Decoder & CR $=0.25$ & CR $=0.50$ & CR $=0.75$ \\", r"\midrule"]
    for m in LEARNED:
        cells = []
        for c in CRS:
            v = sm.loc[(c, m)].values
            cells.append(" / ".join(f"{x:.2f}" for x in v)
                         + f" ({sd_seed.loc[(c, m)]:.2f})")
        L.append(f"{NICE[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tabS_seeds.tex"), "w").write("\n".join(L) + "\n")
    return per, summ, sig


def log_ticks(ax, ticks=(2, 3, 5, 10, 20, 30, 50, 100)):
    """Readable labels on a logarithmic PRD axis (instead of a lone 10^1)."""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    lo, hi = ax.get_ylim()
    t = [v for v in ticks if lo <= v <= hi]
    ax.yaxis.set_major_locator(FixedLocator(t))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in t]))
    ax.yaxis.set_minor_formatter(NullFormatter())


def fig_main(per, summ):
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.75),
                           gridspec_kw={"width_ratios": [1.15, 1]})
    off = dict(zip(METHODS, np.linspace(-0.018, 0.018, len(METHODS))))
    for m in METHODS:
        g = per[per.method == m]
        mu = [g[g.cr == c].PRDN.mean() for c in CRS]
        ci = []
        for c in CRS:
            v = g[g.cr == c].PRDN.values
            rng = np.random.default_rng(0)
            bs = v[rng.integers(0, len(v), (4000, len(v)))].mean(1)
            ci.append((np.mean(v) - np.percentile(bs, 2.5),
                       np.percentile(bs, 97.5) - np.mean(v)))
        ls = "-" if m in LEARNED else "--"
        ax[0].errorbar(np.array(CRS) + off[m], mu, yerr=np.array(ci).T,
                       marker="o", ms=3.5, ls=ls, lw=1.4, capsize=2,
                       color=COL[m], label=SHORT[m])
    ax[0].axhline(9.0, color="0.35", lw=0.9, ls=":")
    ax[0].text(0.235, 9.7, "PRD = 9%", fontsize=7.5, color="0.3")
    ax[0].set_yscale("log")
    ax[0].set_xticks(CRS)
    ax[0].set_xlabel("compression ratio (fraction of measurements discarded)")
    ax[0].set_ylabel("PRD (%)")
    ax[0].legend(fontsize=6.8, ncol=2, loc="upper left")
    ax[0].set_title("(a) mean over 44 recordings, 95% CI", fontsize=8.5)
    log_ticks(ax[0])

    pairs = [("istanet", "ISTA-Net$^+$ $-$ BSBL"),
             ("dilated", "Dilated $-$ BSBL")]
    for j, (m, lab) in enumerate(pairs):
        for c in CRS:
            w = per[per.cr == c].pivot(index="record", columns="method",
                                       values="PRDN")
            d = (w[m] - w["bsbl"]).values
            x = c + (j - 0.5) * 0.07
            jit = np.random.default_rng(1).uniform(-0.012, 0.012, len(d))
            ax[1].scatter(x + jit, d, s=6, alpha=0.55, color=COL[m],
                          label=lab if c == CRS[0] else None)
            ax[1].plot([x - 0.025, x + 0.025], [np.median(d)] * 2, color="k",
                       lw=1.5)
    ax[1].axhline(0, color="0.3", lw=0.9)
    ax[1].set_xticks(CRS)
    ax[1].set_xlabel("compression ratio")
    ax[1].set_ylabel(r"$\Delta$PRD vs. BSBL (per recording)")
    ax[1].legend(fontsize=6.8, loc="upper left")
    ax[1].set_title("(b) below zero: learned decoder better", fontsize=8.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_main.{ext}"), dpi=300)
    plt.close(fig)


# ================================================================= clinical
def clinical():
    q, mo = load_clin()
    q = q[q.method.isin(METHODS)]
    mo = mo[mo.method.isin(METHODS)]
    assert q.groupby(["cr", "method"]).record.nunique().min() == 44
    assert mo.groupby(["cr", "method"]).record.nunique().min() == 44
    mac("NBEATS", f"{int(q.groupby('record').n_beats.first().sum()):,}".replace(",", "\\,"))
    mac("NBEATSMORPH", f"{int(mo.groupby('record').n_beats.first().sum()):,}".replace(",", "\\,"))
    mac("QRSWORST", f"{max(q.f1_drop.max(), 0):.3f}")
    worst = q.loc[q.f1_drop.idxmax()]
    mac("QRSWORSTMETH", SHORT[worst.method])
    mac("QRSWORSTCR", f"{worst.cr:.2f}")
    mac("QRSMEANMAX", f"{q.groupby(['cr','method']).f1_drop.mean().max():.3f}")
    mac("FONEORIG", f"{q.groupby('record').f1_orig.first().mean():.3f}")
    st = mo.groupby(["cr", "method"]).st_frac_gt_0p1.mean() * 100
    stmae = mo.groupby(["cr", "method"]).st_mae.mean()
    ramp = mo.groupby(["cr", "method"]).ramp_mape.mean()
    qw = mo.groupby(["cr", "method"]).qrs_width_mae_ms.mean()
    f1m = q.groupby(["cr", "method"]).f1_drop.mean()
    for m in METHODS:
        for c in CRS:
            mac(f"st{MAC[m]}{TAG[c]}", f"{st.loc[(c, m)]:.0f}")
    mac("stWorstA", f"{st.xs(0.25).max():.0f}")
    mac("stBestC", f"{st.xs(0.75).min():.0f}")
    mac("stBestCMeth", SHORT[st.xs(0.75).idxmin()])
    L = [r"\begin{tabular}{l" + "cc" * 3 + "}", r"\toprule",
         r" & \multicolumn{2}{c}{CR $=0.25$} & \multicolumn{2}{c}{CR $=0.50$}"
         r" & \multicolumn{2}{c}{CR $=0.75$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Decoder & $\Delta F_1$ & ST$>$0.1 & $\Delta F_1$ & ST$>$0.1 & "
         r"$\Delta F_1$ & ST$>$0.1 \\", r"\midrule"]
    for m in METHODS:
        if m == LEARNED[0]:
            L.append(r"\midrule")
        cells = []
        for c in CRS:
            cells += [f"${f1m.loc[(c, m)]:+.3f}$", f"{st.loc[(c, m)]:.0f}\\,\\%"]
        L.append(f"{NICE[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_clinical.tex"), "w").write("\n".join(L) + "\n")
    # supplement: the other morphology quantities
    L = [r"\begin{tabular}{l" + "ccc" * 1 + "}", r"\toprule",
         r"Decoder & ST MAE & R-amplitude error (\%) & QRS-width MAE (ms) \\",
         r"\midrule"]
    for m in METHODS:
        L.append(f"{NICE[m]} & {stmae.loc[(0.75, m)]:.3f} & "
                 f"{ramp.loc[(0.75, m)]:.1f} & {qw.loc[(0.75, m)]:.1f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tabS_morph.tex"), "w").write("\n".join(L) + "\n")


# ============================================================== convergence
def convergence():
    """Supplementary Table S2.  (a) FISTA under the benchmark protocol (lambda
    selected on the fold-0 validation split, 5000 iterations) against 20 000
    iterations; (b) ISTA against FISTA at one common lambda (that of the
    letter version), showing that the two converge to the same solution;
    (c) BSBL-EM, 80 against 200 EM iterations.  400 fold-0 test windows."""
    cj = pd.read_csv(os.path.join(RES, "convergence_jbhi.csv"))
    cv = pd.read_csv(os.path.join(RES, "convergence.csv"))
    g = lambda m, i, c: cv[(cv.method == m) & (cv.iters == i) & (cv.cr == c)].PRDN.iloc[0]
    gj = lambda i, c: cj[(cj.iters == i) & np.isclose(cj.cr, c)].PRDN.iloc[0]
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r"Solver ($\lambda$) & Iterations & CR $=0.25$ & CR $=0.50$ & CR $=0.75$ \\",
         r"\midrule",
         r"\multicolumn{5}{l}{\emph{(a) benchmark protocol, $\lambda$ selected on validation}} \\"]
    lam = " / ".join(f"{cj[np.isclose(cj.cr, c)].lam.iloc[0]:g}" for c in CRS)
    for it in (5000, 20000):
        L.append(f"FISTA ({lam}) & {it:,} & ".replace(",", "\\,") +
                 " & ".join(f2(gj(it, c)) for c in CRS) + r" \\")
    L += [r"\addlinespace",
          r"\multicolumn{5}{l}{\emph{(b) ISTA and FISTA at a common $\lambda$}} \\"]
    lam0 = " / ".join(f"{cv[(cv.method == 'fista') & (cv.cr == c)].lam.iloc[0]:g}" for c in CRS)
    L.append(f"FISTA ({lam0}) & 3\\,000 & " + " & ".join(f2(g('fista', 3000, c)) for c in CRS) + r" \\")
    for it in (300, 3000, 20000):
        L.append(f"ISTA ({lam0}) & {it:,} & ".replace(",", "\\,") +
                 " & ".join(f2(g('ista', it, c)) for c in CRS) + r" \\")
    L += [r"\addlinespace", r"\multicolumn{5}{l}{\emph{(c) block sparse Bayesian learning}} \\"]
    for it in (80, 200):
        L.append(f"BSBL-EM & {it} & " + " & ".join(f2(g('bsbl', it, c)) for c in CRS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tabS_convergence.tex"), "w").write("\n".join(L) + "\n")
    mac("convFistaMaxRel", f"{100*max(abs(gj(5000,c)-gj(20000,c))/gj(20000,c) for c in CRS):.2f}")
    mac("convIstaShortA", f2(g("ista", 300, 0.25)))
    mac("convIstaLongA", f2(g("ista", 20000, 0.25)))
    mac("convIstaMaxRel", f"{100*max(abs(g('ista',20000,c)-g('fista',3000,c))/g('fista',3000,c) for c in CRS):.1f}")
    mac("convBsblMaxAbs", f2(max(abs(g('bsbl', 200, c) - g('bsbl', 80, c)) for c in CRS)))


# =================================================================== tuning
def tuning():
    t = pd.read_csv(os.path.join(RES, "jbhi_tuning.csv"))
    sel = t.loc[t.groupby(["fold", "cr", "method"]).val_PRDN.idxmin()]
    L = [r"\begin{tabular}{lccc}", r"\toprule",
         r"Hyper-parameter & CR $=0.25$ & CR $=0.50$ & CR $=0.75$ \\", r"\midrule"]
    for meth, lab in (("fista", r"FISTA $\lambda$"), ("omp", "OMP sparsity $k$ (wavelet)"),
                      ("ksvd_omp", "OMP sparsity $k$ (learned dict.)")):
        cells = []
        for c in CRS:
            v = sel[(sel.method == meth) & np.isclose(sel.cr, c)].selected
            u = sorted(set(v))
            cells.append(", ".join(f"{x:g}" for x in u))
            mac(f"tune{MAC[meth]}{TAG[c]}", ", ".join(f"{x:g}" for x in u))
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tabS_tuning.tex"), "w").write("\n".join(L) + "\n")
    # is any selection at a grid edge?
    edge = []
    for (fi, cr, meth), g in t.groupby(["fold", "cr", "method"]):
        b = g.loc[g.val_PRDN.idxmin(), "selected"]
        if b in (g.selected.min(), g.selected.max()):
            edge.append((fi, cr, meth, b))
    E = pd.DataFrame(edge, columns=["fold", "cr", "method", "selected"])
    gaps = []
    for _, r in E.iterrows():
        g = t[(t.fold == r.fold) & np.isclose(t.cr, r.cr) & (t.method == r.method)] \
            .sort_values("selected")
        v = g.val_PRDN.values
        nb = v[1] if r.selected == g.selected.min() else v[-2]
        gaps.append(nb - v.min())
    E["gap_to_neighbour"] = gaps
    E.to_csv(os.path.join(RES, "jbhi_tuning_edges.csv"), index=False)
    mac("nTuneEdge", len(edge))
    mac("nTuneTotal", int(t.groupby(["fold", "cr", "method"]).ngroups))
    mac("tuneEdgeGapMax", f"{max(gaps) if gaps else 0:.3f}")


# ================================================================== crossdb
def crossdb(per_mit):
    p = os.path.join(RES, "jbhi_crossdb.csv")
    if not os.path.exists(p):
        print("  crossdb: missing"); return
    cd = pd.read_csv(p)
    per = cd.groupby(["cr", "method", "record"]).agg(
        PRDN=("PRDN", "mean")).reset_index()
    complete = per.groupby(["cr", "method"]).record.nunique()
    nrec = int(per.record.nunique())
    mac("NPTB", nrec)
    mac("NPTBWIN", f"{int(cd.drop_duplicates('record').n_win.sum()):,}".replace(",", "\\,"))
    sel = pd.read_csv(os.path.join(RES, "ptb_selection.csv"))
    mac("NPTBPAT", int(sel.n_patients_in_db.iloc[0]))
    s = per.groupby(["cr", "method"]).PRDN.mean()
    sm = per_mit.groupby(["cr", "method"]).PRDN.mean()
    rows = []
    for c in CRS:
        for m in METHODS:
            if (c, m) in s.index:
                mac(f"x{MAC[m]}{TAG[c]}", f2(s.loc[(c, m)]))
        rk_mit = sm.xs(c).rank().astype(int)
        rk_ptb = s.xs(c).rank().astype(int) if c in s.index.levels[0] else None
        for m in METHODS:
            rows.append((c, m, sm.loc[(c, m)], rk_mit[m],
                         s.get((c, m), np.nan),
                         rk_ptb[m] if rk_ptb is not None and m in rk_ptb else 0))
        mac(f"xBest{TAG[c]}", SHORT[s.xs(c).idxmin()] if c in s.index.levels[0] else "--")
    # paired tests on PTB (Holm within CR): ISTA-Net+ vs BSBL, Dilated vs BSBL
    sig = []
    for c in CRS:
        w = per[per.cr == c].pivot(index="record", columns="method", values="PRDN")
        if not {"bsbl", "istanet", "dilated"} <= set(w.columns):
            continue
        w = w.dropna()
        pv = {m: wil(w[m] - w["bsbl"]) for m in ("istanet", "dilated", "hua")}
        hp = holm(pv)
        for m in pv:
            d = (w[m] - w["bsbl"]).values
            mac(f"x{MAC[m]}BsblP{TAG[c]}", pfmt(hp[m]))
            mac(f"x{MAC[m]}BsblD{TAG[c]}", f"{np.median(d):+.2f}")
            sig.append((c, m, np.median(d), hp[m]))
    pd.DataFrame(sig, columns=["cr", "method", "median_diff_vs_bsbl", "p_holm"]) \
        .to_csv(os.path.join(RES, "jbhi_crossdb_sig.csv"), index=False)
    L = [r"\begin{tabular}{l" + "cc" * 3 + "}", r"\toprule",
         r" & \multicolumn{2}{c}{CR $=0.25$} & \multicolumn{2}{c}{CR $=0.50$}"
         r" & \multicolumn{2}{c}{CR $=0.75$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Decoder & MIT-BIH & PTB & MIT-BIH & PTB & MIT-BIH & PTB \\",
         r"\midrule"]
    R = pd.DataFrame(rows, columns=["cr", "m", "mit", "rm", "ptb", "rp"])
    for m in METHODS:
        if m == LEARNED[0]:
            L.append(r"\midrule")
        cells = []
        for c in CRS:
            r = R[(R.cr == c) & (R.m == m)].iloc[0]
            cells += [f"{r.mit:.2f} ({r.rm})",
                      "--" if np.isnan(r.ptb) else f"{r.ptb:.2f} ({r.rp})"]
        L.append(f"{NICE[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_crossdb.tex"), "w").write("\n".join(L) + "\n")
    print("  crossdb: complete groups", int((complete == nrec).sum()), "/",
          len(CRS) * len(METHODS))


# ================================================================= ablation
def ablation():
    """ISTA-Net+ ablation at CR = 0.75 (seed 0, all folds).  Paired Wilcoxon
    test of every variant against the benchmark model across recordings,
    Holm-corrected over the variants."""
    p = os.path.join(RES, "jbhi_ablation.csv")
    if not os.path.exists(p):
        print("  ablation: missing"); return
    ab = pd.read_csv(p)
    ab = ab[np.isclose(ab.cr, 0.75)]
    per = ab.groupby(["variant", "record"]).PRDN.mean().unstack(0)
    npar = ab.groupby("variant").params.first()
    ep = ab.groupby(["variant", "fold"]).epochs.first().groupby(level=0).mean()
    VAR = [("stages1", "1 stage"), ("stages2", "2 stages"), ("stages4", "4 stages"),
           ("stages8", "8 stages (benchmark)"), ("stages12", "12 stages"),
           ("noprox", r"8 stages, $\mathcal{F}_k,\mathcal{G}_k$ frozen"),
           ("fixthr", r"8 stages, $\theta_k$ frozen")]
    have = [v for v, _ in VAR if v in per.columns and per[v].notna().sum() == 44]
    pv = {v: wil(per[v] - per["stages8"]) for v in have if v != "stages8"}
    hp = holm(pv) if pv else {}
    L = [r"\begin{tabular}{lrcrr}", r"\toprule",
         r"Variant & Params & PRD & $\Delta$ & $p$ \\", r"\midrule"]
    for v, lab in VAR:
        if v not in have:
            continue
        mu = per[v].mean()
        if v == "stages8":
            cells = [f2(mu), "ref.", ""]
        else:
            d = np.median(per[v] - per["stages8"])
            cells = [f2(mu), f"${d:+.2f}$", f"${pfmt(hp[v], eq=False)}$"]
            mac(f"abl{ABLNAME[v]}D", f"{d:+.2f}")
            mac(f"abl{ABLNAME[v]}P", pfmt(hp[v]))
        mac(f"abl{ABLNAME[v]}", f2(mu))
        L.append(f"{lab} & " + f"{int(npar[v]):,}".replace(",", "\\,") + " & " +
                 " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_ablation.tex"), "w").write("\n".join(L) + "\n")
    if "stages8" in npar.index:
        mac("netParams", f"{int(npar['stages8']):,}".replace(",", "\\,"))
    pd.DataFrame([(v, per[v].mean(), np.median(per[v] - per["stages8"]) if v != "stages8" else 0,
                   hp.get(v, np.nan), ep.get(v, np.nan)) for v in have],
                 columns=["variant", "PRDN", "median_diff", "p_holm", "mean_epochs"]) \
        .to_csv(os.path.join(RES, "jbhi_ablation_summary.csv"), index=False)
    print("  ablation: complete variants", have)


# ==================================================================== quant
PHIN = {"gaussian": "Gaussian", "bernoulli": "Bernoulli",
        "sparse_binary": "sparse binary ($d=8$)"}


def quant():
    p = os.path.join(RES, "jbhi_quant.csv")
    if not os.path.exists(p):
        print("  quant: missing"); return
    q = pd.read_csv(p, dtype={"bits": str})
    per = q.groupby(["cr", "phi", "bits", "method", "record"]).agg(
        PRDN=("PRDN", "mean"), rate=("bit_rate_bps", "first")).reset_index()
    s = per.groupby(["cr", "phi", "bits", "method"]).agg(
        PRDN=("PRDN", "mean"), rate=("rate", "first"),
        n=("record", "nunique")).reset_index()
    s.to_csv(os.path.join(RES, "jbhi_quant_summary.csv"), index=False)
    BITS = ["none", "12", "10", "8", "6", "4"]
    meths = ["bsbl", "dilated", "istanet"]
    # supplement: full table
    L = [r"\begin{tabular}{llr" + "c" * len(meths) + "}", r"\toprule",
         r"Matrix & CR & bits & rate (bit/s) & " +
         " & ".join(SHORT[m] for m in meths) + r" \\", r"\midrule"]
    L[0] = r"\begin{tabular}{llcr" + "c" * len(meths) + "}"
    for phi in ("gaussian", "bernoulli", "sparse_binary"):
        for c in CRS:
            for b in BITS:
                g = s[(s.cr == c) & (s.phi == phi) & (s.bits == b)].set_index("method")
                if g.empty:
                    continue
                rate = g.rate.iloc[0]
                cells = [(f2(g.loc[m, "PRDN"]) + ("" if g.loc[m, "n"] == 44 else "*"))
                         if m in g.index else "--" for m in meths]
                L.append(f"{PHIN[phi]} & {c:.2f} & {'float' if b == 'none' else b} & "
                         f"{rate:.0f} & " + " & ".join(cells) + r" \\")
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tabS_quant.tex"), "w").write("\n".join(L) + "\n")

    # main table: lowest bit rate at which each decoder stays inside PRD <= 9 %
    L = [r"\begin{tabular}{l" + "c" * len(meths) + "}", r"\toprule",
         r"Sensing matrix & " + " & ".join(SHORT[m] for m in meths) + r" \\",
         r"\midrule"]
    best = {}
    for phi in ("gaussian", "bernoulli", "sparse_binary"):
        cells = []
        for m in meths:
            g = s[(s.phi == phi) & (s.method == m) & (s.PRDN <= 9.0)]
            if g.empty:
                cells.append("not reached"); continue
            r = g.sort_values(["rate", "PRDN"]).iloc[0]
            best[(phi, m)] = r
            cells.append(f"{r.rate:.0f} ({r.cr:.2f}, "
                         f"{'float' if r.bits == 'none' else r.bits + ' b'}; {r.PRDN:.1f})")
        L.append(f"{PHIN[phi]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_rate.tex"), "w").write("\n".join(L) + "\n")
    for (phi, m), r in best.items():
        k = {"gaussian": "Ga", "bernoulli": "Be", "sparse_binary": "Sb"}[phi]
        mac(f"rateNine{k}{MAC[m]}", f"{r.rate:.0f}")
        mac(f"prdNine{k}{MAC[m]}", f"{r.PRDN:.2f}")
    # quoted operating points (ISTA-Net+, CR 0.75), for the reviewer's numbers
    def get(c, phi, b, m):
        g = s[(s.cr == c) & (s.phi == phi) & (s.bits == b) & (s.method == m)]
        return None if g.empty else g.iloc[0]
    for (c, phi, b, m, nm) in [(0.75, "gaussian", "none", "istanet", "DenseFloatNet"),
                               (0.75, "sparse_binary", "8", "istanet", "SparseEightNet"),
                               (0.75, "gaussian", "none", "dilated", "DenseFloatDil"),
                               (0.75, "sparse_binary", "8", "dilated", "SparseEightDil"),
                               (0.75, "gaussian", "none", "bsbl", "DenseFloatBsbl"),
                               (0.75, "sparse_binary", "8", "bsbl", "SparseEightBsbl"),
                               (0.75, "gaussian", "8", "dilated", "DenseEightDil"),
                               (0.75, "gaussian", "4", "dilated", "DenseFourDil"),
                               (0.75, "sparse_binary", "4", "dilated", "SparseFourDil")]:
        r = get(c, phi, b, m)
        if r is not None:
            mac(f"prd{nm}", f2(r.PRDN))
            mac(f"rate{nm}", f"{r.rate:.0f}")
    # word-length penalty relative to unquantised measurements, over every
    # decoder, matrix and ratio
    fl = s[s.bits == "none"].set_index(["cr", "phi", "method"]).PRDN
    for b, nm in (("12", "Twelve"), ("10", "Ten"), ("8", "Eight"), ("6", "Six"),
                  ("4", "Four")):
        g = s[s.bits == b].set_index(["cr", "phi", "method"]).PRDN
        d = (g - fl.reindex(g.index))
        mac(f"qPen{nm}Max", f2(d.max()))
        mac(f"qPen{nm}Min", f2(d.min()))
        mac(f"qRel{nm}Max", f"{100 * (d / fl.reindex(g.index)).max():.0f}")
        for m in meths:
            dm = d[d.index.get_level_values("method") == m]
            mac(f"qPen{nm}Max{MAC[m]}", f2(dm.max()))
    g8 = s[(s.bits == "8") & (s.cr == 0.75)].set_index(["cr", "phi", "method"]).PRDN
    mac("qPenEightMaxC", f2((g8 - fl.reindex(g8.index)).max()))
    ga_ = fl[fl.index.get_level_values("phi") == "gaussian"].droplevel("phi")
    be_ = fl[fl.index.get_level_values("phi") == "bernoulli"].droplevel("phi")
    mac("beGaMax", f2((be_ - ga_.reindex(be_.index)).abs().max()))
    g4 = s[s.bits == "4"]
    mac("qFourMin", f2(g4.PRDN.min()))
    mac("qFourMax", f2(g4.PRDN.max()))
    # sensing-matrix effect at full precision (ratio sparse/Gaussian, Bernoulli/Gaussian)
    for m in meths:
        for c, cn in zip(CRS, "ABC"):
            ga = fl.get((c, "gaussian", m)); sb = fl.get((c, "sparse_binary", m))
            be = fl.get((c, "bernoulli", m))
            if ga is not None and sb is not None:
                mac(f"sbGa{MAC[m]}{cn}", f2(sb))
                mac(f"flGa{MAC[m]}{cn}", f2(ga))
                mac(f"flBe{MAC[m]}{cn}", f2(be))
    # equal-rate operating points: (M b + 16) is the same for
    # (CR .25, 4 b), (CR .50, 6 b), (CR .75, 12 b) -> 1102 bit/s, and for
    # (CR .50, 4 b), (CR .75, 8 b) -> 742 bit/s
    rate_eq = {}
    for (c, b, nm) in ((0.25, "4", "QA"), (0.5, "6", "HB"), (0.75, "12", "TC"),
                       (0.5, "4", "LB"), (0.75, "8", "LC")):
        for phi, pk in (("gaussian", "Ga"), ("sparse_binary", "Sb")):
            for m in meths:
                r = get(c, phi, b, m)
                if r is not None:
                    mac(f"eq{nm}{pk}{MAC[m]}", f2(r.PRDN))
                    rate_eq[nm] = r.rate
    for nm, r in rate_eq.items():
        mac(f"eqRate{nm}", f"{r:.0f}")
    mac("qComplete", int((s.n == 44).sum()))
    mac("qGroups", len(s))
    fig_rate(s)
    print("  quant: groups", len(s), "complete", int((s.n == 44).sum()))


def fig_rate(s):
    meths = ["bsbl", "dilated", "istanet"]
    mk = {0.25: "o", 0.5: "s", 0.75: "^"}
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.85), sharey=True)
    for ax, phi in zip(axes, ("gaussian", "bernoulli", "sparse_binary")):
        for m in meths:
            for c in CRS:
                g = s[(s.phi == phi) & (s.method == m) & (s.cr == c)].sort_values("rate")
                if g.empty:
                    continue
                ax.plot(g.rate, g.PRDN, "-", color=COL[m], lw=1.1, alpha=0.9,
                        marker=mk[c], ms=3.2,
                        label=SHORT[m] if (c == CRS[0] and phi == "gaussian") else None)
        ax.axhline(9.0, color="0.35", lw=0.9, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(PHIN[phi].replace("($d=8$)", "(d = 8)").replace("$", ""),
                     fontsize=8.5)
        ax.set_xlabel("transmitted bit rate (bit/s)")
    axes[0].set_ylabel("PRD (%)")
    h = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], color="0.3", marker=mk[c], ls="", ms=4,
                    label=f"CR {c:.2f}") for c in CRS]
    log_ticks(axes[0])
    fig.legend(handles=h[0] + extra, fontsize=7, loc="lower center", ncol=6,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_rate.{ext}"), dpi=300)
    plt.close(fig)


# =============================================================== complexity
def complexity():
    p = os.path.join(RES, "complexity_jbhi.csv")
    if not os.path.exists(p):
        print("  complexity: missing"); return
    c = pd.read_csv(p)
    c = c[np.isclose(c.cr, 0.75)].set_index("method")
    for m in METHODS:
        k = MAC[m]
        mac(f"ms{k}", f"{c.loc[m, 'ms_per_window']:.3f}")
        if m in LEARNED:
            mac(f"par{k}", f"{int(c.loc[m, 'params']):,}".replace(",", "\\,"))
        if not pd.isna(c.loc[m, "macs"]):
            mac(f"mac{k}", f"{c.loc[m, 'macs'] / 1e6:.1f}")


# ================================================================ examples
def fig_examples():
    """CR = 0.75 reconstructions from the evaluated (saved) models, fold 0."""
    sys.path.insert(0, HERE)
    import torch
    from cs_common2 import m_for_cr, make_phi, folds, N
    import classical2 as C
    import learned2 as L
    import protocol_jbhi as P
    from run_jbhi import fold_data, subsample, get_net, WIN, tuned
    tr, te, Xval, Xfit = fold_data(0, 0)
    rec = sorted(te)[0]
    X = subsample(np.load(os.path.join(WIN, f"{rec}.npy")), 1000, 0).astype(np.float32)
    cr, m = 0.75, m_for_cr(0.75)
    Phi = make_phi(m, seed=0)
    W = C.wavelet_matrix()
    lam = float(tuned(0, 0.75)["fista"])
    k = int(np.argsort(np.ptp(X[:200], axis=1))[len(X[:200]) // 2])  # typical beat
    Xk = X[k:k + 1]
    Y = Xk @ Phi.T
    recs = {"fista": P.fista(Y.astype(np.float64), Phi, W, lam)[0],
            "bsbl": C.bsbl_bo(Y, Phi, block_size=16, max_iter=80)[0]}
    for name in ("istanet", "dilated"):
        net, _, _ = get_net(name, f"{name}_f0_cr75_s0_gaussian", Phi, m, None, 0,
                            train=False)
        recs[name] = L.reconstruct(net, Xk, Phi, dev="cuda" if torch.cuda.is_available() else "cpu")[0]
    x = Xk[0]
    t = np.arange(N) / 360.0
    qi = int(np.argmax(np.abs(x - np.median(x))))
    lo, hi = max(0, qi - 22), min(N, qi + 22)
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 2.9), sharex=True,
                             gridspec_kw={"height_ratios": [2.3, 1]})
    for j, mth in enumerate(["fista", "bsbl", "istanet", "dilated"]):
        a, b = axes[0, j], axes[1, j]
        xh = recs[mth]
        prd = 100 * np.linalg.norm((x - x.mean()) - (xh - xh.mean())) / np.linalg.norm(x - x.mean())
        a.plot(t, x, color="0.15", lw=0.9, label="original")
        a.plot(t, xh, color=COL[mth], lw=1.0, label="decoded")
        a.set_title(f"{SHORT[mth]} (PRD {prd:.1f}%)", fontsize=8)
        a.axvspan(t[lo], t[hi - 1], color="0.85", alpha=0.6, lw=0)
        ins = a.inset_axes([0.60, 0.52, 0.38, 0.45])
        ins.plot(t[lo:hi], x[lo:hi], color="0.15", lw=0.9)
        ins.plot(t[lo:hi], xh[lo:hi], color=COL[mth], lw=1.0)
        ins.set_xticks([]); ins.set_yticks([])
        ins.grid(False)
        for sp in ins.spines.values():
            sp.set_visible(True); sp.set_color("0.4"); sp.set_linewidth(0.6)
        ins.set_facecolor("white")
        b.plot(t, xh - x, color=COL[mth], lw=0.8)
        b.axhline(0, color="0.5", lw=0.6)
        b.set_xlabel("time (s)", fontsize=8)
        if j == 0:
            a.set_ylabel("amplitude (z-score)", fontsize=8)
            b.set_ylabel("error", fontsize=8)
            a.legend(fontsize=5.8, loc="upper left", frameon=False, handlelength=1.4)
    yl = max(max(abs(v) for v in ax.get_ylim()) for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(-yl, yl)
    yt = (min(ax.get_ylim()[0] for ax in axes[0]), max(ax.get_ylim()[1] for ax in axes[0]))
    for ax in axes[0]:
        ax.set_ylim(*yt)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_examples.{ext}"), dpi=300)
    plt.close(fig)
    mac("exRecord", rec)


# ============================================================= ptb details
def ptb_details():
    import wfdb
    sel = pd.read_csv(os.path.join(RES, "ptb_selection.csv"))
    base = os.path.join(ROOT, "data", "ptbdb_jbhi")
    reasons = []
    for r in sel.record:
        p, rec = r.split("/")
        hea = os.path.join(base, p, p, rec)
        try:
            h = wfdb.rdheader(hea)
            rs = [c for c in (h.comments or []) if c.lower().startswith("reason for admission")]
            reasons.append(rs[0].split(":", 1)[1].strip() if rs else "n/a")
        except Exception:
            reasons.append("n/a")
    sel["reason"] = reasons
    sel.to_csv(os.path.join(RES, "ptb_selection_reasons.csv"), index=False)
    cnt = sel.reason.str.lower().value_counts()
    mi = int(cnt[[i for i in cnt.index if "myocardial infarction" in i]].sum())
    hc = int(cnt[[i for i in cnt.index if "healthy" in i]].sum())
    mac("NPTBMI", mi)
    mac("NPTBHC", hc)
    mac("NPTBOTHER", len(sel) - mi - hc)
    # supplement: the selected patients (two side-by-side blocks)
    rows = [(r.split("/")[0].replace("patient", ""), r.split("/")[-1].replace("_", "\\_"),
             (rs if rs != "n/a" else "not stated").replace("&", "\\&"))
            for r, rs in zip(sel.record, sel.reason)]
    rows.sort()
    h = (len(rows) + 1) // 2
    L = [r"\begin{tabular}{lll@{\hspace{1.2em}}lll}", r"\toprule",
         r"Patient & Record & Reason for admission & Patient & Record & Reason for admission \\",
         r"\midrule"]
    for i in range(h):
        a = rows[i]
        b = rows[i + h] if i + h < len(rows) else ("", "", "")
        L.append(" & ".join(a + b) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tabS_ptb.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    per, summ, sig = main_benchmark()
    fig_main(per, summ)
    clinical()
    convergence()
    bsbl_scale()
    tuning()
    crossdb(per)
    ablation()
    quant()
    ptb_details()
    complexity()
    if "--no-examples" not in sys.argv:
        fig_examples()
    open(os.path.join(OUT, "numbers.tex"), "w").write(
        "% auto-generated by code/make_jbhi.py -- do not edit\n" + "\n".join(M) + "\n")
    print(f"wrote {len(M)} macros, tables and figures -> {OUT}")
