"""make_graphical_abstract.py -- graphical abstract (master 1980x885 px and the
IEEE TOC size 660x295 px) built only from the benchmark results:
(a) PRD against compression ratio for four representative decoders (mean over
the 44 recordings), (b) the two clinical readouts at CR = 0.75.
No illustration, no generated imagery; every number comes from results/*.csv
through the loaders of make_jbhi.py."""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_jbhi as J                                   # noqa: E402

SUB = os.path.join(J.ROOT, "SUBMISSION")
os.makedirs(SUB, exist_ok=True)


def main():
    cv = J.load_cv()
    cv = cv[(cv.phi == "gaussian") & (cv.bits.astype(str) == "none") & cv.method.isin(J.METHODS)]
    per = cv.groupby(["cr", "method", "record"]).PRDN.mean().reset_index()
    q, mo = J.load_clin()
    f1 = q.groupby(["cr", "method"]).f1_drop.mean()
    st = mo.groupby(["cr", "method"]).st_frac_gt_0p1.mean() * 100

    fig = plt.figure(figsize=(6.6, 2.95), dpi=300)
    fig.text(0.015, 0.94, "Seven decoders, identical measurements, 44 MIT-BIH recordings "
             "(record-wise CV), 3 training seeds", fontsize=8.2, weight="bold")
    ax = fig.add_axes([0.075, 0.17, 0.40, 0.66])
    show = ["fista", "bsbl", "dilated", "istanet"]
    for m in show:
        mu = [per[(per.cr == c) & (per.method == m)].PRDN.mean() for c in J.CRS]
        ax.plot(J.CRS, mu, marker="o", ms=4, lw=1.6, color=J.COL[m],
                ls="-" if m in J.LEARNED else "--", label=J.SHORT[m])
    ax.axhline(9, color="0.4", lw=0.8, ls=":")
    ax.set_yscale("log")
    J.log_ticks(ax)
    ax.set_xticks(J.CRS)
    ax.set_xlabel("compression ratio", fontsize=7.5)
    ax.set_ylabel("PRD (%)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.3, loc="upper left", frameon=False)
    ax.set_title("(a) BSBL best at light compression;\nlearned decoders lead only at 0.75",
                 fontsize=7.3)

    ax2 = fig.add_axes([0.585, 0.17, 0.40, 0.66])
    ms = J.METHODS
    y = np.arange(len(ms))
    ax2.barh(y, [st.loc[(0.75, m)] for m in ms], color=[J.COL[m] for m in ms], height=0.62)
    for i, m in enumerate(ms):
        ax2.text(st.loc[(0.75, m)] + 1.5, i, f"{st.loc[(0.75, m)]:.0f}%  "
                 f"(ΔF1 {f1.loc[(0.75, m)]:+.3f})".replace("-", "\u2212"), va="center", fontsize=5.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([J.SHORT[m].replace("$^+$", "+").replace("$", "") for m in ms], fontsize=6.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("beats with early-ST shift > 0.1 at CR 0.75 (%)", fontsize=7)
    ax2.tick_params(axis="x", labelsize=7)
    ax2.set_title("(b) beat detection survives (ΔF1 ≈ 0);\nthe early ST level does not",
                  fontsize=7.3)
    master = os.path.join(SUB, "graphical_abstract.png")
    fig.savefig(master, dpi=300)
    plt.close(fig)
    im = Image.open(master).convert("RGB")
    im.resize((1980, 885), Image.LANCZOS).save(os.path.join(SUB, "graphical_abstract.jpg"), quality=92)
    im.resize((660, 295), Image.LANCZOS).save(os.path.join(SUB, "graphical_abstract_660x295.jpg"),
                                              quality=90)
    os.remove(master)
    print("graphical abstract written")


if __name__ == "__main__":
    main()
