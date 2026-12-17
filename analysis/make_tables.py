"""LaTeX tables for the report from the Phase 3 results (mean ± SE over seeds; best per column in bold)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _HERE]   # shared modules in src/, sibling scripts
_os.chdir(_ROOT)                                         # data/, results/, figures/ are relative to the code root
import glob
import numpy as np
import pandas as pd

d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/phase3_s*.csv")) + ["results/phase3_graham.csv"]])
g = d.groupby(["seed", "target", "n_T", "method"], as_index=False).mean(numeric_only=True)
ROWS = [("Laplace, training site only", "Training site only (no labels)", True),
        ("Recalibrate only (Laplace)", "Recalibrate only", False),
        ("Laplace update", "Laplace update", False),
        ("Choose, then Laplace update", "Choose, then update", False),
        ("Graham, then Laplace update", "Graham, then update", False),
        ("GP, local labels only", "GP, local labels only", False),
        ("GP, pooled", "GP, both sites pooled", False),
        ("Multi-fidelity GP", "Multi-fidelity GP", False),
        ("Ordinal, refit cutoffs", "Ordinal, refit cutoffs", False)]
SITES = ["Messidor-2", "DDR"]


def cell(x, best, show_se=True):
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    s = f"{m:.3f}" if show_se else f"{m:.2f}"
    s = f"\\textbf{{{s}}}" if best else s
    return f"{s}\\,{{\\scriptsize$\\pm${se:.3f}}}" if show_se else s


def table(cols, caption, label, fmt, show_se=True, bold=True):
    """cols: list of (site, n_T, metric, higher_is_better)."""
    vals = {}
    for m, _, zero in ROWS:
        for c in cols:
            site, n, met, _ = c
            x = g[(g.target == site) & (g.method == m) & (g.n_T == (0 if zero else n))].groupby("seed")[met].mean()
            vals[(m, c)] = x
    best = {c: (max if c[3] else min)((vals[(m, c)].mean(), m) for m, _, z in ROWS if not z)[1] for c in cols}
    # bold the best method and every method within 2 paired standard errors of it
    tied = {}
    for c in cols:
        b = vals[(best[c], c)]
        for m, _, z in ROWS:
            dlt = (vals[(m, c)] - b).dropna()
            tied[(m, c)] = (not z) and bold and (m == best[c] or abs(dlt.mean()) <= 2 * dlt.std(ddof=1) / np.sqrt(len(dlt)))
    lines = [r"\begin{table}[t]", r"\centering\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\setlength{\tabcolsep}{2.5pt}", f"\\begin{{tabular}}{{l{'c' * len(cols)}}}", r"\toprule", fmt, r"\midrule"]
    for m, lab, zero in ROWS:
        cells = [cell(vals[(m, c)], tied[(m, c)], show_se) for c in cols]
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
        if zero:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


auroc = table([(s, n, "auroc_ref", True) for s in SITES for n in [25, 100, 500]],
              r"Referable AUROC at the new site vs.\ local labels $n_T$ (mean $\pm$ SE, 5 seeds $\times$ 2 draws). "
              r"SE over seed means (draws averaged within a seed). Bold: the best method in each column and any method within "
              r"2 paired SE of it. The first row uses no local labels; recalibration alone does not change the ranking.",
              "tab:auroc",
              r" & \multicolumn{3}{c}{Messidor-2} & \multicolumn{3}{c}{DDR} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}"
              "\n" r"Method & $n_T{=}25$ & 100 & 500 & 25 & 100 & 500 \\")
deploy = table([(s, 100, m, h) for s in SITES for m, h in [("qwk", True), ("ece", False), ("missed_referable", False),
                                                        ("auto_rate", True)]],
               r"Deployment with $n_T=100$ local labels and the three way conformal rule ($\alpha=0.1$). Missed: share of "
               r"referable patients sent home. Auto: share of photos decided without a specialist. Means over 5 seeds "
               r"$\times$ 2 draws; typical SE: QWK and ECE up to 0.03, missed up to 0.03, auto 0.01 to 0.05.",
               "tab:deploy",
               r" & \multicolumn{4}{c}{Messidor-2} & \multicolumn{4}{c}{DDR} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}"
               "\n" r"Method & QWK & ECE & Missed & Auto & QWK & ECE & Missed & Auto \\", show_se=False, bold=False)
open("results/tab_auroc.tex", "w").write(auroc)
open("results/tab_deploy.tex", "w").write(deploy)
print(auroc); print(deploy[:600])
