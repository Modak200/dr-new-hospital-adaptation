"""Report figures (static PNG + PDF). Style: descriptive titles (paper convention), explanations in
captions, mean +/- standard error over 5 seeds, one fixed color per site across all figures."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _HERE]   # shared modules in src/, sibling scripts
_os.chdir(_ROOT)                                         # data/, results/, figures/ are relative to the code root
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_curve, roc_auc_score

# validated categorical slots 1-3 (dataviz reference palette, light mode)
SITE = {"APTOS": "#257de0", "Messidor-2": "#f47230", "DDR": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GRAYS = ["#b3b3b3", "#7a7a7a", "#3d3d3d"]
SITES = ["APTOS", "Messidor-2", "DDR"]
KEY = {"aptos": "APTOS", "messidor2": "Messidor-2", "ddr": "DDR"}

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 1.8,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})


def _save(fig, name, outdir="figures"):
    """PNG in figures/ (the repo copy), vector PDF in figures/pdf/ (for the LaTeX report; not tracked by git)."""
    os.makedirs(f"{outdir}/pdf", exist_ok=True)
    fig.savefig(f"{outdir}/{name}.png")
    fig.savefig(f"{outdir}/pdf/{name}.pdf")
    plt.close(fig)


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _mse(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


# ----------------------------------------------------------------------------------
# Figure 2: the APTOS-trained model at home and at two new hospitals
# ----------------------------------------------------------------------------------
def fig2(preds_path="results/fig2_preds.npz"):
    P = np.load(preds_path)
    seeds = sorted({int(k.split("/")[0]) for k in P.files})
    fig, ax = plt.subplots(figsize=(3.3, 3.2))

    # (a) ROC curves, vertically averaged over seeds, with the UK screening minimum and the deployed point
    ax.add_patch(Rectangle((0, 0.85), 0.20, 0.15, facecolor="#f0f0f0", edgecolor="#9e9e9e", lw=0.8, zorder=0))
    ax.text(0.215, 0.925, "UK screening\nminimum", fontsize=6.8, color=INK2, va="center")
    ax.plot([0, 1], [0, 1], ls=":", color="#9e9e9e", lw=1)
    grid = np.linspace(0, 1, 201)
    for k, site in KEY.items():
        tprs, aucs, pts = [], [], []
        for s in seeds:
            p, y = P[f"{s}/Laplace/{k}/p"], P[f"{s}/Laplace/{k}/y"]
            score, ref = p[:, 2:].sum(1), y >= 2
            fpr, tpr, _ = roc_curve(ref, score)
            tprs.append(np.interp(grid, fpr, tpr)); aucs.append(roc_auc_score(ref, score))
            thr = float(P[f"{s}/Laplace/thr"])
            pts.append(((score[~ref] > thr).mean(), (score[ref] > thr).mean()))
        m, se = np.mean(tprs, 0), np.std(tprs, 0, ddof=1) / np.sqrt(len(seeds))
        ax.fill_between(grid, m - se, m + se, color=SITE[site], alpha=0.18, lw=0)
        lab = f"{site}{' (training)' if site == 'APTOS' else ''}: {np.mean(aucs):.2f}"
        ax.plot(grid, m, color=SITE[site], label=lab)
        px, py = np.mean(pts, 0)
        ax.plot(px, py, "o", ms=6, color=SITE[site], mec="white", mew=1.2, zorder=5)
    ax.plot([], [], "o", ms=6, color="#9e9e9e", mec="white", label="APTOS threshold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity (referable DR)")
    ax.set_title("ROC, Laplace model trained on APTOS", loc="left", fontsize=8.5)
    ax.legend(loc="lower right", handlelength=1.2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
              title="AUROC", title_fontsize=7, fontsize=6.8)
    _grid(ax, "both")
    fig.tight_layout()
    _save(fig, "fig_roc_sites")
    fig, bx = plt.subplots(figsize=(3.3, 3.2))

    # accuracy vs average confidence, plain (MAP) and Laplace
    rows = []
    for s in seeds:
        for site_k, site in KEY.items():
            y = P[f"{s}/MAP/{site_k}/y"]
            pm, pl = P[f"{s}/MAP/{site_k}/p"], P[f"{s}/Laplace/{site_k}/p"]
            rows.append({"site": site, "seed": s, "acc": (pm.argmax(1) == y).mean(),
                         "conf_map": pm.max(1).mean(), "conf_lap": pl.max(1).mean()})
    d = pd.DataFrame(rows)
    x = np.arange(3); w = 0.26
    bars = [("acc", "Accuracy (5 grades)", GRAYS[0]), ("conf_map", "Average confidence, MAP", GRAYS[2]),
            ("conf_lap", "Average confidence, Laplace", "#6a4ce2")]
    for j, (col, lab, c) in enumerate(bars):
        ms = [_mse(d[d.site == s][col]) for s in SITES]
        bx.bar(x + (j - 1) * w, [m for m, _ in ms], w - 0.03, yerr=[e for _, e in ms], color=c,
               label=lab, error_kw={"lw": 0.8, "capsize": 1.5, "ecolor": INK2})
    for i, s in enumerate(SITES):
        gap = d[d.site == s]["conf_map"].mean() - d[d.site == s]["acc"].mean()
        if gap > 0.05:
            top = d[d.site == s]["conf_map"].mean()
            bx.text(i, top + 0.05, f"overconfident\nby {gap:.2f}", ha="center", fontsize=7, color=INK)
    bx.set_xticks(x, [f"{s}\n(training)" if s == "APTOS" else f"{s}\n(new)" for s in SITES])
    for t, s in zip(bx.get_xticklabels(), SITES):
        t.set_color(SITE[s])
    bx.set_ylim(0, 1.0); bx.set_ylabel("Accuracy or average confidence")
    bx.set_title("Accuracy vs. confidence", loc="left")
    bx.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.45, -0.25), fontsize=6.8)
    _grid(bx)
    fig.tight_layout()
    _save(fig, "fig_confidence")


# ----------------------------------------------------------------------------------
# Figure 3: is it the training data?
# ----------------------------------------------------------------------------------
def fig3(path="results/phase1a.csv", metric="auroc_ref"):
    d = pd.read_csv(path); d = d[d.method == "Laplace"]
    fig, ax = plt.subplots(figsize=(2.9, 2.75))

    # (a) transfer matrix
    full = d[d.kind == "full"]
    M = np.zeros((3, 3)); S = np.zeros((3, 3))
    for i, tr in enumerate(SITES):
        for j, te in enumerate(SITES):
            M[i, j], S[i, j] = _mse(full[(full.train == tr) & (full.test == te)][metric])
    im = ax.imshow(M, cmap="Greys", vmin=0.5, vmax=1.0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.2f}\n±{S[i, j]:.3f}", ha="center", va="center", fontsize=6.8,
                    color="white" if M[i, j] > 0.78 else INK)
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=SITE[SITES[i]], lw=2.2))
    ax.set_xticks(range(3), ["APTOS", "Messidor-2", "DDR"], fontsize=6.8)
    ax.set_yticks(range(3), SITES, fontsize=7.5)
    for t, s in zip(ax.get_xticklabels(), SITES): t.set_color(SITE[s])
    for t, s in zip(ax.get_yticklabels(), SITES): t.set_color(SITE[s])
    ax.set_xlabel("Test site"); ax.set_ylabel("Training site")
    ax.tick_params(length=0)
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    ax.set_title("AUROC by training and test site", loc="left", fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    _save(fig, "fig_transfer_matrix")
    fig, bx = plt.subplots(figsize=(3.4, 3.1))

    # (b) two sites -> third, at equal size and with all photos
    held = [("Messidor-2", "APTOS", "DDR"), ("DDR", "APTOS", "Messidor-2"), ("APTOS", "Messidor-2", "DDR")]
    w = 0.19
    for g, (tgt, a, b) in enumerate(held):
        pair = f"{a}+{b}" if f"{a}+{b}" in set(d.train) else f"{b}+{a}"
        items = [(f"{a} only", d[(d.kind == "single_N") & (d.train == a)], SITE[a], None),
                 (f"{b} only", d[(d.kind == "single_N") & (d.train == b)], SITE[b], None),
                 ("Equal mix", d[(d.kind == "mix_N") & (d.train == pair)], GRAYS[1], None),
                 ("Full mix", d[(d.kind == "mix_full") & (d.train == pair)], GRAYS[2], None)]
        for j, (lab, x, c, _) in enumerate(items):
            m, e = _mse(x[x.test == tgt][metric])
            xpos = g + (j - 1.5) * w
            bx.bar(xpos, m, w - 0.02, yerr=e, color=c, error_kw={"lw": 0.8, "capsize": 1.5, "ecolor": INK2})
        home, _ = _mse(full[(full.train == tgt) & (full.test == tgt)][metric])
        bx.plot([g - 2 * w, g + 2 * w], [home, home], ls="--", color=SITE[tgt], lw=1.2)
    bx.set_xticks(range(3), [f"{t}\nheld out" for t, _, _ in held])
    for t, (s, _, _) in zip(bx.get_xticklabels(), held): t.set_color(SITE[s])
    handles = [Rectangle((0, 0), 1, 1, color=SITE["APTOS"]), Rectangle((0, 0), 1, 1, color=SITE["Messidor-2"]),
               Rectangle((0, 0), 1, 1, color=SITE["DDR"]), Rectangle((0, 0), 1, 1, color=GRAYS[1]),
               Rectangle((0, 0), 1, 1, color=GRAYS[2])]
    handles.append(plt.Line2D([], [], ls="--", color=INK2, lw=1.2))
    bx.legend(handles, ["APTOS only (868)", "Messidor-2 only (868)", "DDR only (868)",
                        "Equal mix of both (868)", "Full mix (all photos)", "Trained on held-out site"],
              loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=6.3, columnspacing=0.8, handlelength=1.2)
    bx.set_ylim(0.5, 1.0); bx.set_ylabel("AUROC on held-out site")
    bx.set_title("Two training sites, tested on the third", loc="left", fontsize=8.5)
    _grid(bx)
    fig.tight_layout()
    _save(fig, "fig_two_to_third")


# ----------------------------------------------------------------------------------
# Figure 4: is it the model or the training approach?
# ----------------------------------------------------------------------------------
def fig4(p1cd="results/phase1cd.csv", gp2="results/phase1c_gp_v2.csv", sweep="results/regsweep.csv"):
    d = pd.read_csv(p1cd)
    try:
        d = pd.concat([d[~d.model.str.startswith("GP")], pd.read_csv(gp2)])
    except FileNotFoundError:
        pass
    d = d[d.train == "APTOS"]
    groups = [("Model capacity", [("Linear softmax (reference)", "Linear (Laplace)"),
                                  ("MLP, 1 hidden layer", "MLP, 1 layer"),
                                  ("MLP, 3 layers, residual", "MLP, 3 layers residual"),
                                  ("GP regression on grade", "GP on grade")]),
              ("Training approach (linear softmax)", [("Class balanced loss", "Softmax, class-balanced"),
                                  ("Label smoothing, \u03b5 = 0.1", "Softmax, label smoothing 0.1"),
                                  ("Shortcut reweighting", "Softmax, shortcut reweighted"),
                                  ("Ordinal regression", "Ordinal")])]
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    offs = {"APTOS": 0.2, "Messidor-2": 0.0, "DDR": -0.2}
    y, ticks, labels = 0.0, [], []
    for gname, items in groups:
        ax.text(-0.02, y, gname, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7.8, fontweight="bold", color=INK)
        y -= 1
        for lab, key in items:
            x = d[d.model.str.startswith(key)]
            for s in SITES:
                m, e = _mse(x[x.test == s]["auroc_ref"])
                ax.errorbar(m, y + offs[s], xerr=e, fmt="o", ms=4.5, color=SITE[s], mec="white", mew=0.8,
                            elinewidth=0.9, capsize=1.5)
            ticks.append(y); labels.append(lab)
            y -= 1
        y -= 0.3
    ref = d[d.model == "Linear (Laplace)"]
    for s in SITES:
        ax.axvline(ref[ref.test == s]["auroc_ref"].mean(), color=SITE[s], lw=0.8, ls=":", zorder=0)
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y + 0.6, 0.6)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Referable AUROC (trained on APTOS)")
    ax.set_title("Referable AUROC by model and training approach", loc="left", x=-0.62)
    hs = [plt.Line2D([], [], marker="o", ls="none", ms=4.5, color=SITE[s]) for s in SITES]
    hs.append(plt.Line2D([], [], ls=":", color=INK2, lw=0.9))
    ax.legend(hs, ["APTOS (training site)", "Messidor-2 (new site)", "DDR (new site)", "linear softmax reference"],
              loc="upper center", bbox_to_anchor=(0.3, -0.17), ncol=2, fontsize=7.2)
    fig.subplots_adjust(left=0.42, right=0.97, top=0.92, bottom=0.27)
    _save(fig, "fig_models")
    fig, cxs = plt.subplots(1, 2, figsize=(5.6, 2.6))
    _grid(ax, "x")

    # (b, c) regularization strength vs transfer, with the value APTOS validation would choose
    r = pd.read_csv(sweep)
    for k, (fam, xl, title) in enumerate([("smoothing", "Label smoothing \u03b5", "(a) Label smoothing"),
                                           ("project_pcs", "Top principal directions removed", "(b) Removing dominant directions")]):
        cx = cxs[k]
        x = r[r.family == fam].copy(); x["v"] = x["value"].astype(float)
        vals = sorted(x.v.unique())
        pos = np.arange(len(vals)) if fam == "project_pcs" else np.array(vals)
        for s in SITES:
            ms = [_mse(x[(x.v == v) & (x.test == s)]["auroc_ref"]) for v in vals]
            m = np.array([a for a, _ in ms]); e = np.array([b for _, b in ms])
            cx.fill_between(pos, m - e, m + e, color=SITE[s], alpha=0.18, lw=0)
            cx.plot(pos, m, "-o", ms=3, color=SITE[s], lw=1.6)
        sel = x.groupby("v")["val_nll"].mean().idxmin()
        sp = pos[vals.index(sel)]
        cx.axvline(sp, color=INK2, lw=0.9, ls="--")
        cx.text(sp + 0.02 * (pos[-1] - pos[0]), 0.83 if fam == "smoothing" else 0.51, "picked by APTOS\nvalidation", fontsize=6.3, color=INK2, va="bottom")
        if fam == "project_pcs":
            cx.set_xticks(pos, [str(int(v)) for v in vals])
        cx.set_ylim(0.5, 1.0); cx.set_xlabel(xl, fontsize=7.5); cx.set_ylabel("AUROC", fontsize=7.5)
        cx.tick_params(labelsize=7)
        cx.set_title(title, loc="left", fontsize=8.5)
        _grid(cx)
    hs = [plt.Line2D([], [], marker="o", ls="-", lw=1.6, ms=4.5, color=SITE[s]) for s in SITES]
    fig.legend(hs, ["APTOS (training site)", "Messidor-2 (new site)", "DDR (new site)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=7.2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.26, wspace=0.3)
    _save(fig, "fig_regularizers")


# ----------------------------------------------------------------------------------
# Phase 3 figures (fixes at a new hospital)
# ----------------------------------------------------------------------------------
METH = {  # method -> (label, color); methods are not sites, so they never use the site colors
    "Laplace update": ("Laplace update", "#6a4ce2"),
    "Choose, then Laplace update": ("Choose, then update", "#ec4647"),
    "Multi-fidelity GP": ("Multi-fidelity GP", "#008a17"),
    "Graham, then Laplace update": ("Graham, then update", "#ee7fac"),
    "GP, pooled": ("GP, both sites pooled", "#f2a600"),
    "GP, local labels only": ("GP, local labels only", GRAYS[0]),
    "Ordinal, refit cutoffs": ("Ordinal, refit cutoffs", GRAYS[1]),
}
NT = [0, 25, 50, 100, 200, 500]


def _p3(path_glob="results/phase3_s*.csv"):
    import glob
    files = sorted(glob.glob(path_glob)) + [f for f in ["results/phase3_graham.csv"] if os.path.exists(f)]
    d = pd.concat([pd.read_csv(f) for f in files])
    return d.groupby(["seed", "target", "n_T", "method"], as_index=False).mean(numeric_only=True)  # average draws


def fig_learning_curves(metric="auroc_ref", ylab="Referable AUROC at the new site", name="fig_learning_curves"):
    d = _p3()
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 3.1), sharey=True)
    pos = {n: k for k, n in enumerate(NT)}
    for ax, tgt in zip(axs, ["Messidor-2", "DDR"]):
        x = d[d.target == tgt]
        b, e = _mse(x[x.method == "Laplace, training site only"].groupby("seed")[metric].mean())
        ax.axhline(b, color=INK, ls="--", lw=1)
        home = {"Messidor-2": 0.83, "DDR": 0.92}[tgt] if metric == "auroc_ref" else None
        for m, (lab, c) in METH.items():
            if metric == "auroc_ref" and m.startswith("Ordinal"):
                continue                       # refitting cutoffs cannot change the ranking, so AUROC is flat
            ms = [_mse(x[(x.method == m) & (x.n_T == n)].groupby("seed")[metric].mean()) for n in NT[1:]]
            mu = np.array([a for a, _ in ms]); se = np.array([q for _, q in ms])
            xs = [pos[n] for n in NT[1:]]
            ax.fill_between(xs, mu - se, mu + se, color=c, alpha=0.15, lw=0)
            ax.plot(xs, mu, "-o", ms=3, color=c, lw=1.6, label=lab)
        ax.set_xticks(range(len(NT)), [str(n) for n in NT])
        ax.set_xlim(0.6, len(NT) - 0.6)
        ax.set_xlabel("Local labels n$_T$")
        ax.set_title(f"Deployed at {tgt}", loc="left", fontsize=8.5, color=SITE[tgt])
        _grid(ax)
    axs[0].set_ylabel(ylab)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], ls="--", color=INK, lw=1)], l + ["Training site only (no local labels)"],
               loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.91, bottom=0.36, wspace=0.08)
    _save(fig, name)


def fig_safety_tradeoff(nT=100):
    """Conformal three-way rule at n_T local labels: share of photos handled automatically vs referable missed."""
    d = _p3()
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 3.1), sharey=True)
    meths = {"Laplace, training site only": ("Training site only (no local labels)", INK)}
    meths.update({"Recalibrate only (Laplace)": ("Recalibrate only", GRAYS[0])})
    meths.update({m: METH[m] for m in ["Laplace update", "Choose, then Laplace update", "Graham, then Laplace update",
                                        "Multi-fidelity GP"]})
    for ax, tgt in zip(axs, ["Messidor-2", "DDR"]):
        x = d[d.target == tgt]
        ax.axhspan(0, 0.05, color="#f0f0f0", zorder=0)
        for m, (lab, c) in meths.items():
            xx = x[(x.method == m) & (x.n_T == (0 if "training site only" in m else nT))].groupby("seed")
            (ax_m, ax_e), (ay_m, ay_e) = _mse(xx["auto_rate"].mean()), _mse(xx["missed_referable"].mean())
            ax.errorbar(ax_m, ay_m, xerr=ax_e, yerr=ay_e, fmt="o", ms=6, color=c, mec="white", mew=1,
                        elinewidth=0.9, capsize=1.5, label=lab)
        ax.set_xlim(0, 1); ax.set_ylim(0, None)
        ax.set_xlabel("Photos decided automatically")
        ax.set_title(f"{tgt}, n$_T$ = {nT}", loc="left", fontsize=8.5, color=SITE[tgt])
        _grid(ax, "both")
    axs[0].set_ylabel("Referable patients sent home")
    axs[0].text(0.02, 0.025, "below 5%", fontsize=6.8, color=INK2, va="center")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.91, bottom=0.33, wspace=0.08)
    _save(fig, "fig_safety_tradeoff")


def fig_source_menu():
    """Each APTOS-trained source model at the two new sites, no local labels."""
    d = _p3(); d = d[(d.n_T == 0) & d.method.str.startswith("Source: ")]
    order = ["plain", "label smoothing 0.5", "top 5 PCs removed", "shortcut direction removed",
             "degraded copies", "Graham photos"]
    shown = {"top 5 PCs removed": "top 5 directions removed"}
    names = [n for n in order if "Source: " + n in set(d.method)]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for k, nm in enumerate(names[::-1]):
        for tgt, off in [("Messidor-2", 0.12), ("DDR", -0.12)]:
            m, e = _mse(d[(d.method == "Source: " + nm) & (d.target == tgt)].groupby("seed")["auroc_ref"].mean())
            ax.errorbar(m, k + off, xerr=e, fmt="o", ms=5, color=SITE[tgt], mec="white", mew=0.8, elinewidth=0.9,
                        capsize=1.5, label=f"{tgt} (new site)" if k == 0 else None)
    ax.set_yticks(range(len(names)), [shown.get(n, n) for n in names[::-1]], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Referable AUROC"); ax.set_xlim(0.6, 0.85)
    ax.set_title("Training side models, no local labels", loc="left", x=-0.75, fontsize=8.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.25, -0.22), ncol=2, fontsize=6.5)
    _grid(ax, "x")
    fig.subplots_adjust(left=0.42, right=0.97, top=0.88, bottom=0.32)
    _save(fig, "fig_source_menu")


def fig_rho():
    d = _p3(); d = d[d.method == "Multi-fidelity GP"]
    fig, ax = plt.subplots(figsize=(3.0, 2.7))
    pos = {n: k for k, n in enumerate(NT[1:])}
    for tgt in ["Messidor-2", "DDR"]:
        ms = [_mse(d[(d.target == tgt) & (d.n_T == n)].groupby("seed")["rho"].mean()) for n in NT[1:]]
        mu = np.array([a for a, _ in ms]); se = np.array([q for _, q in ms])
        ax.fill_between(range(len(mu)), mu - se, mu + se, color=SITE[tgt], alpha=0.18, lw=0)
        ax.plot(range(len(mu)), mu, "-o", ms=3, color=SITE[tgt], label=tgt)
    ax.axhline(1, color=INK2, ls=":", lw=0.9); ax.axhline(0, color=INK2, ls=":", lw=0.9)
    ax.text(len(NT) - 2, 1, "same severity score", fontsize=6.8, color=INK2, ha="right", va="bottom")
    ax.text(len(NT) - 2, 0, "unrelated", fontsize=6.8, color=INK2, ha="right", va="bottom")
    ax.set_xticks(range(len(NT) - 1), [str(n) for n in NT[1:]])
    ax.set_xlabel("Local labels n$_T$"); ax.set_ylabel("\u03c1 (new site vs APTOS)")
    ax.set_title("Multi-fidelity GP: estimated \u03c1", loc="left", fontsize=8.5)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=7)
    _grid(ax)
    fig.tight_layout()
    _save(fig, "fig_rho")


# ----------------------------------------------------------------------------------
# Detection: does the model's own uncertainty flag the new site and the photos it gets wrong?
# ----------------------------------------------------------------------------------
def _det(path="results/detect.npz"):
    P = np.load(path)
    return P, sorted({int(k.split("/")[0]) for k in P.files})


def fig_epistemic():
    from scipy.stats import gaussian_kde
    P, seeds = _det()
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    grid = np.linspace(-3, 0.1, 300)                                   # log10 of mutual information
    home = np.concatenate([P[f"{s}/aptos/epi"] for s in seeds])
    for k, site in KEY.items():
        e = np.concatenate([P[f"{s}/{k}/epi"] for s in seeds])
        dens = gaussian_kde(np.log10(e + 1e-6))(grid)
        lab = site + (" (training site)" if k == "aptos" else "")
        if k != "aptos":
            aucs = [roc_auc_score(np.r_[np.zeros(len(P[f"{s}/aptos/epi"])), np.ones(len(P[f"{s}/{k}/epi"]))],
                                  np.r_[P[f"{s}/aptos/epi"], P[f"{s}/{k}/epi"]]) for s in seeds]
            lab += f": vs APTOS, AUROC {np.mean(aucs):.2f}"
        ax.fill_between(grid, dens, color=SITE[site], alpha=0.15, lw=0)
        ax.plot(grid, dens, color=SITE[site], label=lab)
    ax.set_xticks([-3, -2, -1, 0], ["0.001", "0.01", "0.1", "1"])
    ax.set_xlabel("Epistemic uncertainty per photo (nats, log scale)")
    ax.set_ylabel("Density"); ax.set_ylim(0, None)
    ax.set_title("Epistemic uncertainty, trained on APTOS", loc="left", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.5)
    _grid(ax)
    fig.tight_layout()
    _save(fig, "fig_epistemic")


def fig_referral():
    """Refer the most uncertain photos to a specialist: does the model get better on the photos it keeps?"""
    P, seeds = _det()
    fr = np.linspace(0, 0.5, 11)
    rules = [("epi", "Refer the highest epistemic uncertainty", "#6a4ce2", "-"),
             ("total", "Refer the highest total uncertainty", INK, "-"),
             ("random", "Refer at random (average of 50)", GRAYS[1], "--")]
    fig, axs = plt.subplots(1, 3, figsize=(5.6, 2.6), sharey=True)
    for ax, (k, site) in zip(axs, KEY.items()):
        for key, lab, c, ls in rules:
            curves = []
            for s in seeds:
                p, y = P[f"{s}/{k}/p"], P[f"{s}/{k}/y"]
                reps = 50 if key == "random" else 1                       # random: average of 50 orderings
                cs = []
                for rep in range(reps):
                    u = np.random.default_rng(1000 * s + rep).random(len(y)) if key == "random" else P[f"{s}/{k}/{key}"]
                    order = np.argsort(u)
                    cs.append([roc_auc_score(y[order[:int(round((1 - r) * len(y)))]] >= 2,
                                             p[order[:int(round((1 - r) * len(y)))], 2:].sum(1)) for r in fr])
                curves.append(np.mean(cs, 0))
            m, se = np.mean(curves, 0), np.std(curves, 0, ddof=1) / np.sqrt(len(seeds))
            ax.fill_between(fr * 100, m - se, m + se, color=c, alpha=0.15, lw=0)
            ax.plot(fr * 100, m, ls=ls, color=c, lw=1.6, label=lab)
        ax.set_title(site + (" (training site)" if k == "aptos" else ""), loc="left", fontsize=8.5, color=SITE[site])
        ax.set_xlabel("Photos referred (%)")
        _grid(ax)
    axs[0].set_ylabel("Referable AUROC on photos kept")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.3, wspace=0.08)
    _save(fig, "fig_referral_curve")


if __name__ == "__main__":
    import sys, os
    os.makedirs("figures", exist_ok=True)
    for f in sys.argv[1:] or ["fig2", "fig3", "fig4"]:
        globals()[f]()
        print("made", f)
