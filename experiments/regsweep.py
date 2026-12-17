"""Regularization vs transfer: does stronger (or different) regularization transfer better, and could
APTOS validation data alone have told us? Training site APTOS, 5 seeds, locked splits.

Families (each swept over its full range, no selection):
  tau2           prior variance of the linear softmax (weight decay), MAP
  smoothing      label smoothing eps, linear softmax at the evidence tau2
  mlp            1-hidden-layer MLP: input dropout x weight decay
  project_pcs    remove the top-k principal directions of APTOS training features (shortcut lives in PC1-2)
  project_shortcut remove only the direction separating APTOS's two photo clusters
Every row records APTOS val NLL / AUROC (what selection can see) and test metrics at all sites.
Output: results/regsweep.csv
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _HERE]   # shared modules in src/, sibling scripts
_os.chdir(_ROOT)                                         # data/, results/, figures/ are relative to the code root
import os, sys, time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import drref as dr
import protocol as pr
import models as md

OUT = "results/regsweep.csv"


def metrics_row(base, pv, yv, tests):
    row = dict(base, val_nll=float(-np.log(pv[np.arange(len(yv)), yv] + 1e-12).mean()),
               val_auroc=pr.all_metrics(pv, yv)["auroc_ref"])
    out = []
    for s, (p, y) in tests.items():
        m = pr.all_metrics(p, y)
        out.append({**row, "test": pr.SITE_NAMES[s], **m})
    return out


def run_seed(data, sp, seed, log):
    rows = []
    X, Y = data["aptos"][0], data["aptos"][1]
    tr, va = sp["aptos"]["train"], sp["aptos"]["val"]
    st = dr.Standardizer(X[tr])
    T = {s: (data[s][0][sp[s]["test"]], data[s][1][sp[s]["test"]]) for s in pr.SITES}
    base = dict(seed=seed)

    def linear(Ptr, Pv, Pt, tau2, smoothing=0.0):
        if smoothing == 0:
            W = dr.fit_map(Ptr, Y[tr], tau2)
        else:
            W = md.fit_weighted_laplace(Ptr, Y[tr], np.ones(len(tr)), tau2, smoothing).W
        return dr.softmax_np(Pv @ W.T), {s: dr.softmax_np(P @ W.T) for s, P in Pt.items()}

    t = time.time()
    Ptr, Pv = st(X[tr], True), st(X[va], True)
    Pt = {s: st(A, True) for s, (A, _) in T.items()}
    for tau2 in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0, 10.0]:
        pv, pt = linear(Ptr, Pv, Pt, tau2)
        rows += metrics_row({**base, "family": "tau2", "value": tau2}, pv, Y[va], {s: (pt[s], T[s][1]) for s in T})
    for eps in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
        pv, pt = linear(Ptr, Pv, Pt, 0.01, eps)
        rows += metrics_row({**base, "family": "smoothing", "value": eps}, pv, Y[va], {s: (pt[s], T[s][1]) for s in T})
    log(f"  seed {seed} linear families {time.time() - t:.0f}s")

    t = time.time()
    Ztr, Zv = st(X[tr]), st(X[va])
    pca = PCA(50, random_state=seed).fit(Ztr)
    cl = KMeans(2, n_init=10, random_state=seed).fit(pca.transform(Ztr)[:, :2]).labels_
    u = Ztr[cl == 1].mean(0) - Ztr[cl == 0].mean(0)
    u /= np.linalg.norm(u)
    def proj(Z, V):                          # remove the span of the rows of V (orthonormal)
        return Z - (Z @ V.T) @ V
    for name, Vs in [("project_pcs", {k: pca.components_[:k] for k in [0, 1, 2, 5, 10, 20, 50]}),
                     ("project_shortcut", {0: np.zeros((0, Ztr.shape[1])), 1: u[None]})]:
        for k, V in Vs.items():
            add1 = lambda Z: np.hstack([proj(Z, V), np.ones((len(Z), 1))])
            pv, pt = linear(add1(Ztr), add1(Zv), {s: add1(st(A)) for s, (A, _) in T.items()}, 0.01)
            rows += metrics_row({**base, "family": name, "value": k}, pv, Y[va], {s: (pt[s], T[s][1]) for s in T})
    log(f"  seed {seed} projection families {time.time() - t:.0f}s")

    t = time.time()
    for pdrop in [0.0, 0.2, 0.5, 0.8]:
        for wd in [1e-4, 1e-3, 1e-2, 1e-1]:
            Xin_tr = Ztr
            # input dropout is applied as a first-layer dropout on the inputs via the residual-free MLP
            p, v, ep, cfg = md.train_mlp(Xin_tr, Y[tr], Zv, Y[va], seed, width=256, depth=1, wd=wd,
                                         input_dropout=pdrop)
            f = lambda A: md.mlp_probs(p, A, cfg)
            rows += metrics_row({**base, "family": "mlp", "value": f"drop={pdrop},wd={wd}", "drop": pdrop, "wd": wd},
                                f(Zv), Y[va], {s: (f(st(A)), y) for s, (A, y) in T.items()})
    log(f"  seed {seed} MLP family {time.time() - t:.0f}s")
    return rows


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
    log = lambda s: print(s, flush=True)
    data, _ = pr.load_all("data", verbose=False)
    splits = pr.make_splits(data, seeds)
    rows = []
    for seed in seeds:
        rows += run_seed(data, splits[seed], seed, log)
        pd.DataFrame(rows).to_csv(OUT, index=False)
        log(f"seed {seed} done")
    log("done")
