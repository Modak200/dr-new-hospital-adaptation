"""Phase 1c (model capacity) and 1d (training approach), on the locked splits.

Training sites: APTOS and DDR (and APTOS+DDR pooled for the site-cutoff test). Test: all three sites.
1c: linear Laplace, 1-layer MLP, 3-layer residual MLP, GP on the grade (PCA-64 inputs).
    MLPs pick their config by val NLL from a fixed grid (same budget per family).
1d: linear model trained differently: class-balanced, label smoothing, ordinal,
    shortcut reweighting (APTOS), and ordinal with shared vs site-specific cutoffs (pooled).
Output: results/phase1cd.csv, saved after every seed (the run resumes from the last finished seed).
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

OUT = "results/phase1cd.csv"
MLP1_GRID = [dict(width=w, depth=1, wd=wd) for w in (128, 512) for wd in (1e-4, 1e-2)]
MLP3_GRID = [dict(width=w, depth=3, residual=True, dropout=dp, wd=wd)
             for w in (512,) for dp in (0.0, 0.3) for wd in (1e-4, 1e-2)]


def evaluate(rows, base, probs, y_by_split, yva, yca, pva, pca):
    """probs: dict test site -> p (N, 5); pva/pca: val and cal predictions for threshold and conformal."""
    thr = pr.threshold_at_spec(yva, pr.p_referable(pva))
    q = dr.conformal_qhat(pca, yca, 0.1)
    for s, p in probs.items():
        y = y_by_split[s]
        sm = dr.set_metrics(dr.conformal_sets(p, q), y)
        rows.append({**base, "test": pr.SITE_NAMES[s], **pr.all_metrics(p, y, thr),
                     "coverage": sm["coverage"], "set_size": sm["set_size"],
                     "missed_referable": sm["missed_referable"], "auto_rate": sm["auto_rate"]})


def run_seed(data, sp, seed, log):
    rows = []
    X = {s: data[s][0] for s in pr.SITES}
    Y = {s: data[s][1] for s in pr.SITES}
    yte = {s: Y[s][sp[s]["test"]] for s in pr.SITES}
    for tsite in ["aptos", "ddr"]:
        tr, va, ca = sp[tsite]["train"], sp[tsite]["val"], sp[tsite]["cal"]
        st = dr.Standardizer(X[tsite][tr])
        Z = lambda A, b=False: st(A, b)
        tests = {s: X[s][sp[s]["test"]] for s in pr.SITES}
        base = dict(seed=seed, train=pr.SITE_NAMES[tsite])

        # ---------------- 1c: capacity ladder ----------------
        t = time.time()
        lap = dr.Laplace().fit(Z(X[tsite][tr], True), Y[tsite][tr], Z(X[tsite][va], True), Y[tsite][va])
        tau2 = lap.tau2
        f = lambda A: lap.sample_probs(Z(A, True), S=200, seed=seed).mean(0)
        evaluate(rows, {**base, "phase": "1c", "model": "Linear (Laplace)", "config": f"tau2={tau2}"},
                 {s: f(A) for s, A in tests.items()}, yte, Y[tsite][va], Y[tsite][ca], f(X[tsite][va]), f(X[tsite][ca]))
        log(f"  seed {seed} {tsite} linear {time.time() - t:.0f}s")

        for name, grid in [("MLP, 1 layer", MLP1_GRID), ("MLP, 3 layers residual", MLP3_GRID)]:
            t = time.time()
            p, v, ep, cfg, g = md.tune_mlp(Z(X[tsite][tr]), Y[tsite][tr], Z(X[tsite][va]), Y[tsite][va], seed, grid)
            f = lambda A: md.mlp_probs(p, Z(A), cfg)
            evaluate(rows, {**base, "phase": "1c", "model": name, "config": str(g) + f" epoch={ep}"},
                     {s: f(A) for s, A in tests.items()}, yte, Y[tsite][va], Y[tsite][ca], f(X[tsite][va]), f(X[tsite][ca]))
            log(f"  seed {seed} {tsite} {name} {time.time() - t:.0f}s best {g} ep {ep}")

        t = time.time()
        pca = PCA(64, random_state=seed).fit(Z(X[tsite][tr]))
        P = lambda A: pca.transform(Z(A))
        gp = md.GPGrade(seed=seed).fit(P(X[tsite][tr]), Y[tsite][tr].astype(float))
        f = lambda A: gp.probs(P(A))
        evaluate(rows, {**base, "phase": "1c", "model": "GP on grade (PCA-64)",
                        "config": f"sf={float(np.exp(gp.theta['log_sf'])):.2f} sn={float(np.exp(gp.theta['log_sn'])):.2f}"},
                 {s: f(A) for s, A in tests.items()}, yte, Y[tsite][va], Y[tsite][ca], f(X[tsite][va]), f(X[tsite][ca]))
        log(f"  seed {seed} {tsite} GP {time.time() - t:.0f}s")

        # ---------------- 1d: training approach (linear, same tau2) ----------------
        t = time.time()
        Ptr, ytr = Z(X[tsite][tr], True), Y[tsite][tr]
        variants = [("Softmax, class-balanced", md.class_balanced_weights(ytr), 0.0),
                    ("Softmax, label smoothing 0.1", np.ones(len(ytr)), 0.1)]
        if tsite == "aptos":
            Ztr = Z(X[tsite][tr])
            pc10 = PCA(10, random_state=seed).fit(Ztr)
            cl = KMeans(2, n_init=10, random_state=seed).fit(pc10.transform(Ztr)[:, :2]).labels_
            variants.append(("Softmax, shortcut reweighted", md.shortcut_weights(ytr, cl), 0.0))
        for name, wts, sm in variants:
            l2 = md.fit_weighted_laplace(Ptr, ytr, wts, tau2, smoothing=sm)
            f = lambda A: l2.sample_probs(Z(A, True), S=200, seed=seed).mean(0)
            evaluate(rows, {**base, "phase": "1d", "model": name, "config": f"tau2={tau2}"},
                     {s: f(A) for s, A in tests.items()}, yte, Y[tsite][va], Y[tsite][ca], f(X[tsite][va]), f(X[tsite][ca]))
        om = md.Ordinal(tau2).fit(Z(X[tsite][tr]), ytr)
        f = lambda A: om.sample_probs(Z(A), site=np.zeros(len(A), int), S=200, seed=seed).mean(0)
        evaluate(rows, {**base, "phase": "1d", "model": "Ordinal", "config": f"tau2={tau2}"},
                 {s: f(A) for s, A in tests.items()}, yte, Y[tsite][va], Y[tsite][ca], f(X[tsite][va]), f(X[tsite][ca]))
        log(f"  seed {seed} {tsite} 1d variants {time.time() - t:.0f}s")

    # ---------------- 1d: pooled APTOS + DDR, shared vs site-specific cutoffs ----------------
    t = time.time()
    tsites = ["aptos", "ddr"]
    Xtr = np.vstack([X[s][sp[s]["train"]] for s in tsites]); ytr = np.concatenate([Y[s][sp[s]["train"]] for s in tsites])
    sid = np.concatenate([np.full(len(sp[s]["train"]), i) for i, s in enumerate(tsites)])
    st = dr.Standardizer(Xtr)
    Xva = {s: X[s][sp[s]["val"]] for s in tsites}; Xca = {s: X[s][sp[s]["cal"]] for s in tsites}
    yva = np.concatenate([Y[s][sp[s]["val"]] for s in tsites]); yca = np.concatenate([Y[s][sp[s]["cal"]] for s in tsites])
    tau2 = 0.03
    for name, n_sites, site_arr in [("Ordinal pooled, shared cutoffs", 1, np.zeros_like(sid)),
                                    ("Ordinal pooled, site cutoffs", 2, sid)]:
        om = md.Ordinal(tau2, n_sites=n_sites).fit(st(Xtr), ytr, site_arr)
        def f(A, s):
            if n_sites == 1:
                return om.sample_probs(st(A), site=np.zeros(len(A), int), S=200, seed=seed).mean(0)
            site = None if s not in tsites else np.full(len(A), tsites.index(s))
            return om.sample_probs(st(A), site=site, S=200, seed=seed).mean(0)
        pva = np.vstack([f(Xva[s], s) for s in tsites]); pca_ = np.vstack([f(Xca[s], s) for s in tsites])
        evaluate(rows, dict(seed=seed, train="APTOS+DDR", phase="1d", model=name,
                            config=str(np.round(om.cutoffs(), 2).tolist())),
                 {s: f(X[s][sp[s]["test"]], s) for s in pr.SITES}, yte, yva, yca, pva, pca_)
    log(f"  seed {seed} pooled ordinal {time.time() - t:.0f}s")
    return rows


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
    log = lambda s: print(s, flush=True)
    data, _ = pr.load_all("data", verbose=False)
    splits = pr.make_splits(data, seeds)
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    rows = done.to_dict("records")
    for seed in seeds:
        if len(done) and seed in set(done["seed"]):
            log(f"seed {seed} already done"); continue
        t = time.time()
        rows += run_seed(data, splits[seed], seed, log)
        pd.DataFrame(rows).to_csv(OUT, index=False)
        log(f"seed {seed} done in {time.time() - t:.0f}s")
    log("done")
