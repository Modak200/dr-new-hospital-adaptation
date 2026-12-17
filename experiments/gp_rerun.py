"""Rerun the GP rung of the Phase 1c capacity ladder with the linear + RBF kernel on PCA-256 inputs
(the PCA-64 RBF kernel was too weak; see the Phase 3 smoke test). Same splits, seeds and metrics.
Output: results/phase1c_gp_v2.csv (same columns as phase1cd.csv)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _HERE]   # shared modules in src/, sibling scripts
_os.chdir(_ROOT)                                         # data/, results/, figures/ are relative to the code root
import sys, time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import drref as dr
import protocol as pr
import models as md
from phase1cd import evaluate

if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
    data, _ = pr.load_all("data", verbose=False)
    splits = pr.make_splits(data, seeds)
    rows = []
    for seed in seeds:
        sp = splits[seed]
        X = {s: data[s][0] for s in pr.SITES}; Y = {s: data[s][1] for s in pr.SITES}
        yte = {s: Y[s][sp[s]["test"]] for s in pr.SITES}
        for tsite in ["aptos", "ddr"]:
            t = time.time()
            tr, va, ca = sp[tsite]["train"], sp[tsite]["val"], sp[tsite]["cal"]
            st = dr.Standardizer(X[tsite][tr])
            pca = PCA(256, random_state=seed).fit(st(X[tsite][tr]))
            P = lambda A: pca.transform(st(A))
            gp = md.GPGrade(seed=seed).fit(P(X[tsite][tr]), Y[tsite][tr].astype(float))
            f = lambda A: gp.probs(P(A))
            evaluate(rows, dict(seed=seed, train=pr.SITE_NAMES[tsite], phase="1c", model="GP on grade (linear + RBF, PCA-256)",
                                config=f"a={float(np.exp(gp.theta['log_a'])):.2f} sf={float(np.exp(gp.theta['log_sf'])):.2f} sn={float(np.exp(gp.theta['log_sn'])):.2f}"),
                     {s: f(X[s][sp[s]["test"]]) for s in pr.SITES}, yte, Y[tsite][va], Y[tsite][ca], f(X[tsite][va]), f(X[tsite][ca]))
            print(f"seed {seed} {tsite} GP {time.time() - t:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv("results/phase1c_gp_v2.csv", index=False)
    print("done", flush=True)
