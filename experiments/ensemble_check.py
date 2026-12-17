"""Deep ensemble of MLP heads (5 members, different random seeds) trained on APTOS, as a second source of
epistemic uncertainty next to the Laplace posterior (L11 Sec 6.2). Same splits and 5 seeds as everything else.
Per site: referable AUROC, ECE, median epistemic uncertainty, how well epistemic uncertainty separates the
site from APTOS, and how it ranks missed vs caught referable patients.
Output: results/ensemble.csv (one row per seed x site); resumes by seed."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _HERE]   # shared modules in src/, sibling scripts
_os.chdir(_ROOT)                                         # data/, results/, figures/ are relative to the code root
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import drref as dr
import protocol as pr

OUT = "results/ensemble.csv"

if __name__ == "__main__":
    data, _ = pr.load_all("data", verbose=False)
    splits = pr.make_splits(data, range(5))
    rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
    done = {r["seed"] for r in rows}
    for seed in range(5):
        if seed in done:
            continue
        sp = splits[seed]
        X, Y = data["aptos"][0], data["aptos"][1]
        tr, va = sp["aptos"]["train"], sp["aptos"]["val"]
        st = dr.Standardizer(X[tr])
        ens = dr.Ensemble(M=5).fit(st(X[tr]), Y[tr], st(X[va]), Y[va], seed=seed)
        thr_home = None
        epi = {}
        for s in pr.SITES:
            te = sp[s]["test"]
            y = data[s][1][te]
            p, tot, alea, e = dr.uncertainty_split(ens.sample_probs(st(data[s][0][te])))
            epi[s] = e
            ref = y >= 2
            missed = ref & (p[:, 2:].sum(1) < 0.5)
            row = dict(seed=seed, site=pr.SITE_NAMES[s], auroc_ref=roc_auc_score(ref, p[:, 2:].sum(1)),
                       ece=dr.ece(p, y), epi_median=float(np.median(e)),
                       epi_missed_vs_caught=(roc_auc_score(missed[ref], e[ref]) if 0 < missed[ref].sum() < ref.sum()
                                             else np.nan))
            rows.append(row)
        for s in ["messidor2", "ddr"]:
            sep = roc_auc_score(np.r_[np.zeros(len(epi["aptos"])), np.ones(len(epi[s]))], np.r_[epi["aptos"], epi[s]])
            for r in rows:
                if r["seed"] == seed and r["site"] == pr.SITE_NAMES[s]:
                    r["epi_site_auroc"] = sep
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print("seed", seed, "done", flush=True)
    print("done")
