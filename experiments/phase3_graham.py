"""Phase 3 add-on: Graham-harmonized source model, then Laplace posterior update with the local labels.
Uses exactly the same local-label draws as phase3.py (same rng, same order), so rows pair with phase3 results.
Output: results/phase3_graham.csv (resumes by seed)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _HERE]   # shared modules in src/, sibling scripts
_os.chdir(_ROOT)                                         # data/, results/, figures/ are relative to the code root
import os, sys, time
import numpy as np
import pandas as pd
import drref as dr
import protocol as pr
import models as md
import phase3 as p3

OUT = "results/phase3_graham.csv"


def run_seed(data, V, sp, seed, log):
    rows = []
    rng = np.random.default_rng(7000 + seed)                 # same stream as phase3.run_seed
    ys = data[p3.SOURCE][1]
    tr, ca = sp[p3.SOURCE]["train"], sp[p3.SOURCE]["cal"]
    G = V["graham"]
    stg = dr.Standardizer(G[p3.SOURCE][tr])
    f = lambda s, i: stg(G[s][i], True)
    t = time.time()
    lapG = dr.Laplace().fit(f(p3.SOURCE, tr), ys[tr])
    log(f"seed {seed}: Graham source model {time.time() - t:.0f}s (tau2={lapG.tau2})")
    for tgt in p3.TARGETS:
        yt = data[tgt][1]
        pool, te = sp[tgt]["train"], sp[tgt]["test"]
        base = dict(seed=seed, source=pr.SITE_NAMES[p3.SOURCE], target=pr.SITE_NAMES[tgt])
        for nT in p3.N_T:
            for d in range(p3.DRAWS):
                t = time.time()
                idx = pool[p3.stratified_draw(yt[pool], nT, rng)]
                ad, cb = idx[:nT // 2], idx[nT // 2:]
                b = {**base, "n_T": nT, "draw": d}
                pr_ = lambda i: lapG.sample_probs(f(tgt, i), S=200, seed=seed).mean(0)
                p3.score(rows, {**b, "method": "Graham, recalibrate only"}, pr_(te), yt[te], pr_(idx), yt[idx])
                lu = md.LaplaceUpdate(lapG).fit(f(tgt, ad), yt[ad])
                pu = lambda i: lu.sample_probs(f(tgt, i), S=200, seed=seed).mean(0)
                p3.score(rows, {**b, "method": "Graham, then Laplace update"}, pu(te), yt[te], pu(cb), yt[cb],
                         {"lam": lu.lam})
                log(f"  seed {seed} {tgt} n_T={nT} draw {d}: {time.time() - t:.0f}s lam={lu.lam}")
    return rows


if __name__ == "__main__":
    seeds = range(5)
    log = lambda s: print(s, flush=True)
    data, _ = pr.load_all("data", verbose=False)
    V = p3.load_variants(data)
    splits = pr.make_splits(data, seeds)
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    rows = done.to_dict("records")
    for seed in seeds:
        if len(done) and seed in set(done["seed"]):
            log(f"seed {seed} already done"); continue
        rows += run_seed(data, V, splits[seed], seed, log)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    log("done")
