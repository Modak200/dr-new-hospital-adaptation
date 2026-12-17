"""Phase 1a: is the failure about the training data?

Same model everywhere (softmax regression, MAP and Laplace, tau2 by evidence), locked splits.
1. Transfer matrix: train on all training photos of one site, test on every site.
2. Two sites -> third: single sites and mixes at a matched size N, plus the full mix.
Output: results/phase1a.csv (one row per seed x training set x method x test site).
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _HERE]   # shared modules in src/, sibling scripts
_os.chdir(_ROOT)                                         # data/, results/, figures/ are relative to the code root
import sys, time
import numpy as np
import pandas as pd
import drref as dr
import protocol as pr

N_MATCH = 868          # size of Messidor-2's training split (the smallest)


def subsample(y, idx, n, rng):
    """Stratified subsample of n indices from idx (keeps the grade mix)."""
    if n >= len(idx):
        return idx
    out = []
    for k in np.unique(y[idx]):
        pool = idx[y[idx] == k]
        take = int(round(n * len(pool) / len(idx)))
        out.append(rng.choice(pool, min(take, len(pool)), replace=False))
    return np.sort(np.concatenate(out))


def training_sets(data, sp, seed):
    rng = np.random.default_rng(500 + seed)
    y = {s: data[s][1] for s in pr.SITES}
    sets = []
    for s in pr.SITES:                                   # 1. transfer matrix (all photos)
        sets.append(("full", [s], {s: sp[s]["train"]}))
    for s in pr.SITES:                                   # 2a. single site at N
        sets.append(("single_N", [s], {s: subsample(y[s], sp[s]["train"], N_MATCH, rng)}))
    pairs = [("aptos", "messidor2"), ("aptos", "ddr"), ("messidor2", "ddr")]
    for a, b in pairs:                                   # 2b. equal mix at N, 2c. full mix
        sets.append(("mix_N", [a, b], {a: subsample(y[a], sp[a]["train"], N_MATCH // 2, rng),
                                       b: subsample(y[b], sp[b]["train"], N_MATCH // 2, rng)}))
        sets.append(("mix_full", [a, b], {a: sp[a]["train"], b: sp[b]["train"]}))
    return sets


def stack(data, parts):
    X = np.vstack([data[s][0][i] for s, i in parts.items()])
    y = np.concatenate([data[s][1][i] for s, i in parts.items()])
    return X, y


def run_seed(data, sp, seed, log):
    rows = []
    for kind, train_sites, parts in training_sets(data, sp, seed):
        t = time.time()
        Xtr, ytr = stack(data, parts)
        Xva, yva = stack(data, {s: sp[s]["val"] for s in train_sites})
        Xca, yca = stack(data, {s: sp[s]["cal"] for s in train_sites})
        st = dr.Standardizer(Xtr)
        lap = dr.Laplace().fit(st(Xtr, True), ytr, st(Xva, True), yva)
        preds = {}
        for name, X in [("val", Xva), ("cal", Xca)] + [(s, data[s][0][sp[s]["test"]]) for s in pr.SITES]:
            P = st(X, True)
            preds[("MAP", name)] = dr.softmax_np(P @ lap.W.T)
            preds[("Laplace", name)] = lap.sample_probs(P, S=200, seed=seed).mean(0)
        for m in ["MAP", "Laplace"]:
            thr = pr.threshold_at_spec(yva, pr.p_referable(preds[(m, "val")]))
            q = dr.conformal_qhat(preds[(m, "cal")], yca, 0.1)
            for s in pr.SITES:
                y = data[s][1][sp[s]["test"]]
                p = preds[(m, s)]
                sm = dr.set_metrics(dr.conformal_sets(p, q), y)
                rows.append({"seed": seed, "kind": kind,
                             "train": "+".join(pr.SITE_NAMES[x] for x in train_sites),
                             "n_train": len(ytr), "tau2": lap.tau2, "method": m,
                             "test": pr.SITE_NAMES[s], "in_site": s in train_sites,
                             **pr.all_metrics(p, y, thr),
                             "coverage": sm["coverage"], "set_size": sm["set_size"],
                             "missed_referable": sm["missed_referable"], "auto_rate": sm["auto_rate"]})
        log(f"seed {seed} {kind:8s} {'+'.join(train_sites):18s} n={len(ytr):5d} tau2={lap.tau2:g} {time.time() - t:.0f}s")
    return rows


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
    data, _ = pr.load_all("data", verbose=False)
    splits = pr.make_splits(data, seeds)
    log = lambda s: print(s, flush=True)
    rows = []
    for seed in seeds:
        rows += run_seed(data, splits[seed], seed, log)
        pd.DataFrame(rows).to_csv("results/phase1a.csv", index=False)   # save as we go
    log("done")
