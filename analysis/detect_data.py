"""Per-photo uncertainty of the APTOS-trained Laplace model at every site's test split, 5 seeds.
Saves p_bar, total / aleatoric / epistemic (mutual information) uncertainty and grades (L11 Sec 6.2)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _HERE]   # shared modules in src/, sibling scripts
_os.chdir(_ROOT)                                         # data/, results/, figures/ are relative to the code root
import numpy as np, drref as dr, protocol as pr
data, _ = pr.load_all("data", verbose=False); splits = pr.make_splits(data)
out = {}
for seed in range(5):
    sp = splits[seed]; X, Y = data["aptos"][0], data["aptos"][1]
    tr, va = sp["aptos"]["train"], sp["aptos"]["val"]; st = dr.Standardizer(X[tr])
    lap = dr.Laplace().fit(st(X[tr], True), Y[tr], st(X[va], True), Y[va])
    for s in pr.SITES:
        te = sp[s]["test"]
        p, tot, alea, epi = dr.uncertainty_split(lap.sample_probs(st(data[s][0][te], True), S=200, seed=seed))
        for k, v in dict(p=p, total=tot, alea=alea, epi=epi, y=data[s][1][te]).items():
            out[f"{seed}/{s}/{k}"] = v
    print("seed", seed, flush=True)
np.savez_compressed("results/detect.npz", **out)
