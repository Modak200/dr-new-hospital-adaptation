"""Per-photo predictions of the APTOS-trained baseline (MAP and Laplace), 5 seeds, for Figure 2."""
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
    for m, f in [("MAP", lambda A: dr.softmax_np(st(A, True) @ lap.W.T)),
                 ("Laplace", lambda A: lap.sample_probs(st(A, True), S=200, seed=seed).mean(0))]:
        out[f"{seed}/{m}/thr"] = pr.threshold_at_spec(Y[va], pr.p_referable(f(X[va])))
        for s in pr.SITES:
            te = sp[s]["test"]
            out[f"{seed}/{m}/{s}/p"] = f(data[s][0][te]); out[f"{seed}/{m}/{s}/y"] = data[s][1][te]
    print("seed", seed, flush=True)
np.savez_compressed("results/fig2_preds.npz", **out)
