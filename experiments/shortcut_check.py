"""APTOS photo-cluster shortcut: k-means (k=2) on the first 2 principal components of the APTOS training features.
Reports cluster sizes, referable rate per cluster, AUROC of cluster membership alone, and the AUROC of a
Messidor-2-trained model on APTOS test photos, pooled and within each cluster (Simpson's paradox check)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _HERE]   # shared modules in src/, sibling scripts
_os.chdir(_ROOT)                                         # data/, results/, figures/ are relative to the code root
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import drref as dr
import protocol as pr

data, _ = pr.load_all("data", verbose=False)
splits = pr.make_splits(data, range(5))
for seed in range(5):
    sp = splits[seed]
    Xa, ya = data["aptos"][0], data["aptos"][1]
    tra, te = sp["aptos"]["train"], sp["aptos"]["test"]
    Z = dr.Standardizer(Xa[tra])(Xa)
    pca = PCA(50, random_state=seed).fit(Z[tra])
    c = KMeans(2, n_init=10, random_state=seed).fit(pca.transform(Z[tra])[:, :2]).predict(pca.transform(Z)[:, :2])
    r = ya[te] >= 2
    Xm, ym = data["messidor2"][0], data["messidor2"][1]
    trm = sp["messidor2"]["train"]
    stm = dr.Standardizer(Xm[trm])
    W = dr.fit_map(stm(Xm[trm], True), ym[trm], 0.01)
    s = dr.softmax_np(stm(Xa[te], True) @ W.T)[:, 2:].sum(1)
    au_c = roc_auc_score(r, c[te]); au_c = max(au_c, 1 - au_c)
    print(f"seed {seed}: sizes {np.bincount(c)}, referable {[round(float((ya[c == k] >= 2).mean()), 2) for k in (0, 1)]}, "
          f"cluster-only AUROC {au_c:.2f}, Messidor-2 model on APTOS pooled {roc_auc_score(r, s):.2f}, "
          f"within {[round(roc_auc_score(r[c[te] == k], s[c[te] == k]), 2) for k in (0, 1)]}")
