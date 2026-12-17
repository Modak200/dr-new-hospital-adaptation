"""Phase 0 protocol: duplicate handling, group-aware stratified splits, and the shared metrics.

See PROTOCOL.md for the rules in words. Everything here is NumPy (one time data prep).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_curve
import drref as dr

SITES = ["aptos", "messidor2", "ddr"]
SITE_NAMES = {"aptos": "APTOS", "messidor2": "Messidor-2", "ddr": "DDR"}
FRACS = (0.50, 0.15, 0.15, 0.20)            # train, val, cal, test
SPLIT_NAMES = ("train", "val", "cal", "test")
TWIN_COS = 0.999                            # exact duplicate
GROUP_COS = 0.98                            # near duplicate, kept in the same split


# ----------------------------------------------------------------------------------
# Duplicates
# ----------------------------------------------------------------------------------
def _unit_centered(X, mu, sd):
    Z = (X - mu) / sd
    return (Z / np.linalg.norm(Z, axis=1, keepdims=True)).astype(np.float32)


def _components(F, thr, block=2000):
    """Connected components of the graph 'cos(i, j) >= thr' (union find)."""
    parent = np.arange(len(F))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for s in range(0, len(F), block):
        S = F[s:s + block] @ F.T
        ii, jj = np.where(S >= thr)
        for i, j in zip(ii + s, jj):
            if i < j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(len(F))])


def clean_site(X, y, meta, mu, sd):
    """Exact twins: keep one copy, drop the set if grades disagree.
    Returns kept row indices into X, and a group id per kept row (near twins share a group)."""
    F = _unit_centered(X, mu, sd)
    twin = _components(F, TWIN_COS)
    keep, n_conflict_sets, n_dropped = [], 0, 0
    for root in np.unique(twin):
        members = np.where(twin == root)[0]
        if len(members) == 1:
            keep.append(members[0]); continue
        if len(np.unique(y[members])) > 1:
            n_conflict_sets += 1; n_dropped += len(members); continue
        keep.append(members.min()); n_dropped += len(members) - 1
    keep = np.sort(np.array(keep))
    group = _components(F[keep], GROUP_COS)
    report = {"n_raw": len(X), "n_kept": len(keep), "dropped": n_dropped,
              "conflicting_twin_sets": n_conflict_sets,
              "near_twin_groups": int((np.bincount(group) > 1).sum())}
    return keep, group, report


# ----------------------------------------------------------------------------------
# Splits: stratified by grade, whole groups go to one split
# ----------------------------------------------------------------------------------
def group_split(y, group, seed, fracs=FRACS):
    rng = np.random.default_rng(seed)
    gids = np.unique(group)
    g_grade = np.array([np.bincount(y[group == g]).argmax() for g in gids])   # majority grade
    g_size = np.array([(group == g).sum() for g in gids])
    assign = np.empty(len(gids), int)
    for k in np.unique(g_grade):
        idx = rng.permutation(np.where(g_grade == k)[0])
        cum = np.cumsum(g_size[idx]) / g_size[idx].sum()
        cuts = np.cumsum(fracs)[:-1]
        assign[idx] = np.searchsorted(cuts, cum - 1e-9, side="left")
    lookup = dict(zip(gids, assign))
    a = np.array([lookup[g] for g in group])
    return {name: np.where(a == i)[0] for i, name in enumerate(SPLIT_NAMES)}


def load_all(data_dir, verbose=True):
    """Loads every site, removes duplicates, returns dict site -> (X, y, meta, group)."""
    raw = {s: dr.load_features(data_dir, s) for s in SITES}
    allX = np.vstack([v[0] for v in raw.values()])
    mu, sd = allX.mean(0), allX.std(0) + 1e-6       # unlabeled statistics, only used for duplicates
    out, rows = {}, []
    for s, (X, y, meta) in raw.items():
        keep, group, rep = clean_site(X, y, meta, mu, sd)
        out[s] = (X[keep], y[keep], meta.iloc[keep].reset_index(drop=True).assign(raw_row=keep), group)
        rows.append({"site": SITE_NAMES[s], **rep})
    rep = pd.DataFrame(rows)
    if verbose:
        print(rep.to_string(index=False))
    return out, rep


def make_splits(data, seeds=range(5)):
    return {seed: {s: group_split(data[s][1], data[s][3], seed=1000 * seed + i)
                   for i, s in enumerate(SITES)} for seed in seeds}


# ----------------------------------------------------------------------------------
# Metrics shared by every model
# ----------------------------------------------------------------------------------
def p_referable(p):
    return p[:, dr.REFERABLE:].sum(1)


def sens_at_spec(y, score, spec=0.80):
    """ROC point: sensitivity at the first threshold reaching the target specificity."""
    fpr, tpr, _ = roc_curve(y >= dr.REFERABLE, score)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def threshold_at_spec(y, score, spec=0.80):
    """Threshold fixed on the training site's val split (the 'deployed' operating point)."""
    neg = np.sort(score[y < dr.REFERABLE])
    return float(neg[int(np.ceil(spec * len(neg))) - 1])


def deployed_sens_spec(y, score, thr):
    ref = y >= dr.REFERABLE
    pred = score > thr
    return float(pred[ref].mean()), float((~pred[~ref]).mean())


def gaussian_grade_probs(mu, var):
    """Turn a continuous grade prediction N(mu, var) into probabilities of grades 0..4."""
    s = np.sqrt(var)[:, None]
    edges = np.array([-np.inf, 0.5, 1.5, 2.5, 3.5, np.inf])
    cdf = norm.cdf((edges[None, :] - mu[:, None]) / s)
    return np.clip(np.diff(cdf, axis=1), 1e-12, 1.0)


def all_metrics(p, y, thr=None):
    m = dr.point_metrics(p, y)
    m["sens@spec80"] = sens_at_spec(y, p_referable(p))
    if thr is not None:
        m["deployed_sens"], m["deployed_spec"] = deployed_sens_spec(y, p_referable(p), thr)
    return m
