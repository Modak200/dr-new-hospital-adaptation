"""Phase 3: fixes at a new hospital, with no local labels and with n_T local labels.

Training site (low fidelity): APTOS. New sites (high fidelity): Messidor-2 and DDR.
Protocol E: the n_T local labels are drawn from the new site's train split and split 50/50
between adapting the model and calibrating the conformal sets. Evaluation on the new site's test split.

Methods
  no labels : Laplace (training site only), GP (training site only), CORAL + Laplace, EM grade mix + Laplace
  n_T labels: recalibrate only (Laplace), GP on local labels only, pooled GP, multi-fidelity GP,
              Laplace posterior update, ordinal with re-estimated cutoffs,
              choose a source model with local labels (menu below), then Laplace update the chosen one
Source-model menu (all linear softmax + Laplace on APTOS): plain, label smoothing 0.5, top 5 PCs removed,
  shortcut direction removed, and when the Colab features exist: Graham-harmonized photos, training with
  4 degraded copies per photo. Each is also scored at n_T = 0 ("Source: ...").
The choice uses only the adapt half of the local labels (predictive NLL), never the test split.
Output: results/phase3.csv (resumes from the last finished seed).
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
import drref as dr
import protocol as pr
import models as md

from sklearn.cluster import KMeans

SMOKE = os.environ.get("SMOKE") == "1"
# usage: python3 phase3.py [first_seed] [last_seed_exclusive]   e.g. 0 3 -> seeds 0, 1, 2
FIRST = int(sys.argv[1]) if len(sys.argv) > 2 else 0
LAST = int(sys.argv[2]) if len(sys.argv) > 2 else (int(sys.argv[1]) if len(sys.argv) > 1 else 5)
OUT = "results/phase3_smoke.csv" if SMOKE else f"results/phase3_s{FIRST}-{LAST - 1}.csv"
N_T = [100] if SMOKE else [25, 50, 100, 200, 500]
DRAWS = 1 if SMOKE else 2
SOURCE = "aptos"
TARGETS = ["messidor2"] if SMOKE else ["messidor2", "ddr"]


def load_variants(data, data_dir="data"):
    """Colab image-level features, reordered to the cleaned rows. Empty dict if not there yet."""
    V = {}
    if all(os.path.exists(f"{data_dir}/X_{s}_graham.npy") for s in pr.SITES):
        V["graham"] = {s: np.load(f"{data_dir}/X_{s}_graham.npy")[data[s][2].raw_row.values] for s in pr.SITES}
    if os.path.exists(f"{data_dir}/X_aptos_aug.npy"):
        V["aug"] = np.load(f"{data_dir}/X_aptos_aug.npy")[data[SOURCE][2].raw_row.values]
    return V


def source_menu(data, V, tr, seed, lap, st):
    """Candidate source models: name -> (phi(site, rows) design matrix with bias, Laplace posterior)."""
    Xs, ys = data[SOURCE][0], data[SOURCE][1]
    X = lambda s, i: data[s][0][i]
    add1 = lambda Z: np.hstack([Z, np.ones((len(Z), 1))])
    proj = lambda Z, Vp: Z - (Z @ Vp.T) @ Vp
    plain = lambda s, i: st(X(s, i), True)
    ones = np.ones(len(tr))
    menu = {"plain": (plain, lap),
            "label smoothing 0.5": (plain, md.fit_weighted_laplace(plain(SOURCE, tr), ys[tr], ones, lap.tau2, 0.5))}
    Ztr = st(Xs[tr])
    pca = PCA(50, random_state=seed).fit(Ztr)
    cl = KMeans(2, n_init=10, random_state=seed).fit(pca.transform(Ztr)[:, :2]).labels_
    u = Ztr[cl == 1].mean(0) - Ztr[cl == 0].mean(0)
    u /= np.linalg.norm(u)
    for name, Vp in [("top 5 PCs removed", pca.components_[:5]), ("shortcut direction removed", u[None])]:
        f = (lambda Vp: lambda s, i: add1(proj(st(X(s, i)), Vp)))(Vp)
        menu[name] = (f, md.fit_weighted_laplace(f(SOURCE, tr), ys[tr], ones, lap.tau2))
    if "graham" in V:
        G = V["graham"]
        stg = dr.Standardizer(G[SOURCE][tr])
        f = lambda s, i: stg(G[s][i], True)
        menu["Graham photos"] = (f, dr.Laplace().fit(f(SOURCE, tr), ys[tr]))
    if "aug" in V:
        A = V["aug"][tr]                                   # (n, 4, D) degraded copies of the training photos
        Xa = np.vstack([Xs[tr], A.reshape(-1, A.shape[-1])])
        ya = np.concatenate([ys[tr], np.repeat(ys[tr], A.shape[1])])
        menu["degraded copies"] = (plain, dr.Laplace().fit(st(Xa, True), ya))
    return menu


def score(rows, base, p, y, p_cal, y_cal, extra=None):
    q = dr.conformal_qhat(p_cal, y_cal, 0.1)
    sm = dr.set_metrics(dr.conformal_sets(p, q), y)
    rows.append({**base, **pr.all_metrics(p, y), "coverage": sm["coverage"], "set_size": sm["set_size"],
                 "missed_referable": sm["missed_referable"], "auto_rate": sm["auto_rate"],
                 "auto_acc": sm["auto_acc"], **(extra or {})})


def stratified_draw(y, n, rng):
    """n indices drawn uniformly at random from the local pool (a plain random sample, not stratified)."""
    idx = rng.permutation(len(y))[:n]
    return idx


def run_seed(data, sp, seed, log):
    rows = []
    rng = np.random.default_rng(7000 + seed)
    Xs, ys = data[SOURCE][0], data[SOURCE][1]
    tr, va, ca = sp[SOURCE]["train"], sp[SOURCE]["val"], sp[SOURCE]["cal"]
    st = dr.Standardizer(Xs[tr])

    t = time.time()
    lap = dr.Laplace().fit(st(Xs[tr], True), ys[tr], st(Xs[va], True), ys[va])
    lapP = lambda X: lap.sample_probs(st(X, True), S=200, seed=seed).mean(0)
    om = md.Ordinal(lap.tau2).fit(st(Xs[tr]), ys[tr])
    pca = PCA(256, random_state=seed).fit(st(Xs[tr]))
    Z = lambda X: pca.transform(st(X))
    gpL = md.GPGrade(seed=seed).fit(Z(Xs[tr]), ys[tr].astype(float))
    prior_src = np.bincount(ys[tr], minlength=5) / len(tr)
    menu = source_menu(data, VARIANTS, tr, seed, lap, st)
    log(f"seed {seed}: source models {time.time() - t:.0f}s (tau2={lap.tau2}, menu: {list(menu)})")

    for tgt in TARGETS:
        Xt, yt = data[tgt][0], data[tgt][1]
        pool, te = sp[tgt]["train"], sp[tgt]["test"]
        Xte, yte = Xt[te], yt[te]
        base = dict(seed=seed, source=pr.SITE_NAMES[SOURCE], target=pr.SITE_NAMES[tgt])

        # ---------- no local labels (conformal calibrated on the training site) ----------
        p_cal_src = lapP(Xs[ca])
        score(rows, {**base, "n_T": 0, "draw": 0, "method": "Laplace, training site only"},
              lapP(Xte), yte, p_cal_src, ys[ca])
        score(rows, {**base, "n_T": 0, "draw": 0, "method": "GP, training site only"},
              gpL.probs(Z(Xte)), yte, gpL.probs(Z(Xs[ca])), ys[ca])
        f_coral = md.coral(st(Xt[pool]), st(Xs[tr]))
        pc = lambda X: lap.sample_probs(np.hstack([f_coral(st(X)), np.ones((len(X), 1))]), S=200, seed=seed).mean(0)
        score(rows, {**base, "n_T": 0, "draw": 0, "method": "CORAL + Laplace"}, pc(Xte), yte, p_cal_src, ys[ca])
        adjust, pi = md.em_prior(lapP(Xt[pool]), prior_src)
        score(rows, {**base, "n_T": 0, "draw": 0, "method": "EM grade mix + Laplace"},
              adjust(lapP(Xte)), yte, p_cal_src, ys[ca], {"em_ref_share": float(pi[2:].sum())})

        for name, (f, L) in menu.items():
            pm = lambda i: L.sample_probs(f(tgt, i), S=200, seed=seed).mean(0)
            ps = L.sample_probs(f(SOURCE, ca), S=200, seed=seed).mean(0)
            score(rows, {**base, "n_T": 0, "draw": 0, "method": f"Source: {name}"}, pm(te), yte, ps, ys[ca])

        p_te_lap = lapP(Xte)
        Zte = Z(Xte)
        for nT in N_T:
            for d in range(DRAWS):
                t = time.time()
                idx = pool[stratified_draw(yt[pool], nT, rng)]
                half = nT // 2
                ad, cb = idx[:half], idx[half:]                     # adapt / calibrate
                b = {**base, "n_T": nT, "draw": d}
                # recalibrate only: source model, conformal on all n_T local labels (no adapting)
                score(rows, {**b, "method": "Recalibrate only (Laplace)"}, p_te_lap, yte, lapP(Xt[idx]), yt[idx])
                # GP on local labels only
                gpT = md.GPGrade(seed=seed, n_hyper=half).fit(Z(Xt[ad]), yt[ad].astype(float))
                score(rows, {**b, "method": "GP, local labels only"}, gpT.probs(Zte), yte, gpT.probs(Z(Xt[cb])), yt[cb])
                # pooled GP: training-site hyperparameters, condition on both sites as if one site
                gpP = md.GPGrade(seed=seed); gpP.theta, gpP.m = gpL.theta, gpL.m
                gpP.condition(np.vstack([Z(Xs[tr]), Z(Xt[ad])]), np.concatenate([ys[tr], yt[ad]]).astype(float))
                score(rows, {**b, "method": "GP, pooled"}, gpP.probs(Zte), yte, gpP.probs(Z(Xt[cb])), yt[cb])
                # multi-fidelity GP
                mf = md.MultiFidelityGP(gpL).fit(Z(Xt[ad]), yt[ad].astype(float))
                score(rows, {**b, "method": "Multi-fidelity GP"}, mf.probs(Zte), yte, mf.probs(Z(Xt[cb])), yt[cb],
                      mf.summary())
                # Laplace posterior update (training-site posterior as the prior)
                lu = md.LaplaceUpdate(lap).fit(st(Xt[ad], True), yt[ad])
                pu = lambda X: lu.sample_probs(st(X, True), S=200, seed=seed).mean(0)
                score(rows, {**b, "method": "Laplace update"}, pu(Xte), yte, pu(Xt[cb]), yt[cb], {"lam": lu.lam})
                # local labels choose the source model (NLL on the adapt half), then Laplace update the chosen one
                nll = {}
                for name, (f, L) in menu.items():
                    pa = L.sample_probs(f(tgt, ad), S=100, seed=seed).mean(0)
                    nll[name] = float(-np.log(pa[np.arange(len(ad)), yt[ad]] + 1e-12).mean())
                pick = min(nll, key=nll.get)
                f, L = menu[pick]
                pc_ = lambda i: L.sample_probs(f(tgt, i), S=200, seed=seed).mean(0)
                score(rows, {**b, "method": "Choose source model"}, pc_(te), yte, pc_(cb), yt[cb], {"picked": pick})
                lu2 = lu if pick == "plain" else md.LaplaceUpdate(L).fit(f(tgt, ad), yt[ad])
                pu2 = lambda i: lu2.sample_probs(f(tgt, i), S=200, seed=seed).mean(0)
                score(rows, {**b, "method": "Choose, then Laplace update"}, pu2(te), yte, pu2(cb), yt[cb],
                      {"picked": pick, "lam": lu2.lam})
                # ordinal with re-estimated cutoffs
                om2, cuts = md.refit_cutoffs(om, st(Xt[ad]), yt[ad])
                po = lambda X: md.ordinal_probs_point(om2, st(X))
                score(rows, {**b, "method": "Ordinal, refit cutoffs"}, po(Xte), yte, po(Xt[cb]), yt[cb],
                      {"cutoffs": str(np.round(cuts, 2).tolist())})
                log(f"  seed {seed} {tgt} n_T={nT} draw {d}: {time.time() - t:.0f}s rho={mf.rho:.2f} lam={lu.lam} picked={pick}")
    return rows


if __name__ == "__main__":
    seeds = range(FIRST, LAST)
    log = lambda s: print(s, flush=True)
    data, _ = pr.load_all("data", verbose=False)
    VARIANTS = load_variants(data)
    log(f"Colab variants found: {list(VARIANTS) or 'none'}")
    splits = pr.make_splits(data, seeds)
    os.makedirs("results", exist_ok=True)
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    rows = done.to_dict("records")
    for seed in seeds:
        if len(done) and seed in set(done["seed"]):
            log(f"seed {seed} already done"); continue
        rows += run_seed(data, splits[seed], seed, log)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    log("done")
