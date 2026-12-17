"""Knowing when to refer: uncertainty for diabetic retinopathy grading under site shift.

All models act on frozen RETFound features phi(x) in R^1024 (see notebooks/01).
NumPy is used for one time data prep, JAX for anything that is differentiated or jitted.

Methods (proposal Section 4):
  (a) MAP softmax regression, with and without temperature scaling   (L5, L13)
  (b) Laplace approximation of the softmax regression posterior      (L5 Sec 7, L7 Sec 7 and 9)
  (c) Deep ensemble of M small MLP heads                             (L12, L13)
plus split conformal prediction sets and a three way referral rule.
"""
import numpy as np
import pandas as pd
import scipy.optimize
import scipy.linalg
import jax
import jax.numpy as jnp
import optax
from sklearn.metrics import cohen_kappa_score, roc_auc_score

jax.config.update("jax_enable_x64", True)  # the Laplace log determinant needs float64

K = 5                     # grades 0..4
REFERABLE = 2             # grade >= 2 is referable DR
EPS = 1e-12


# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------
def load_features(data_dir, name):
    X = np.load(f"{data_dir}/X_{name}.npy").astype(np.float64)
    meta = pd.read_csv(f"{data_dir}/meta_{name}.csv")
    assert len(X) == len(meta), "features and metadata out of sync"
    return X, meta["grade"].values.astype(int), meta


def stratified_split(y, fracs, seed):
    """Split indices into len(fracs) groups, keeping the grade mix the same in each."""
    rng = np.random.default_rng(seed)
    groups = [[] for _ in fracs]
    cuts = np.cumsum(fracs)[:-1]
    for k in np.unique(y):
        idx = rng.permutation(np.where(y == k)[0])
        bounds = np.round(cuts * len(idx)).astype(int)
        for g, part in enumerate(np.split(idx, bounds)):
            groups[g].extend(part.tolist())
    return [np.sort(np.array(g)) for g in groups]


class Standardizer:
    """Fit on the source training split only, then apply everywhere."""
    def __init__(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
    def __call__(self, X, bias=False):
        Z = (X - self.mu) / self.sd
        return np.hstack([Z, np.ones((len(Z), 1))]) if bias else Z


# ----------------------------------------------------------------------------------
# (a) MAP softmax regression:  p(y=k | x, W) = softmax(W phi(x))_k,  p(W) = N(0, tau2 I)
# ----------------------------------------------------------------------------------
@jax.jit
def _neg_log_post(w, Phi, y, tau2):
    W = w.reshape(K, -1)
    logp = jax.nn.log_softmax(Phi @ W.T, axis=1)
    nll = -jnp.take_along_axis(logp, y[:, None], axis=1).sum()
    return nll + 0.5 * jnp.sum(w ** 2) / tau2     # likelihood term + prior term (weight decay)

_vg = jax.jit(jax.value_and_grad(_neg_log_post))


def fit_map(Phi, y, tau2, w0=None):
    """MAP estimate W_hat with L-BFGS. Phi already includes the bias column."""
    D = Phi.shape[1]
    w0 = np.zeros(K * D) if w0 is None else w0
    Phi_j, y_j = jnp.asarray(Phi), jnp.asarray(y)
    def f(w):
        v, g = _vg(jnp.asarray(w), Phi_j, y_j, tau2)
        return float(v), np.asarray(g, dtype=np.float64)
    res = scipy.optimize.minimize(f, w0, jac=True, method="L-BFGS-B",
                                  options={"maxiter": 2000, "gtol": 1e-6})
    return res.x.reshape(K, D)


def softmax_np(logits):
    z = logits - logits.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def fit_temperature(logits, y):
    """Temperature scaling (Guo et al. 2017): one scalar T fit on a held out split by NLL."""
    def nll(logT):
        p = softmax_np(logits / np.exp(logT))
        return -np.log(p[np.arange(len(y)), y] + EPS).mean()
    r = scipy.optimize.minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


# ----------------------------------------------------------------------------------
# (b) Laplace approximation:  p(W | D) ~ N(W_hat, H^{-1})
#     H = sum_i kron(diag(p_i) - p_i p_i^T, phi_i phi_i^T) + I / tau2
#     (multiclass version of the logistic regression Hessian in L5 Sec 7)
# ----------------------------------------------------------------------------------
def softmax_hessian(W, Phi, tau2):
    P = softmax_np(Phi @ W.T)                          # (N, K)
    N, D = Phi.shape
    H = np.zeros((K, D, K, D))
    for k in range(K):
        for l in range(k, K):
            a = P[:, k] * ((k == l) - P[:, l])         # entry (k, l) of diag(p) - p p^T
            blk = (Phi * a[:, None]).T @ Phi           # sum_i a_i phi_i phi_i^T
            H[k, :, l, :] = blk
            H[l, :, k, :] = blk.T
    H = H.reshape(K * D, K * D)
    H[np.diag_indices_from(H)] += 1.0 / tau2
    return H


def log_evidence(W, Phi, y, tau2, L):
    """Laplace approximation of the log marginal likelihood log p(D | tau2) (L7 Sec 7).
    log p(D|W_hat) + log p(W_hat) + (P/2) log 2pi - 1/2 log det H ; the 2pi terms cancel."""
    logp = np.log(softmax_np(Phi @ W.T)[np.arange(len(y)), y] + EPS).sum()
    P = W.size
    logdetH = 2 * np.log(np.diag(L)).sum()
    return logp - 0.5 * np.sum(W ** 2) / tau2 - 0.5 * P * np.log(tau2) - 0.5 * logdetH


class Laplace:
    """select='evidence': pick tau2 by the Laplace marginal likelihood (L7 Sec 7).
       select='val':      pick tau2 by predictive NLL on a held out split (common in practice)."""
    def __init__(self, tau2_grid=(1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0), select="evidence", verbose=False):
        self.tau2_grid, self.select, self.verbose = tau2_grid, select, verbose

    def fit(self, Phi, y, Phi_val=None, y_val=None):
        fits, w0 = [], None
        self.table = []
        for tau2 in self.tau2_grid:
            W = fit_map(Phi, y, tau2, w0)
            w0 = W.ravel()                                  # warm start the next tau2
            L = np.linalg.cholesky(softmax_hessian(W, Phi, tau2))
            ev = log_evidence(W, Phi, y, tau2, L)
            row = {"tau2": tau2, "log_evidence": ev}
            if Phi_val is not None:
                self.W, self.L = W, L
                p = self.sample_probs(Phi_val, S=100).mean(0)
                row["val_nll"] = -np.log(p[np.arange(len(y_val)), y_val] + EPS).mean()
            self.table.append(row)
            fits.append((W, L))
            if self.verbose:
                print("  " + "  ".join(f"{k}={v:.4g}" for k, v in row.items()))
        if self.select == "val":
            i = int(np.argmin([r["val_nll"] for r in self.table]))
        else:
            i = int(np.argmax([r["log_evidence"] for r in self.table]))
        self.tau2 = self.tau2_grid[i]
        self.W, self.L = fits[i]
        return self

    def sample_probs(self, Phi, S=200, seed=0):
        """Monte Carlo predictive: W^(s) = W_hat + L^{-T} z,  z ~ N(0, I)  so  Cov = H^{-1}."""
        rng = np.random.default_rng(seed)
        D = self.W.shape[1]
        Z = rng.standard_normal((K * D, S))
        E = scipy.linalg.solve_triangular(self.L.T, Z, lower=False)    # (K*D, S)
        E = E.T.reshape(S, K, D)
        logits = Phi @ self.W.T                                         # (N, K)
        logits = logits[None] + np.einsum("skd,nd->snk", E, Phi)        # (S, N, K)
        return softmax_np(logits)


# ----------------------------------------------------------------------------------
# (c) Deep ensemble of small MLP heads (He init, Adam, L2 weight decay, early stopping)
# ----------------------------------------------------------------------------------
def _init_mlp(key, D, Hd):
    k1, k2 = jax.random.split(key)
    return {"W1": jax.random.normal(k1, (D, Hd)) * jnp.sqrt(2.0 / D), "b1": jnp.zeros(Hd),
            "W2": jax.random.normal(k2, (Hd, K)) * jnp.sqrt(1.0 / Hd), "b2": jnp.zeros(K)}

def _mlp_logits(p, X):
    return jax.nn.relu(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]

def _mlp_nll(p, X, y):
    logp = jax.nn.log_softmax(_mlp_logits(p, X))
    return -jnp.take_along_axis(logp, y[:, None], axis=1).mean()


def train_mlp(X, y, Xval, yval, seed, hidden=256, lr=1e-3, wd=1e-3, epochs=100, bs=128):
    key = jax.random.PRNGKey(seed)
    params = _init_mlp(key, X.shape[1], hidden)
    opt = optax.adamw(lr, weight_decay=wd)
    state = opt.init(params)

    @jax.jit
    def step(params, state, xb, yb):
        loss, g = jax.value_and_grad(_mlp_nll)(params, xb, yb)
        upd, state = opt.update(g, state, params)
        return optax.apply_updates(params, upd), state, loss

    val_nll = jax.jit(_mlp_nll)
    X, y, Xval, yval = map(jnp.asarray, (X, y, Xval, yval))
    rng = np.random.default_rng(seed)
    best = (np.inf, params, 0)
    for ep in range(epochs):
        perm = rng.permutation(len(y))
        for i in range(0, len(y), bs):
            b = perm[i:i + bs]
            params, state, _ = step(params, state, X[b], y[b])
        v = float(val_nll(params, Xval, yval))
        if v < best[0]:
            best = (v, params, ep)
    return best[1], best[0], best[2]


class Ensemble:
    def __init__(self, M=5, **kw):
        self.M, self.kw = M, kw

    def fit(self, X, y, Xval, yval, seed=0):
        self.members, self.info = [], []
        for m in range(self.M):
            p, v, ep = train_mlp(X, y, Xval, yval, seed=1000 * seed + m, **self.kw)
            self.members.append(p)
            self.info.append({"member": m, "val_nll": v, "best_epoch": ep})
        return self

    def sample_probs(self, X):
        X = jnp.asarray(X)
        return np.stack([np.asarray(jax.nn.softmax(_mlp_logits(p, X))) for p in self.members])


# ----------------------------------------------------------------------------------
# Uncertainty split  H[p_bar] = E_theta H[p(y|x,theta)] + I(y; theta | x, D)   (L11 Sec 6.2)
# ----------------------------------------------------------------------------------
def entropy(p):
    return -(p * np.log(p + EPS)).sum(-1)

def uncertainty_split(prob_samples):
    """prob_samples: (S, N, K). Returns p_bar, total, aleatoric, epistemic (all per point)."""
    p_bar = prob_samples.mean(0)
    total = entropy(p_bar)
    alea = entropy(prob_samples).mean(0)
    return p_bar, total, alea, np.maximum(total - alea, 0.0)


# ----------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------
def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return out


def point_metrics(p, y):
    pred = p.argmax(1)
    return {"acc": (pred == y).mean(),
            "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
            "auroc_ref": roc_auc_score(y >= REFERABLE, p[:, REFERABLE:].sum(1)),
            "ece": ece(p, y),
            "nll": -np.log(p[np.arange(len(y)), y] + EPS).mean(),
            "mean_conf": p.max(1).mean()}


# ----------------------------------------------------------------------------------
# Split conformal prediction (Angelopoulos and Bates 2021), score s(x, y) = 1 - p_bar(y | x)
# ----------------------------------------------------------------------------------
def conformal_qhat(p_cal, y_cal, alpha):
    s = 1.0 - p_cal[np.arange(len(y_cal)), y_cal]
    n = len(s)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    return 1.0 if level > 1 else float(np.quantile(s, level, method="higher"))

def conformal_sets(p, qhat):
    return (1.0 - p) <= qhat                                      # (N, K) boolean


def decide(sets):
    """Three way rule. 0 = no referral, 1 = refer, 2 = specialist review (incl. empty set)."""
    low, high = sets[:, :REFERABLE].any(1), sets[:, REFERABLE:].any(1)
    d = np.full(len(sets), 2)
    d[low & ~high] = 0
    d[high & ~low] = 1
    return d


def set_metrics(sets, y):
    cover = sets[np.arange(len(y)), y]
    d = decide(sets)
    ref = y >= REFERABLE
    auto = d < 2
    out = {"coverage": cover.mean(), "set_size": sets.sum(1).mean(),
           "empty": (sets.sum(1) == 0).mean(), "auto_rate": auto.mean(),
           "auto_acc": ((d[auto] == 1) == ref[auto]).mean() if auto.any() else np.nan,
           # dangerous error: a referable patient told "no referral"
           "missed_referable": ((d == 0) & ref).sum() / max(ref.sum(), 1)}
    for k in range(K):
        out[f"cov_g{k}"] = cover[y == k].mean() if (y == k).any() else np.nan
    return out


def referral_curve(p, y, u, fracs=np.linspace(0, 0.5, 11)):
    """Send the most uncertain fraction r to a specialist; score the kept cases."""
    order = np.argsort(u)                                       # most certain first
    rows = []
    for r in fracs:
        keep = order[: int(round((1 - r) * len(y)))]
        pk, yk = p[keep], y[keep]
        ref = yk >= REFERABLE
        pred_ref = pk[:, REFERABLE:].sum(1) >= 0.5
        rows.append({"referred": r, "acc": (pk.argmax(1) == yk).mean(),
                     "sens_ref": pred_ref[ref].mean() if ref.any() else np.nan,
                     "ref_acc": (pred_ref == ref).mean()})
    return pd.DataFrame(rows)
