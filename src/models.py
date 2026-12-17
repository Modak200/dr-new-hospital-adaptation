"""Phase 1c/1d models on frozen RETFound features. JAX for everything differentiated.

- MLP heads of any depth (optionally residual + LayerNorm + dropout), early stopping on val NLL
- GP regression on the grade (RBF with ARD on PCA inputs), exact, hyperparameters by marginal likelihood
- Weighted softmax regression with a Laplace posterior (class balancing, shortcut reweighting)
- Ordinal (cumulative logit) regression with shared or site-specific cutoffs, with a Laplace posterior
"""
import numpy as np
import scipy.optimize
import scipy.linalg
import jax.flatten_util
import jax
import jax.numpy as jnp
import optax
import drref as dr
import protocol as pr

jax.config.update("jax_enable_x64", True)
K = 5


# ----------------------------------------------------------------------------------
# MLP heads
# ----------------------------------------------------------------------------------
def init_mlp(key, D, width, depth, residual):
    keys = jax.random.split(key, depth + 1)
    p = {"W_in": jax.random.normal(keys[0], (D, width)) * jnp.sqrt(2.0 / D), "b_in": jnp.zeros(width)}
    for i in range(1, depth):
        p[f"W{i}"] = jax.random.normal(keys[i], (width, width)) * jnp.sqrt(2.0 / width) * (0.5 if residual else 1.0)
        p[f"b{i}"] = jnp.zeros(width)
        if residual:
            p[f"g{i}"], p[f"be{i}"] = jnp.ones(width), jnp.zeros(width)
    p["W_out"] = jax.random.normal(keys[-1], (width, K)) * jnp.sqrt(1.0 / width)
    p["b_out"] = jnp.zeros(K)
    return p


def mlp_logits(p, X, depth, residual, dropout=0.0, key=None, train=False):
    h = jax.nn.relu(X @ p["W_in"] + p["b_in"])
    for i in range(1, depth):
        if train and dropout > 0:
            key, sub = jax.random.split(key)
            h = h * jax.random.bernoulli(sub, 1 - dropout, h.shape) / (1 - dropout)
        if residual:
            z = (h - h.mean(-1, keepdims=True)) / (h.std(-1, keepdims=True) + 1e-5) * p[f"g{i}"] + p[f"be{i}"]
            h = h + jax.nn.relu(z @ p[f"W{i}"] + p[f"b{i}"])
        else:
            h = jax.nn.relu(h @ p[f"W{i}"] + p[f"b{i}"])
    return h @ p["W_out"] + p["b_out"]


def train_mlp(X, y, Xv, yv, seed, width=256, depth=1, residual=False, dropout=0.0, wd=1e-3,
              lr=1e-3, epochs=200, patience=15, bs=128, input_dropout=0.0):
    key = jax.random.PRNGKey(seed)
    p = init_mlp(key, X.shape[1], width, depth, residual)
    opt = optax.adamw(lr, weight_decay=wd)
    st = opt.init(p)

    def loss(p, xb, yb, k):
        if input_dropout > 0:
            k, sub = jax.random.split(k)
            xb = xb * jax.random.bernoulli(sub, 1 - input_dropout, xb.shape) / (1 - input_dropout)
        lp = jax.nn.log_softmax(mlp_logits(p, xb, depth, residual, dropout, k, True))
        return -jnp.take_along_axis(lp, yb[:, None], 1).mean()

    @jax.jit
    def step(p, st, xb, yb, k):
        l, g = jax.value_and_grad(loss)(p, xb, yb, k)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st

    @jax.jit
    def vnll(p):
        lp = jax.nn.log_softmax(mlp_logits(p, Xv, depth, residual))
        return -jnp.take_along_axis(lp, yv[:, None], 1).mean()

    X, y, Xv, yv = map(jnp.asarray, (X, y, Xv, yv))
    rng = np.random.default_rng(seed)
    best, bad = (np.inf, p, 0), 0
    for ep in range(epochs):
        perm = rng.permutation(len(y))
        for i in range(0, len(y), bs):
            key, sub = jax.random.split(key)
            b = perm[i:i + bs]
            p, st = step(p, st, X[b], y[b], sub)
        v = float(vnll(p))
        if v < best[0] - 1e-4:
            best, bad = (v, p, ep), 0
        else:
            bad += 1
            if bad >= patience:
                break
    cfg = dict(depth=depth, residual=residual)
    return best[1], best[0], best[2], cfg


def mlp_probs(p, X, cfg):
    return np.asarray(jax.nn.softmax(mlp_logits(p, jnp.asarray(X), cfg["depth"], cfg["residual"])))


def tune_mlp(X, y, Xv, yv, seed, grid):
    """Pick the config with the lowest val NLL (protocol C)."""
    best = None
    for g in grid:
        p, v, ep, cfg = train_mlp(X, y, Xv, yv, seed, **g)
        if best is None or v < best[1]:
            best = (p, v, ep, cfg, g)
    return best


# ----------------------------------------------------------------------------------
# GP regression on the grade (L8, L9): RBF kernel with ARD, constant mean, Gaussian noise
# ----------------------------------------------------------------------------------
def _rbf(X1, X2, log_ell, log_sf):
    A, B = X1 / jnp.exp(log_ell), X2 / jnp.exp(log_ell)
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return jnp.exp(2 * log_sf) * jnp.exp(-0.5 * jnp.maximum(d2, 0.0))


def kernel(theta, A, B):
    """RBF with ARD on the first len(log_ell) inputs, plus a linear term a^2 <x, x'>/d if 'log_a' is set."""
    r = len(theta["log_ell"])
    Kab = _rbf(A[:, :r], B[:, :r], theta["log_ell"], theta["log_sf"])
    if "log_a" in theta:
        Kab = Kab + jnp.exp(2 * theta["log_a"]) * (A @ B.T) / A.shape[1]
    return Kab


def kernel_diag(theta, A):
    v = jnp.full(len(A), jnp.exp(2 * theta["log_sf"]))
    if "log_a" in theta:
        v = v + jnp.exp(2 * theta["log_a"]) * (A ** 2).sum(1) / A.shape[1]
    return v


def _nlml(theta, X, y):
    log_sn = theta["log_sn"]
    Kxx = kernel(theta, X, X) + (jnp.exp(2 * log_sn) + 1e-6) * jnp.eye(len(X))
    L = jnp.linalg.cholesky(Kxx)
    a = jax.scipy.linalg.cho_solve((L, True), y)
    return 0.5 * y @ a + jnp.log(jnp.diag(L)).sum() + 0.5 * len(y) * jnp.log(2 * jnp.pi)


class GPGrade:
    """linear=True: kernel = RBF(first 64 inputs) + linear(all inputs), for PCA-256 inputs."""
    def __init__(self, n_hyper=1500, iters=150, seed=0, linear=True, n_rbf=64):
        self.n_hyper, self.iters, self.seed, self.linear, self.n_rbf = n_hyper, iters, seed, linear, n_rbf

    def fit(self, Z, y):
        rng = np.random.default_rng(self.seed)
        self.m = float(y.mean())
        yc = y - self.m
        idx = rng.choice(len(Z), min(self.n_hyper, len(Z)), replace=False)
        Zh, yh = jnp.asarray(Z[idx]), jnp.asarray(yc[idx])
        r = min(self.n_rbf, Z.shape[1]) if self.linear else Z.shape[1]
        theta = {"log_ell": jnp.full(r, np.log(np.sqrt(r))), "log_sf": jnp.array(0.0), "log_sn": jnp.array(np.log(0.7))}
        if self.linear:
            theta["log_a"], theta["log_sf"] = jnp.array(0.0), jnp.array(-1.0)
        flat, unravel = jax.flatten_util.ravel_pytree(theta)
        _vg = jax.jit(jax.value_and_grad(lambda f, Z_, y_: _nlml(unravel(f), Z_, y_)))   # data as arguments, not constants
        vg = lambda f: _vg(f, Zh, yh)
        res = scipy.optimize.minimize(lambda f: tuple(np.asarray(t, dtype=np.float64) for t in vg(jnp.asarray(f))),
                                      np.asarray(flat), jac=True, method="L-BFGS-B",
                                      options={"maxiter": self.iters})
        self.theta = unravel(jnp.asarray(res.x))
        t = self.theta
        self.Z = jnp.asarray(Z)
        Kxx = kernel(t, self.Z, self.Z) + (jnp.exp(2 * t["log_sn"]) + 1e-6) * jnp.eye(len(Z))
        self.L = jnp.linalg.cholesky(Kxx)
        self.alpha = jax.scipy.linalg.cho_solve((self.L, True), jnp.asarray(yc))
        return self

    def condition(self, Z, y):
        """Keep the hyperparameters, condition on new data (used by the pooled GP)."""
        t = self.theta
        self.Z = jnp.asarray(Z)
        Kxx = kernel(t, self.Z, self.Z) + (jnp.exp(2 * t["log_sn"]) + 1e-6) * jnp.eye(len(Z))
        self.L = jnp.linalg.cholesky(Kxx)
        self.alpha = jax.scipy.linalg.cho_solve((self.L, True), jnp.asarray(y - self.m))
        return self

    def predict(self, Zs, block=2000):
        t = self.theta
        mus, vs = [], []
        for i in range(0, len(Zs), block):
            Zb = jnp.asarray(Zs[i:i + block])
            Ks = kernel(t, Zb, self.Z)
            V = jax.scipy.linalg.solve_triangular(self.L, Ks.T, lower=True)
            mus.append(np.asarray(Ks @ self.alpha) + self.m)
            vs.append(np.asarray(kernel_diag(t, Zb) - (V ** 2).sum(0) + jnp.exp(2 * t["log_sn"])))
        return np.concatenate(mus), np.maximum(np.concatenate(vs), 1e-6)

    def probs(self, Zs):
        mu, var = self.predict(Zs)
        return pr.gaussian_grade_probs(mu, var)


# ----------------------------------------------------------------------------------
# Weighted softmax regression + Laplace (class balancing, shortcut reweighting)
# ----------------------------------------------------------------------------------
@jax.jit
def _wnlp(w, Phi, y, wts, tau2):
    W = w.reshape(K, -1)
    lp = jax.nn.log_softmax(Phi @ W.T, axis=1)
    return -(wts * jnp.take_along_axis(lp, y[:, None], 1)[:, 0]).sum() + 0.5 * jnp.sum(w ** 2) / tau2

_wvg = jax.jit(jax.value_and_grad(_wnlp))


def fit_weighted_laplace(Phi, y, wts, tau2, smoothing=0.0):
    """MAP with per sample weights (and optional label smoothing), then the weighted Hessian."""
    D = Phi.shape[1]
    Pj, yj, wj = jnp.asarray(Phi), jnp.asarray(y), jnp.asarray(wts)
    if smoothing > 0:
        T = jnp.full((len(y), K), smoothing / K).at[jnp.arange(len(y)), yj].add(1 - smoothing)
        f = jax.jit(jax.value_and_grad(lambda w: -(wj[:, None] * T * jax.nn.log_softmax(Pj @ w.reshape(K, -1).T, 1)).sum()
                                       + 0.5 * jnp.sum(w ** 2) / tau2))
    else:
        f = lambda w: _wvg(w, Pj, yj, wj, tau2)
    res = scipy.optimize.minimize(lambda w: tuple(np.asarray(t, dtype=np.float64) for t in f(jnp.asarray(w))),
                                  np.zeros(K * D), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    W = res.x.reshape(K, D)
    P = dr.softmax_np(Phi @ W.T)
    H = np.zeros((K, D, K, D))
    for k in range(K):
        for l in range(k, K):
            a = wts * P[:, k] * ((k == l) - P[:, l])
            blk = (Phi * a[:, None]).T @ Phi
            H[k, :, l, :] = blk
            H[l, :, k, :] = blk.T
    H = H.reshape(K * D, K * D)
    H[np.diag_indices_from(H)] += 1.0 / tau2
    lap = dr.Laplace()
    lap.W, lap.L, lap.tau2 = W, np.linalg.cholesky(H), tau2
    return lap


def class_balanced_weights(y):
    f = np.bincount(y, minlength=K) / len(y)
    w = 1.0 / (K * f[y])
    return w / w.mean()


def shortcut_weights(y, cluster):
    """w = P(y) / P(y | cluster): in the weighted data, grade no longer depends on the photo cluster."""
    py = np.bincount(y, minlength=K) / len(y)
    w = np.empty(len(y))
    for c in np.unique(cluster):
        m = cluster == c
        pyc = np.bincount(y[m], minlength=K) / m.sum()
        w[m] = py[y[m]] / np.maximum(pyc[y[m]], 1e-6)
    return w / w.mean()


# ----------------------------------------------------------------------------------
# Ordinal (cumulative logit) regression with shared or site specific cutoffs + Laplace
#   P(y <= k | x, site) = sigma(c_{site,k} - s(x)),  s(x) = w^T phi(x)
# ----------------------------------------------------------------------------------
def _cuts(raw):                 # raw (S, 4) -> increasing cutoffs (S, 4)
    return raw[:, :1] + jnp.concatenate([jnp.zeros((raw.shape[0], 1)), jnp.cumsum(jax.nn.softplus(raw[:, 1:]), 1)], 1)


def _ord_probs(s, cuts):        # s (N,), cuts (N, 4) -> (N, 5)
    cdf = jax.nn.sigmoid(cuts - s[:, None])
    cdf = jnp.concatenate([jnp.zeros((len(s), 1)), cdf, jnp.ones((len(s), 1))], 1)
    return jnp.clip(jnp.diff(cdf, axis=1), 1e-12, 1.0)


class Ordinal:
    def __init__(self, tau2, n_sites=1):
        self.tau2, self.S = tau2, n_sites

    def _unpack(self, f):
        D = self.D
        return f[:D], f[D:].reshape(self.S, 4)

    def _nlp(self, f, Phi, y, site):
        w, raw = self._unpack(f)
        p = _ord_probs(Phi @ w, _cuts(raw)[site])
        return -jnp.log(jnp.take_along_axis(p, y[:, None], 1)).sum() + 0.5 * jnp.sum(w ** 2) / self.tau2 \
            + 0.5 * jnp.sum(raw ** 2) / 100.0

    def fit(self, Phi, y, site=None):
        self.D = Phi.shape[1]
        site = np.zeros(len(y), int) if site is None else site
        Pj, yj, sj = jnp.asarray(Phi), jnp.asarray(y), jnp.asarray(site)
        obj = jax.jit(lambda f: self._nlp(f, Pj, yj, sj))
        vg = jax.jit(jax.value_and_grad(obj))
        f0 = np.concatenate([np.zeros(self.D), np.tile([-0.5, 0.0, 0.0, 0.0], self.S)])
        res = scipy.optimize.minimize(lambda f: tuple(np.asarray(t, dtype=np.float64) for t in vg(jnp.asarray(f))),
                                      f0, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
        self.f = res.x
        H = np.asarray(jax.hessian(obj)(jnp.asarray(self.f)))
        H = 0.5 * (H + H.T) + 1e-8 * np.eye(len(H))
        self.L = np.linalg.cholesky(H)
        return self

    def sample_probs(self, Phi, site=None, S=200, seed=0):
        """site=None: an unseen site, so the cutoffs are averaged over the training sites."""
        rng = np.random.default_rng(seed)
        E = scipy.linalg.solve_triangular(self.L.T, rng.standard_normal((len(self.f), S)), lower=False).T
        F = self.f[None] + E
        out = []
        for f in F:
            w, raw = self._unpack(jnp.asarray(f))
            cuts = _cuts(raw)
            c = jnp.tile(cuts.mean(0), (len(Phi), 1)) if site is None else cuts[site]
            out.append(np.asarray(_ord_probs(jnp.asarray(Phi) @ w, c)))
        return np.stack(out)

    def cutoffs(self):
        return np.asarray(_cuts(jnp.asarray(self.f[self.D:].reshape(self.S, 4))))


# ----------------------------------------------------------------------------------
# Multi-fidelity GP (L10): f_H(x) = rho * f_L(x) + delta(x)
#   Recursive scheme (L10 Sec 5.2): f_L = GP fit on the training site (low fidelity);
#   delta = GP fit on the residuals y_H - rho * mu_L(X_H) of the n local labels, rho learned
#   with delta's hyperparameters by maximizing delta's marginal likelihood.
#   Designs are not nested (new-site photos are not training-site photos), so the scheme is an
#   approximation; we propagate f_L's variance: Var_H(x) = rho^2 v_L(x) + v_delta(x).
# ----------------------------------------------------------------------------------
KERNEL_KEYS = ("log_ell", "log_sf", "log_sn", "log_a")


def _nlml_delta(theta, X, yH, muL):
    r = yH - theta["rho"] * muL
    return _nlml({k: theta[k] for k in KERNEL_KEYS if k in theta}, X, r - theta["m"])


class MultiFidelityGP:
    def __init__(self, gp_low, iters=200):
        self.low, self.iters = gp_low, iters

    def fit(self, ZH, yH):
        muL, _ = self.low.predict(ZH)
        d = ZH.shape[1]
        ell0 = np.asarray(self.low.theta["log_ell"])          # start delta's length scales at f_L's
        theta = {"log_ell": jnp.asarray(ell0), "log_sf": jnp.array(np.log(0.5)), "log_sn": jnp.array(np.log(0.5)),
                 "rho": jnp.array(1.0), "m": jnp.array(0.0)}
        if "log_a" in self.low.theta:
            theta["log_a"] = jnp.array(np.log(0.3))
        flat, unravel = jax.flatten_util.ravel_pytree(theta)
        Xj, yj, mj = jnp.asarray(ZH), jnp.asarray(yH), jnp.asarray(muL)
        _vg = jax.jit(jax.value_and_grad(lambda f, X_, y_, m_, e_: _nlml_delta(unravel(f), X_, y_, m_)
                                         + 0.5 * jnp.sum((unravel(f)["log_ell"] - e_) ** 2)))
        vg = lambda f: _vg(f, Xj, yj, mj, jnp.asarray(ell0))
        res = scipy.optimize.minimize(lambda f: tuple(np.asarray(t, dtype=np.float64) for t in vg(jnp.asarray(f))),
                                      np.asarray(flat), jac=True, method="L-BFGS-B", options={"maxiter": self.iters})
        self.theta = unravel(jnp.asarray(res.x))
        t = self.theta
        self.rho = float(t["rho"])
        self.delta = GPGrade()
        self.delta.theta = {k: t[k] for k in KERNEL_KEYS if k in t}
        self.delta.m = float(t["m"])
        self.delta.Z = Xj
        r = yH - self.rho * muL - self.delta.m
        Kxx = kernel(self.delta.theta, Xj, Xj) + (jnp.exp(2 * t["log_sn"]) + 1e-6) * jnp.eye(len(yH))
        self.delta.L = jnp.linalg.cholesky(Kxx)
        self.delta.alpha = jax.scipy.linalg.cho_solve((self.delta.L, True), jnp.asarray(r))
        return self

    def predict(self, Zs):
        muL, vL = self.low.predict(Zs)
        muD, vD = self.delta.predict(Zs)
        return self.rho * muL + muD, self.rho ** 2 * vL + vD

    def probs(self, Zs):
        mu, var = self.predict(Zs)
        return pr.gaussian_grade_probs(mu, var)

    def summary(self):
        t = self.theta
        return {"rho": self.rho, "delta_sf": float(jnp.exp(t["log_sf"])), "delta_sn": float(jnp.exp(t["log_sn"]))}


# ----------------------------------------------------------------------------------
# Softmax Laplace posterior update: the training-site posterior N(W_src, (lam H_src)^-1) is the
# prior for the new site; lam (how much to trust the old site) chosen by the new site's evidence.
# ----------------------------------------------------------------------------------
class LaplaceUpdate:
    def __init__(self, lap_src, lams=(1.0, 0.3, 0.1, 0.03, 0.01)):
        self.src, self.lams = lap_src, lams

    def fit(self, Phi, y):
        Ws, Ls = self.src.W, self.src.L
        w0 = Ws.ravel()
        Hs = Ls @ Ls.T
        best = None
        for lam in self.lams:
            Hp = lam * Hs
            def f(w):
                W = w.reshape(K, -1)
                P = dr.softmax_np(Phi @ W.T)
                nll = -np.log(P[np.arange(len(y)), y] + dr.EPS).sum()
                dw = w - w0
                G = ((P - np.eye(K)[y]).T @ Phi).ravel() + Hp @ dw
                return nll + 0.5 * dw @ Hp @ dw, G
            res = scipy.optimize.minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
            W = res.x.reshape(K, -1)
            Hlik = dr.softmax_hessian(W, Phi, np.inf)          # likelihood Hessian only (1/inf = 0)
            H = Hlik + Hp
            L = np.linalg.cholesky(H + 1e-8 * np.eye(len(H)))
            # Laplace evidence: log p(y|W) - 1/2 dw'Hp dw + 1/2 logdet Hp - 1/2 logdet H,
            # with -res.fun = log p(y|W) - 1/2 dw'Hp dw and 1/2 logdet Hp = P/2 log lam + sum log diag Ls
            ev = -res.fun + 0.5 * len(w0) * np.log(lam) + np.log(np.diag(Ls)).sum() - np.log(np.diag(L)).sum()
            if best is None or ev > best[0]:
                best = (ev, lam, W, L)
        _, self.lam, W, L = best
        self.lap = dr.Laplace()
        self.lap.W, self.lap.L = W, L
        return self

    def sample_probs(self, Phi, S=200, seed=0):
        return self.lap.sample_probs(Phi, S=S, seed=seed)


# ----------------------------------------------------------------------------------
# Ordinal cutoff re-estimation: keep the training-site severity score s(x), refit the 4 cutoffs
# (MAP with a weak prior centered at the training-site cutoffs) on the new site's labels.
# ----------------------------------------------------------------------------------
def refit_cutoffs(om, Phi, y, prior_sd=2.0):
    w, raw0 = om._unpack(jnp.asarray(om.f))
    raw0 = jnp.asarray(raw0).mean(0, keepdims=True)
    s = jnp.asarray(Phi) @ w
    yj = jnp.asarray(y)
    def obj(raw):
        p = _ord_probs(s, jnp.tile(_cuts(raw.reshape(1, 4)), (len(y), 1)))
        return -jnp.log(jnp.take_along_axis(p, yj[:, None], 1)).sum() + 0.5 * jnp.sum((raw - raw0.ravel()) ** 2) / prior_sd ** 2
    vg = jax.jit(jax.value_and_grad(obj))
    res = scipy.optimize.minimize(lambda r: tuple(np.asarray(t, dtype=np.float64) for t in vg(jnp.asarray(r))),
                                  np.asarray(raw0).ravel(), jac=True, method="L-BFGS-B")
    new = Ordinal(om.tau2, 1)
    new.D, new.f, new.L = om.D, np.concatenate([np.asarray(w), res.x]), None
    return new, np.asarray(_cuts(jnp.asarray(res.x).reshape(1, 4)))[0]


def ordinal_probs_point(om, Phi):
    w, raw = om._unpack(jnp.asarray(om.f))
    c = _cuts(raw).mean(0)
    return np.asarray(_ord_probs(jnp.asarray(Phi) @ w, jnp.tile(c, (len(Phi), 1))))


# ----------------------------------------------------------------------------------
# Label free: CORAL feature alignment and EM re-estimation of the grade mix (Saerens et al. 2002)
# ----------------------------------------------------------------------------------
def coral(Xt_unlab, Xs_train, eps=1.0):
    """Returns a function mapping new-site features to the training site's mean and covariance."""
    def cov(A):
        return np.cov(A, rowvar=False) + eps * np.eye(A.shape[1])
    mt, ms = Xt_unlab.mean(0), Xs_train.mean(0)
    Ct, Cs = cov(Xt_unlab), cov(Xs_train)
    et, Vt = np.linalg.eigh(Ct); es, Vs = np.linalg.eigh(Cs)
    A = (Vt / np.sqrt(et)) @ Vt.T @ (Vs * np.sqrt(es)) @ Vs.T
    return lambda X: (X - mt) @ A + ms


def em_prior(p_unlab, prior_src, iters=100):
    """Estimate the new site's grade mix from unlabeled predictions; returns a function re-weighting probs."""
    pi = prior_src.copy()
    for _ in range(iters):
        q = p_unlab * (pi / prior_src)
        q /= q.sum(1, keepdims=True)
        pi = q.mean(0)
    def adjust(p):
        q = p * (pi / prior_src)
        return q / q.sum(1, keepdims=True)
    return adjust, pi
