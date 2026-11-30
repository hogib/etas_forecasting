r"""Space-time ETAS with a smoothed background, fitted by maximum likelihood.

The conditional intensity at time t and location (x, y) is

    lambda(t, x, y) = mu u(x, y) + sum_{t_j < t} k(m_j) g(t - t_j) f(x - x_j, y - y_j | m_j)

    k(m) = A exp(alpha (m - m0))                     expected direct offspring
    g(t) = (p - 1) / c (1 + t / c)^(-p)               Omori-Utsu, a density in time
    f(r | m) = (q - 1) / (pi s) (1 + r^2 / s)^(-q)     s = D exp(gamma (m - m0)), a density in space

u is the background density, events per km^2 per day, estimated by smoothing
the fitted events with weights phi_i, the probability that event i is a
background event. Fitting alternates two steps until phi settles. Step one
smooths the events with weights phi into u. Step two maximizes the likelihood
over the eight parameters with u fixed. Then phi_i = mu u(x_i) / lambda(t_i, x_i).
This is the iterative scheme usually called stochastic declustering.

Time is in days and space in projected km. Parameters are optimized on a log
scale (p and q as log(p - 1) and log(q - 1)) with the analytic gradient.
"""
import time

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from etas_forecasting import geo

NAMES = ("mu", "A", "alpha", "c", "p", "D", "q", "gamma")
INIT = dict(mu=0.5, A=0.3, alpha=1.0, c=0.01, p=1.1, D=20.0, q=1.5, gamma=0.5)
# Bounds on the optimized (log) scale.
BOUNDS = [(np.log(1e-4), np.log(20)),    # mu
          (np.log(1e-4), np.log(10)),    # A
          (np.log(1e-2), np.log(5)),     # alpha
          (np.log(1e-5), np.log(10)),    # c, days
          (np.log(1e-3), np.log(2)),     # p - 1
          (np.log(0.1), np.log(1e4)),    # D, km^2
          (np.log(1e-3), np.log(5)),     # q - 1
          (np.log(1e-3), np.log(5))]     # gamma


def to_theta(par):
    return np.log([par["mu"], par["A"], par["alpha"], par["c"], par["p"] - 1,
                   par["D"], par["q"] - 1, par["gamma"]])


def from_theta(theta):
    e = np.exp(np.asarray(theta, float))
    return dict(mu=e[0], A=e[1], alpha=e[2], c=e[3], p=1 + e[4], D=e[5], q=1 + e[6], gamma=e[7])


class Window:
    """The fixed geometry of one likelihood window [t1, t2).

    Triggers are all events before t2 (burn-in and auxiliary area included).
    Targets are the events inside the target polygon with t1 <= t < t2.
    """

    def __init__(self, ev, mag0, t1, t2, region, n_theta=72):
        ev = ev.subset(ev.t < t2)
        self.t1, self.t2, self.mag0 = float(t1), float(t2), float(mag0)
        self.ev = ev
        self.m = ev.m - mag0
        tgt = ev.target & (ev.t >= t1)
        self.tgt = np.nonzero(tgt)[0]
        self.n_t = len(self.tgt)
        dt = ev.t[self.tgt][:, None] - ev.t[None, :]
        r2 = ((ev.x[self.tgt][:, None] - ev.x[None, :]) ** 2
              + (ev.y[self.tgt][:, None] - ev.y[None, :]) ** 2)
        mask = dt > 0
        self.pi, self.pj = np.nonzero(mask)
        self.tau, self.r2 = dt[mask], r2[mask]
        self.tau_s = np.maximum(self.t1 - ev.t, 0.0)
        self.tau_e = self.t2 - ev.t
        self.start, self.end = region.ray_segments(ev.x, ev.y, n_theta)

    @property
    def x_t(self):
        return self.ev.x[self.tgt]

    @property
    def y_t(self):
        return self.ev.y[self.tgt]


def kernel_mass(start, end, sig, q):
    """Mass of f(. | s) inside the polygon, and its derivatives.

    Returns:
        (F, dF/dlog s, dF/dlog(q - 1)), one value per event.
    """
    s = sig[:, None, None]

    def parts(r):
        fin = np.isfinite(r)
        z = np.where(fin, r, 0.0) ** 2 / s
        tail = np.where(fin, (1 + z) ** (1 - q), 0.0)
        d_ls = np.where(fin, (q - 1) * z * (1 + z) ** (-q), 0.0)
        d_q = np.where(fin, -(q - 1) * np.log1p(z) * tail, 0.0)
        return tail, d_ls, d_q

    a0, a1, a2 = parts(start)
    b0, b1, b2 = parts(end)
    red = lambda v: v.sum(-1).mean(-1)
    return red(a0 - b0), red(a1 - b1), red(a2 - b2)


def _omori_tail(tau, c, p):
    """V = (1 + tau/c)^(1-p), so that the integral of g over [t_a, t_b) is V(t_a) - V(t_b)."""
    base = 1 + tau / c
    v = base ** (1 - p)
    return v, (p - 1) * (tau / c) * base ** (-p), -(p - 1) * np.log(base) * v


def nll(theta, w, u_t, bg_count):
    """Negative log-likelihood and its gradient on the log scale.

    Args:
        theta: Parameters on the optimized scale.
        w: Window.
        u_t: Background density at the target events (per km^2 per day).
        bg_count: Expected background events in the window when mu = 1.

    Returns:
        (value, gradient).
    """
    P = from_theta(theta)
    mu, A, al, c, p, D, q, ga = (P[k] for k in NAMES)
    mj = w.m[w.pj]
    lt = np.log1p(w.tau / c)
    lsig = np.log(D) + ga * mj
    z = w.r2 * np.exp(-lsig)
    lz = np.log1p(z)
    h = np.exp(np.log(A) + al * mj + np.log(p - 1) - np.log(c) - p * lt
               + np.log(q - 1) - np.log(np.pi) - lsig - q * lz)
    lam = mu * u_t + np.bincount(w.pi, h, minlength=w.n_t)
    wt = h / lam[w.pi]
    sdf = -1 + q * z / (1 + z)
    g = np.array([np.sum(mu * u_t / lam), wt.sum(), np.sum(wt * al * mj),
                  np.sum(wt * (-1 + p * w.tau / (c + w.tau))), np.sum(wt * (1 - (p - 1) * lt)),
                  np.sum(wt * sdf), np.sum(wt * (1 - (q - 1) * lz)), np.sum(wt * ga * mj * sdf)])
    ll = np.log(lam).sum()

    m = w.m
    k = A * np.exp(al * m)
    vs, vs_c, vs_p = _omori_tail(w.tau_s, c, p)
    ve, ve_c, ve_p = _omori_tail(w.tau_e, c, p)
    dg, dg_c, dg_p = vs - ve, vs_c - ve_c, vs_p - ve_p
    F, F_ls, F_q = kernel_mass(w.start, w.end, D * np.exp(ga * m), q)
    each = k * dg * F
    integral = mu * bg_count + each.sum()
    gi = np.array([mu * bg_count, each.sum(), np.sum(each * al * m), np.sum(k * dg_c * F),
                   np.sum(k * dg_p * F), np.sum(k * dg * F_ls), np.sum(k * dg * F_q),
                   np.sum(k * dg * F_ls * ga * m)])
    return -(ll - integral), -(g - gi)


def intensity_parts(theta, w, u_t):
    """(background part mu u, triggered part) of lambda at each target event."""
    P = from_theta(theta)
    mj = w.m[w.pj]
    sig = P["D"] * np.exp(P["gamma"] * mj)
    h = (P["A"] * np.exp(P["alpha"] * mj)
         * (P["p"] - 1) / P["c"] * (1 + w.tau / P["c"]) ** (-P["p"])
         * (P["q"] - 1) / (np.pi * sig) * (1 + w.r2 / sig) ** (-P["q"]))
    return P["mu"] * u_t, np.bincount(w.pi, h, minlength=w.n_t)


class Background:
    """Weighted variable-bandwidth Gaussian smoothing of the fitted events.

    Each event j gets a bandwidth d_j, the distance to its n_p-th nearest
    neighbour among the fitted events, but at least eps km.
    """

    def __init__(self, x, y, span_days, region, n_p=15, eps=5.0, n_theta=72):
        self.x, self.y, self.T = np.asarray(x), np.asarray(y), float(span_days)
        d, _ = cKDTree(np.c_[x, y]).query(np.c_[x, y], k=n_p + 1)
        self.bw = np.maximum(d[:, -1], eps)
        self.n_p, self.eps = n_p, eps
        start, end = region.ray_segments(self.x, self.y, n_theta)
        self.mass = geo.gaussian_mass(start, end, self.bw)
        self.phi = np.ones(len(self.x))

    def kernel_matrix(self, xq, yq):
        r2 = (np.asarray(xq)[:, None] - self.x) ** 2 + (np.asarray(yq)[:, None] - self.y) ** 2
        return np.exp(-r2 / (2 * self.bw ** 2)) / (2 * np.pi * self.bw ** 2)

    def density(self, xq, yq, phi=None, chunk=4000):
        """u at query points, events per km^2 per day."""
        phi = self.phi if phi is None else phi
        xq, yq = np.ravel(xq), np.ravel(yq)
        out = np.empty(len(xq))
        for s in range(0, len(xq), chunk):
            out[s:s + chunk] = self.kernel_matrix(xq[s:s + chunk], yq[s:s + chunk]) @ phi / self.T
        return out

    def expected(self, days, phi=None):
        """Expected background events inside the polygon over `days`, at mu = 1."""
        phi = self.phi if phi is None else phi
        return days / self.T * np.sum(phi * self.mass)


def fit(w, bg, init=None, outer_max=25, tol=1e-3, maxiter=500, log=print):
    """Alternates smoothing and maximum likelihood until phi settles.

    Args:
        w: Window of the fit.
        bg: Background built on exactly w's target events, in the same order.
        init: Starting parameters (dict), default INIT.
        outer_max: Most smoothing-and-fit rounds.
        tol: Stop when no phi_i moves by more than this.
        maxiter: Most optimizer iterations per round.
        log: Line logger.

    Returns:
        dict with theta, params, nll, rounds, converged, and per-round history.
    """
    theta = to_theta(init or INIT)
    Z = bg.kernel_matrix(w.x_t, w.y_t)
    history, converged = [], False
    for rnd in range(1, outer_max + 1):
        u_t = Z @ bg.phi / bg.T
        bgc = bg.expected(w.t2 - w.t1)
        state = {"it": 0, "f": np.nan, "t0": time.time()}

        def fun(th):
            f, gr = nll(th, w, u_t, bgc)
            state["f"] = f
            return f, gr

        def cb(th):
            state["it"] += 1
            dt = (time.time() - state["t0"]) / state["it"]
            P = from_theta(th)
            log(f"  round {rnd} iter {state['it']:3d}  nll {state['f']:.4f}  "
                + " ".join(f"{k}={P[k]:.4g}" for k in NAMES)
                + f"  {dt:.2f} s/iter  ETA <= {dt * (maxiter - state['it']):.0f} s")

        res = minimize(fun, theta, jac=True, method="L-BFGS-B", bounds=BOUNDS, callback=cb,
                       options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-6})
        theta = res.x
        bpart, tpart = intensity_parts(theta, w, u_t)
        phi_new = bpart / (bpart + tpart)
        change = float(np.max(np.abs(phi_new - bg.phi)))
        bg.phi = phi_new
        at_bound = [NAMES[i] for i, (lo, hi) in enumerate(BOUNDS)
                    if min(theta[i] - lo, hi - theta[i]) < 1e-6]
        history.append({"round": rnd, "nll": float(res.fun), "iters": int(res.nit),
                        "opt_ok": bool(res.success), "opt_msg": str(res.message),
                        "max_phi_change": change, "background_share": float(phi_new.mean()),
                        "at_bound": at_bound, "params": from_theta(theta)})
        log(f"round {rnd}: nll {res.fun:.4f}, {res.nit} iters ({res.message}), "
            f"max phi change {change:.2e}, background share {phi_new.mean():.3f}"
            + (f", AT BOUND {at_bound}" if at_bound else ""))
        if change < tol:
            converged = True
            break
    # Final likelihood with the settled phi.
    u_t = Z @ bg.phi / bg.T
    f, _ = nll(theta, w, u_t, bg.expected(w.t2 - w.t1))
    return {"theta": theta, "params": from_theta(theta), "nll": float(f), "rounds": rnd,
            "converged": converged, "history": history}


def transformed_times(theta, w, u_t_integral_rate):
    """Expected number of target events from t1 to each target event's time.

    For a correct model these are a unit-rate Poisson process.

    Args:
        theta: Parameters.
        w: Window.
        u_t_integral_rate: Expected background events per day at mu = 1.

    Returns:
        Array over the target events.
    """
    P = from_theta(theta)
    m = w.m
    k = P["A"] * np.exp(P["alpha"] * m)
    F, _, _ = kernel_mass(w.start, w.end, P["D"] * np.exp(P["gamma"] * m), P["q"])
    ti = w.ev.t[w.tgt]
    out = P["mu"] * u_t_integral_rate * (ti - w.t1)
    vs, _, _ = _omori_tail(w.tau_s, P["c"], P["p"])
    for s in range(0, len(ti), 500):
        tau = np.maximum(ti[s:s + 500, None] - w.ev.t[None, :], 0.0)
        v, _, _ = _omori_tail(tau, P["c"], P["p"])
        out[s:s + 500] += np.sum(k * F * np.maximum(vs - v, 0.0), axis=1)
    return out


def branching_ratio(params, b):
    """Mean direct offspring per event for a Gutenberg-Richter b (infinite if alpha >= b ln 10)."""
    beta = b * np.log(10)
    return params["A"] * beta / (beta - params["alpha"]) if params["alpha"] < beta else np.inf
