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


# Tapered Omori: g(t) proportional to (1 + t/c)^(-p) exp(-t/tau). With the taper p
# may be below one, so p itself is optimized on a log scale, and tau is a ninth
# parameter.
INIT_TAPERED = dict(INIT, p=1.0, tau=365.0)
BOUNDS_TAPERED = BOUNDS[:4] + [(np.log(0.05), np.log(2.5))] + BOUNDS[5:] + [
    (np.log(1.0), np.log(3650.0))]                      # tau, days
TAPER_GRID_DAYS = 1e5


def is_tapered(theta_or_par):
    return ("tau" in theta_or_par) if isinstance(theta_or_par, dict) else len(theta_or_par) == 9


def to_theta(par):
    if is_tapered(par):
        return np.log([par["mu"], par["A"], par["alpha"], par["c"], par["p"],
                       par["D"], par["q"] - 1, par["gamma"], par["tau"]])
    return np.log([par["mu"], par["A"], par["alpha"], par["c"], par["p"] - 1,
                   par["D"], par["q"] - 1, par["gamma"]])


def from_theta(theta):
    e = np.exp(np.asarray(theta, float))
    if len(e) == 9:
        return dict(mu=e[0], A=e[1], alpha=e[2], c=e[3], p=e[4], D=e[5], q=1 + e[6],
                    gamma=e[7], tau=e[8])
    return dict(mu=e[0], A=e[1], alpha=e[2], c=e[3], p=1 + e[4], D=e[5], q=1 + e[6], gamma=e[7])


def _taper_table(c, p, tau, n=2000):
    """Cumulative integral of (1 + t/c)^(-p) exp(-t/tau) on a grid in log(t + c)."""
    u = np.linspace(np.log(c), np.log(c + TAPER_GRID_DAYS), n)
    t = np.exp(u) - c
    f = (1 + t / c) ** (-p) * np.exp(-t / tau) * (t + c)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(u))])
    return u, cum


def log_g(P, tau_lag, table=None):
    """log of the normalized time kernel at lags tau_lag (days)."""
    c, p = P["c"], P["p"]
    if "tau" in P:
        table = table or _taper_table(c, p, P["tau"])
        return -p * np.log1p(tau_lag / c) - tau_lag / P["tau"] - np.log(table[1][-1])
    return np.log(p - 1) - np.log(c) - p * np.log1p(tau_lag / c)


def time_cdf(P, tau_lag, table=None):
    """Share of the time kernel's mass at lags below tau_lag."""
    c, p = P["c"], P["p"]
    if "tau" in P:
        u, cum = table or _taper_table(c, p, P["tau"])
        return np.interp(np.log(np.asarray(tau_lag) + c), u, cum) / cum[-1]
    return 1 - (1 + np.asarray(tau_lag) / c) ** (1 - p)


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


def nll(theta, w, u_t, bg_count, extra=None):
    """Negative log-likelihood and its gradient on the log scale.

    Args:
        theta: Parameters on the optimized scale.
        w: Window.
        u_t: Background density at the target events (per km^2 per day).
        bg_count: Expected background events in the window when mu = 1.
        extra: If a dict, receives lambda at the target events under "lam".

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
    if extra is not None:
        extra["lam"] = lam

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


def nll_tapered(theta, w, u_t, bg_count, step=1e-5, extra=None):
    """Negative log-likelihood and gradient for the tapered time kernel.

    The gradient is analytic for the six parameters outside the time kernel and
    a central difference for c, p and tau, recomputing only the time terms.
    """
    P = from_theta(theta)
    mu, A, al, D, q, ga = (P[k] for k in ("mu", "A", "alpha", "D", "q", "gamma"))
    mj = w.m[w.pj]
    lsig = np.log(D) + ga * mj
    z = w.r2 * np.exp(-lsig)
    lz = np.log1p(z)
    lkf = np.log(A) + al * mj + np.log(q - 1) - np.log(np.pi) - lsig - q * lz
    m = w.m
    k = A * np.exp(al * m)
    F, F_ls, F_q = kernel_mass(w.start, w.end, D * np.exp(ga * m), q)

    def value(Pt):
        tab = _taper_table(Pt["c"], Pt["p"], Pt["tau"])
        h = np.exp(lkf + log_g(Pt, w.tau, tab))
        lam = mu * u_t + np.bincount(w.pi, h, minlength=w.n_t)
        dg = time_cdf(Pt, w.tau_e, tab) - time_cdf(Pt, w.tau_s, tab)
        return h, lam, dg, -(np.log(lam).sum() - mu * bg_count - np.sum(k * dg * F))

    h, lam, dg, f = value(P)
    if extra is not None:
        extra["lam"] = lam
    wt = h / lam[w.pi]
    sdf = -1 + q * z / (1 + z)
    each = k * dg * F
    grad = np.zeros(9)
    grad[0] = -(np.sum(mu * u_t / lam) - mu * bg_count)
    grad[1] = -(wt.sum() - each.sum())
    grad[2] = -(np.sum(wt * al * mj) - np.sum(each * al * m))
    grad[5] = -(np.sum(wt * sdf) - np.sum(k * dg * F_ls))
    grad[6] = -(np.sum(wt * (1 - (q - 1) * lz)) - np.sum(k * dg * F_q))
    grad[7] = -(np.sum(wt * ga * mj * sdf) - np.sum(k * dg * F_ls * ga * m))
    for i in (3, 4, 8):
        e = np.zeros(9)
        e[i] = step
        grad[i] = (value(from_theta(theta + e))[3] - value(from_theta(theta - e))[3]) / (2 * step)
    return f, grad


def objective(theta, w, u_t, bg_count, extra=None):
    return (nll_tapered if len(theta) == 9 else nll)(theta, w, u_t, bg_count, extra=extra)


class Periods:
    """Calendar periods with their own factor r_k, the first fixed at one.

    mode "background": the background part of lambda becomes mu r_k u(x, y) in
    period k. mode "all": the whole intensity is multiplied by r_k in period k,
    as a change in catalog magnitudes or detection would do. The factors are
    extra parameters, optimized as log r_k after the ETAS ones.
    """

    def __init__(self, edges, w, mode="background"):
        assert mode in ("background", "all")
        self.mode = mode
        self.edges = np.asarray(edges, float)
        assert self.edges[0] <= w.t1 and self.edges[-1] >= w.t2
        self.K = len(self.edges) - 1
        self.idx = np.searchsorted(self.edges, w.ev.t[w.tgt], side="right") - 1
        self.n = np.bincount(self.idx, minlength=self.K)
        ce = np.clip(self.edges, w.t1, w.t2)
        self.days = np.diff(ce)
        # Lags from each trigger to the start and end of each period, inside the window.
        self.ts = np.clip(ce[:-1, None] - w.ev.t[None, :], 0, None)
        self.te = np.clip(ce[1:, None] - w.ev.t[None, :], 0, None)

    def factors(self, theta, n_base):
        return np.exp(np.r_[0.0, theta[n_base:]])

    def days_before(self, t, r):
        """Integral of r over [edges[0], t) for each t, in days."""
        t = np.asarray(t, float)
        lo, hi = self.edges[:-1], self.edges[1:]
        return np.sum(r * np.clip(np.minimum(t[:, None], hi) - lo, 0, None), axis=1)


def n_base(theta_or_len, periods):
    n = theta_or_len if isinstance(theta_or_len, int) else len(theta_or_len)
    return n - (periods.K - 1 if periods is not None else 0)


def objective_periods(theta, w, u_t, bg_rate, periods, nb):
    """Objective with period factors. bg_rate is expected background events per day at mu = 1."""
    if periods.mode == "all":
        return nll_all(theta, w, u_t, bg_rate, periods, nb)
    base, r = theta[:nb], periods.factors(theta, nb)
    ut = u_t * r[periods.idx]
    extra = {}
    f, g = objective(base, w, ut, bg_rate * np.sum(r * periods.days), extra=extra)
    mu = np.exp(base[0])
    gr = (np.bincount(periods.idx, mu * ut / extra["lam"], minlength=periods.K)
          - mu * bg_rate * r * periods.days)
    return f, np.r_[g, -gr[1:]]


def nll_all(theta, w, u_t, bg_rate, periods, nb):
    """Objective when the whole intensity carries the period factor (untapered kernel only).

    lambda_i is multiplied by r_k for targets in period k, so the weights h / lambda,
    and with them the data-term gradients of the ETAS parameters, are unchanged.
    The integral splits by period.
    """
    if nb != len(NAMES):
        raise ValueError("period factors on the whole intensity need the untapered kernel")
    base, r = theta[:nb], periods.factors(theta, nb)
    P = from_theta(base)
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
    ll = np.log(lam).sum() + np.sum(periods.n * np.log(r))

    m = w.m
    k = A * np.exp(al * m)
    vs, vs_c, vs_p = _omori_tail(periods.ts, c, p)
    ve, ve_c, ve_p = _omori_tail(periods.te, c, p)
    dk = vs - ve                                        # (K, n) time mass per period
    dg, dg_c, dg_p = r @ dk, r @ (vs_c - ve_c), r @ (vs_p - ve_p)
    F, F_ls, F_q = kernel_mass(w.start, w.end, D * np.exp(ga * m), q)
    bg_k = mu * bg_rate * periods.days
    each = k * dg * F
    integral = np.sum(r * bg_k) + each.sum()
    gi = np.array([np.sum(r * bg_k), each.sum(), np.sum(each * al * m), np.sum(k * dg_c * F),
                   np.sum(k * dg_p * F), np.sum(k * dg * F_ls), np.sum(k * dg * F_q),
                   np.sum(k * dg * F_ls * ga * m)])
    gr = periods.n - r * (bg_k + dk @ (k * F))
    return -(ll - integral), -np.r_[g - gi, gr[1:]]


def intensity_parts(theta, w, u_t, periods=None):
    """(background part mu u, triggered part) of lambda at each target event."""
    scale = 1.0
    if periods is not None:
        nb = n_base(theta, periods)
        r_t = periods.factors(theta, nb)[periods.idx]
        if periods.mode == "all":
            scale = r_t
        else:
            u_t = u_t * r_t
        theta = theta[:nb]
    P = from_theta(theta)
    mj = w.m[w.pj]
    sig = P["D"] * np.exp(P["gamma"] * mj)
    h = (P["A"] * np.exp(P["alpha"] * mj) * np.exp(log_g(P, w.tau))
         * (P["q"] - 1) / (np.pi * sig) * (1 + w.r2 / sig) ** (-P["q"]))
    return scale * P["mu"] * u_t, scale * np.bincount(w.pi, h, minlength=w.n_t)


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


def fit(w, bg, init=None, outer_max=25, tol=1e-3, maxiter=500, log=print, periods=None,
        fixed=None, ext=None):
    """Alternates smoothing and maximum likelihood until phi settles.

    Args:
        w: Window of the fit.
        bg: Background built on exactly w's target events, in the same order.
        init: Starting parameters (dict), default INIT. A dict with `tau` fits
            the tapered time kernel.
        outer_max: Most smoothing-and-fit rounds.
        tol: Stop when no phi_i moves by more than this.
        maxiter: Most optimizer iterations per round.
        log: Line logger.
        periods: Optional Periods, one background factor per period.
        fixed: Optional dict of parameters held at the given values (profile fits).
        ext: Optional extension with extra parameters after the eight ETAS ones (untapered
            kernel, no periods): attributes names, bounds, init, and methods
            objective(theta, w, u_t, bg_count), parts(theta, w, u_t), named(extra).
            seqmodel.Extension is one.

    Returns:
        dict with theta, params, nll, rounds, converged, and per-round history.
    """
    theta = to_theta(init or INIT)
    tapered = is_tapered(theta)
    bounds = list(BOUNDS_TAPERED if tapered else BOUNDS)
    names = NAMES + (("tau",) if tapered else ())
    nb = len(theta)
    if fixed:
        theta = to_theta({**from_theta(theta), **fixed})
        for name in fixed:
            i = names.index(name)
            bounds[i] = (theta[i], theta[i])
    if ext is not None:
        if tapered or periods is not None:
            raise ValueError("an extension needs the untapered kernel and no periods")
        theta = np.r_[theta, ext.init]
        bounds += list(ext.bounds)
        names += tuple(ext.names)
    if periods is not None:
        theta = np.r_[theta, np.zeros(periods.K - 1)]
        bounds += [(np.log(0.05), np.log(20.0))] * (periods.K - 1)
        names += tuple(f"r{k}" for k in range(1, periods.K))

    def obj(th, u_t):
        if ext is not None:
            return ext.objective(th, w, u_t, bg.expected(w.t2 - w.t1))
        if periods is None:
            return objective(th, w, u_t, bg.expected(w.t2 - w.t1))
        return objective_periods(th, w, u_t, bg.expected(1.0), periods, nb)

    def named(th):
        P = from_theta(th[:nb])
        if periods is not None:
            P.update({f"r{k}": float(v) for k, v in enumerate(periods.factors(th, nb)[1:], 1)})
        if ext is not None:
            P.update(ext.named(th[nb:]))
        return P
    Z = bg.kernel_matrix(w.x_t, w.y_t)
    history, converged, rnd = [], False, 0
    for rnd in range(1, outer_max + 1):
        u_t = Z @ bg.phi / bg.T
        state = {"it": 0, "f": np.nan, "t0": time.time()}

        def fun(th):
            f, gr = obj(th, u_t)
            state["f"] = f
            return f, gr

        def cb(th):
            state["it"] += 1
            dt = (time.time() - state["t0"]) / state["it"]
            P = named(th)
            log(f"  round {rnd} iter {state['it']:3d}  nll {state['f']:.4f}  "
                + " ".join(f"{k}={P[k]:.4g}" for k in names)
                + f"  {dt:.2f} s/iter  ETA <= {dt * (maxiter - state['it']):.0f} s")

        res = minimize(fun, theta, jac=True, method="L-BFGS-B", bounds=bounds, callback=cb,
                       options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-6})
        theta = res.x
        bpart, tpart = (ext.parts(theta, w, u_t) if ext is not None
                        else intensity_parts(theta, w, u_t, periods))
        phi_new = bpart / (bpart + tpart)
        change = float(np.max(np.abs(phi_new - bg.phi)))
        bg.phi = phi_new
        at_bound = [names[i] for i, (lo, hi) in enumerate(bounds)
                    if min(theta[i] - lo, hi - theta[i]) < 1e-6]
        history.append({"round": rnd, "nll": float(res.fun), "iters": int(res.nit),
                        "opt_ok": bool(res.success), "opt_msg": str(res.message),
                        "max_phi_change": change, "background_share": float(phi_new.mean()),
                        "at_bound": at_bound, "params": named(theta)})
        log(f"round {rnd}: nll {res.fun:.4f}, {res.nit} iters ({res.message}), "
            f"max phi change {change:.2e}, background share {phi_new.mean():.3f}"
            + (f", AT BOUND {at_bound}" if at_bound else ""))
        if change < tol:
            converged = True
            break
    # Final likelihood with the settled phi.
    u_t = Z @ bg.phi / bg.T
    f, _ = obj(theta, u_t)
    return {"theta": theta, "params": named(theta), "nll": float(f), "rounds": rnd,
            "converged": converged, "history": history}


def transformed_times(theta, w, u_t_integral_rate, periods=None):
    """Expected number of target events from t1 to each target event's time.

    For a correct model these are a unit-rate Poisson process.

    Args:
        theta: Parameters.
        w: Window.
        u_t_integral_rate: Expected background events per day at mu = 1.
        periods: Optional Periods; the background then follows the period factors.

    Returns:
        Array over the target events.
    """
    ti = w.ev.t[w.tgt]
    r = None
    if periods is not None:
        nb = n_base(theta, periods)
        r = periods.factors(theta, nb)
        theta = theta[:nb]
        bg_days = periods.days_before(ti, r) - periods.days_before([w.t1], r)[0]
    else:
        bg_days = ti - w.t1
    P = from_theta(theta)
    m = w.m
    k = P["A"] * np.exp(P["alpha"] * m)
    F, _, _ = kernel_mass(w.start, w.end, P["D"] * np.exp(P["gamma"] * m), P["q"])
    out = P["mu"] * u_t_integral_rate * bg_days
    tab = _taper_table(P["c"], P["p"], P["tau"]) if "tau" in P else None
    if periods is None or periods.mode == "background":
        cs = time_cdf(P, w.tau_s, tab)
        for s in range(0, len(ti), 500):
            tau = np.maximum(ti[s:s + 500, None] - w.ev.t[None, :], 0.0)
            cv = time_cdf(P, tau, tab)
            out[s:s + 500] += np.sum(k * F * np.maximum(cv - cs, 0.0), axis=1)
        return out
    ce = np.clip(periods.edges, w.t1, w.t2)
    for y in range(periods.K):
        cs = time_cdf(P, np.maximum(ce[y] - w.ev.t, 0.0), tab)
        for s in range(0, len(ti), 500):
            upper = np.minimum(ti[s:s + 500], ce[y + 1])[:, None]
            cv = time_cdf(P, np.maximum(upper - w.ev.t[None, :], 0.0), tab)
            out[s:s + 500] += r[y] * np.sum(k * F * np.maximum(cv - cs, 0.0), axis=1)
    return out


def branching_ratio(params, b):
    """Mean direct offspring per event for a Gutenberg-Richter b (infinite if alpha >= b ln 10)."""
    beta = b * np.log(10)
    return params["A"] * beta / (beta - params["alpha"]) if params["alpha"] < beta else np.inf
