r"""Productivity that varies by sequence, and a spatial kernel oriented along the aftershock zone.

An extension of the untapered model of model.py, for the shortfall of the Simav and Van sequences.

Sequences. A head is an event of magnitude HEAD_MAG or more inside the target box and the fit window
that does not lie within ZONE_KM and ZONE_DAYS of an earlier head (sequences.heads, the rule of the
sequence diagnostics). An event of the window (target or auxiliary area) belongs to the sequence of
the first head whose zone it falls in: t_h <= t < t_h + ZONE_DAYS and within ZONE_KM of the head's
epicentre. The head belongs to its own sequence.

Productivity. Every member j of sequence s has k(m_j) = psi_s A exp(alpha (m_j - m0)); other events
have psi = 1. Each psi_s is a free parameter (optimized as log psi_s) if its head lies at least
MIN_DAYS_FREE days before the end of the fit window, and 1 otherwise. In a later window the fitted
psi_s apply to the members of the same sequences, including members that occur after the fit window;
heads after the fit window get psi = 1.

Shape. For a sequence with at least MIN_SHAPE_EVENTS members besides the head before the end of the
fit window, the covariance C of the members' epicentres gives a shape S = C / sqrt(det C), with
det S = 1, eigenvalues a and 1/a and the major axis at angle theta. a is capped at AXIS_MAX. Every
member uses the kernel

    f(x | m) = (q - 1) / (pi s) (1 + d^2 / s)^(-q),    d^2 = x' S^-1 x = u^2 / a + v^2 a,

with u and v the offsets along and across the major axis. It has the same normalization and the
same s as the isotropic kernel (an ellipse of the same area as the circle), so only the shape
changes. The shape is fixed before the likelihood is maximized; it is not a parameter.

Kernel mass inside a polygon. Along a ray at angle phi from the event, d^2 = r^2 g(phi) with
g = cos^2(phi - theta) / a + sin^2(phi - theta) a, and the mass of a radial segment [r0, r1] in a
wedge d phi is (d phi / 2 pi) (1 / g) [(1 + r0^2 g / s)^(1 - q) - (1 + r1^2 g / s)^(1 - q)]. The
mean of 1 / g over directions is one in the continuum; on the discrete directions of the ray
geometry the weights (1 / g) / mean(1 / g) are used, so that a kernel far inside keeps a mass of one.
"""
import numpy as np

from etas_forecasting import geo, model, sequences

HEAD_MAG, ZONE_KM, ZONE_DAYS = 5.5, 50.0, 365.0
MIN_DAYS_FREE = 30.0
MIN_SHAPE_EVENTS = 10
AXIS_MAX = 8.0
PSI_BOUNDS = (np.log(0.02), np.log(50.0))


def directions(n_theta):
    """Ray angles of geo.Region.ray_segments."""
    return (np.arange(n_theta) + 0.5) * 2 * np.pi / n_theta


def gdir(axis, theta, n_theta):
    """g(phi) on the ray directions, shape (n, n_theta)."""
    ph = directions(n_theta)[None, :] - np.asarray(theta, float)[:, None]
    a = np.asarray(axis, float)[:, None]
    return np.cos(ph) ** 2 / a + np.sin(ph) ** 2 * a


def kernel_mass_aniso(start, end, sig, q, g):
    """Mass of the oriented kernel inside the polygon, and its derivatives (as model.kernel_mass).

    Args:
        start, end: Ray segments (n, n_theta, k).
        sig: s per event.
        q: Exponent.
        g: (n, n_theta) direction factors from gdir.
    """
    s = sig[:, None, None]
    gg = g[:, :, None]

    def parts(r):
        fin = np.isfinite(r)
        z = np.where(fin, r, 0.0) ** 2 * gg / s
        tail = np.where(fin, (1 + z) ** (1 - q), 0.0)
        d_ls = np.where(fin, (q - 1) * z * (1 + z) ** (-q), 0.0)
        d_q = np.where(fin, -(q - 1) * np.log1p(z) * tail, 0.0)
        return tail, d_ls, d_q

    wdir = 1 / g
    wdir = wdir / wdir.mean(-1, keepdims=True)
    a0, a1, a2 = parts(start)
    b0, b1, b2 = parts(end)
    red = lambda v: (v.sum(-1) * wdir).mean(-1)
    return red(a0 - b0), red(a1 - b1), red(a2 - b2)


def define(ev, t1, t2, productivity=True, aniso=True, head_mag=HEAD_MAG, km=ZONE_KM,
           days=ZONE_DAYS):
    """Heads of the fit window, with the free-factor flag and the shape of each sequence.

    Args:
        ev: Events of the fit (magnitudes absolute), all before t2.
        t1, t2: The fit window.

    Returns:
        List of dicts: t, lon, lat, x, y, mag, free, axis, theta, n_members (before t2, head excluded).
    """
    idx = sequences.heads(ev, ev.m, t1, t2, km, days, head_mag)
    heads = [{"t": float(ev.t[i]), "lon": float(ev.lon[i]), "lat": float(ev.lat[i]),
              "x": float(ev.x[i]), "y": float(ev.y[i]), "mag": float(ev.m[i])} for i in idx]
    member = assign(ev, heads, km, days)
    for k, h in enumerate(heads):
        sel = (member == k) & (ev.t < t2) & (ev.t > h["t"])
        h["n_members"] = int(sel.sum())
        h["free"] = bool(productivity and (t2 - h["t"]) >= MIN_DAYS_FREE)
        h["axis"], h["theta"] = 1.0, 0.0
        if aniso and sel.sum() >= MIN_SHAPE_EVENTS:
            C = np.cov(np.c_[ev.x[sel], ev.y[sel]].T)
            lam, vec = np.linalg.eigh(C)
            h["axis"] = float(min(np.sqrt(lam[1] / max(lam[0], 1e-9)), AXIS_MAX))
            h["theta"] = float(np.arctan2(vec[1, 1], vec[0, 1]))
    return heads


def assign(ev, heads, km=ZONE_KM, days=ZONE_DAYS):
    """Sequence index of each event (-1 for none); the first head whose zone holds it wins."""
    out = np.full(len(ev), -1)
    for k, h in enumerate(heads):
        x, y = (h["x"], h["y"]) if "x" in h else geo.project(h["lon"], h["lat"])
        sel = ((out < 0) & (ev.t >= h["t"] - 1e-9) & (ev.t < h["t"] + days)
               & (np.hypot(ev.x - x, ev.y - y) < km))
        out[sel] = k
    return out


class Extension:
    """Per-event productivity index and kernel shape for one window, and the objective on it.

    Plugs into model.fit through its `ext` argument: K extra parameters log psi.
    """

    def __init__(self, w, heads, km=ZONE_KM, days=ZONE_DAYS):
        self.heads = heads
        seq = assign(w.ev, heads, km, days)
        self.seq = seq
        free = [k for k, h in enumerate(heads) if h["free"]]
        self.K = len(free)
        pos = {k: i for i, k in enumerate(free)}
        self.free_idx = np.array([pos.get(s, -1) for s in seq], dtype=int)
        self.names = tuple(f"psi{k}" for k in free)
        self.bounds = [PSI_BOUNDS] * self.K
        self.init = np.array([np.log(h.get("psi", 1.0)) for h in heads if h["free"]])
        self.fixed_logpsi = np.zeros(len(w.ev))
        self.axis = np.ones(len(w.ev))
        self.theta = np.zeros(len(w.ev))
        for k, h in enumerate(heads):
            on = seq == k
            self.axis[on], self.theta[on] = h["axis"], h["theta"]
            if not h["free"] and "psi" in h:
                self.fixed_logpsi[on] = np.log(h["psi"])
        self.aniso = np.nonzero(self.axis > 1 + 1e-12)[0]
        n_theta = w.start.shape[1]
        self.g = gdir(self.axis[self.aniso], self.theta[self.aniso], n_theta)
        # Squared kernel distance of every pair (equal to r^2 for isotropic parents).
        self.d2 = w.r2.copy()
        pa = np.isin(w.pj, self.aniso)
        if pa.any():
            j = w.pj[pa]
            dx = w.ev.x[w.tgt][w.pi[pa]] - w.ev.x[j]
            dy = w.ev.y[w.tgt][w.pi[pa]] - w.ev.y[j]
            c, s = np.cos(self.theta[j]), np.sin(self.theta[j])
            u, v = dx * c + dy * s, -dx * s + dy * c
            self.d2[pa] = u ** 2 / self.axis[j] + v ** 2 * self.axis[j]
        self.pair_free = self.free_idx[w.pj]

    def logpsi(self, extra):
        """log psi per event of the window."""
        return np.r_[extra, 0.0][self.free_idx] + self.fixed_logpsi

    def named(self, extra):
        return {n: float(np.exp(v)) for n, v in zip(self.names, extra)}

    def kernel_mass(self, w, sig, q):
        F, F_ls, F_q = model.kernel_mass(w.start, w.end, sig, q)
        if len(self.aniso):
            a = self.aniso
            Fa, Fa_ls, Fa_q = kernel_mass_aniso(w.start[a], w.end[a], sig[a], q, self.g)
            F, F_ls, F_q = F.copy(), F_ls.copy(), F_q.copy()
            F[a], F_ls[a], F_q[a] = Fa, Fa_ls, Fa_q
        return F, F_ls, F_q

    def pair_rates(self, theta, w):
        """h_ij of every pair, and the pieces the gradient needs."""
        P = model.from_theta(theta[:len(model.NAMES)])
        lp = self.logpsi(theta[len(model.NAMES):])
        mj = w.m[w.pj]
        lt = np.log1p(w.tau / P["c"])
        lsig = np.log(P["D"]) + P["gamma"] * mj
        z = self.d2 * np.exp(-lsig)
        lz = np.log1p(z)
        h = np.exp(np.log(P["A"]) + P["alpha"] * mj + lp[w.pj] + np.log(P["p"] - 1)
                   - np.log(P["c"]) - P["p"] * lt + np.log(P["q"] - 1) - np.log(np.pi)
                   - lsig - P["q"] * lz)
        return P, lp, h, mj, lt, z, lz

    def objective(self, theta, w, u_t, bg_count, extra=None):
        """Negative log-likelihood and gradient (8 ETAS parameters, then the K log psi)."""
        nb = len(model.NAMES)
        P, lp, h, mj, lt, z, lz = self.pair_rates(theta, w)
        mu, A, al, c, p, D, q, ga = (P[k] for k in model.NAMES)
        lam = mu * u_t + np.bincount(w.pi, h, minlength=w.n_t)
        wt = h / lam[w.pi]
        sdf = -1 + q * z / (1 + z)
        g = np.array([np.sum(mu * u_t / lam), wt.sum(), np.sum(wt * al * mj),
                      np.sum(wt * (-1 + p * w.tau / (c + w.tau))), np.sum(wt * (1 - (p - 1) * lt)),
                      np.sum(wt * sdf), np.sum(wt * (1 - (q - 1) * lz)),
                      np.sum(wt * ga * mj * sdf)])
        fp = self.pair_free >= 0
        g_psi = np.bincount(self.pair_free[fp], wt[fp], minlength=self.K)
        ll = np.log(lam).sum()
        if extra is not None:
            extra["lam"] = lam
        m = w.m
        k = A * np.exp(al * m + lp)
        vs, vs_c, vs_p = model._omori_tail(w.tau_s, c, p)
        ve, ve_c, ve_p = model._omori_tail(w.tau_e, c, p)
        dg, dg_c, dg_p = vs - ve, vs_c - ve_c, vs_p - ve_p
        F, F_ls, F_q = self.kernel_mass(w, D * np.exp(ga * m), q)
        each = k * dg * F
        integral = mu * bg_count + each.sum()
        gi = np.array([mu * bg_count, each.sum(), np.sum(each * al * m), np.sum(k * dg_c * F),
                       np.sum(k * dg_p * F), np.sum(k * dg * F_ls), np.sum(k * dg * F_q),
                       np.sum(k * dg * F_ls * ga * m)])
        fe = self.free_idx >= 0
        gi_psi = np.bincount(self.free_idx[fe], each[fe], minlength=self.K)
        assert len(theta) == nb + self.K
        return -(ll - integral), -np.r_[g - gi, g_psi - gi_psi]

    def parts(self, theta, w, u_t):
        """(background part, triggered part) of lambda at each target event."""
        P, _, h, *_ = self.pair_rates(theta, w)
        return P["mu"] * u_t, np.bincount(w.pi, h, minlength=w.n_t)

    def productivity(self, theta, w):
        """k_j psi_j per event of the window, and F_j inside the target region."""
        P = model.from_theta(theta[:len(model.NAMES)])
        lp = self.logpsi(theta[len(model.NAMES):])
        k = P["A"] * np.exp(P["alpha"] * w.m + lp)
        F = self.kernel_mass(w, P["D"] * np.exp(P["gamma"] * w.m), P["q"])[0]
        return k, F

    def transformed_times(self, theta, w, rate):
        """As model.transformed_times, for the extended kernel."""
        P = model.from_theta(theta[:len(model.NAMES)])
        k, F = self.productivity(theta, w)
        ti = w.ev.t[w.tgt]
        out = P["mu"] * rate * (ti - w.t1)
        cs = model.time_cdf(P, w.tau_s)
        for s in range(0, len(ti), 500):
            tau = np.maximum(ti[s:s + 500, None] - w.ev.t[None, :], 0.0)
            out[s:s + 500] += np.sum(k * F * np.maximum(model.time_cdf(P, tau) - cs, 0.0), axis=1)
        return out

    def parents(self, theta, w, u_t):
        """Observed (sum of h_ij / lambda_i) and expected direct aftershocks per event of the window."""
        P, _, h, *_ = self.pair_rates(theta, w)
        lam = P["mu"] * u_t + np.bincount(w.pi, h, minlength=w.n_t)
        obs = np.bincount(w.pj, h / lam[w.pi], minlength=len(w.ev))
        k, F = self.productivity(theta, w)
        share = model.time_cdf(P, w.tau_e) - model.time_cdf(P, w.tau_s)
        return obs, k * share * F

    def cell_mass_fn(self, sig, q):
        """mass_fn for labels.cell_masses with the oriented kernel of the window's events."""
        def fn(start, end, sel):
            out = model.kernel_mass(start, end, sig[sel], q)[0]
            on = self.axis[sel] > 1 + 1e-12
            if on.any():
                g = gdir(self.axis[sel][on], self.theta[sel][on], start.shape[1])
                out[on] = kernel_mass_aniso(start[on], end[on], sig[sel][on], q, g)[0]
            return out
        return fn


def heads_to_json(heads, extra=None, names=None):
    """Heads with their fitted psi, for fit.json (angles in degrees from east, counter-clockwise)."""
    psi = dict(zip(names or (), np.exp(extra) if extra is not None else ()))
    out = []
    for k, h in enumerate(heads):
        out.append({"time_days": h["t"], "time": str(np.datetime64("2000-01-01T00:00:00")
                                                     + np.timedelta64(int(round(h["t"] * 86400)), "s")),
                    "lon": h["lon"], "lat": h["lat"], "x": h["x"], "y": h["y"],
                    "mag": h["mag"], "free": h["free"],
                    "psi": float(psi.get(f"psi{k}", h.get("psi", 1.0))), "axis": h["axis"],
                    "theta": h["theta"], "theta_deg": float(np.degrees(h["theta"])),
                    "n_members": h["n_members"]})
    return out


def heads_from_json(rows):
    """Heads as stored by heads_to_json, ready for Extension (psi held at the fitted values)."""
    out = []
    for r in rows:
        x, y = (r["x"], r["y"]) if "x" in r else geo.project(r["lon"], r["lat"])
        out.append({"t": r["time_days"], "lon": r["lon"], "lat": r["lat"], "x": float(x),
                    "y": float(y), "mag": r["mag"], "free": False, "psi": r["psi"],
                    "axis": r["axis"], "theta": r["theta"], "n_members": r["n_members"]})
    return out
