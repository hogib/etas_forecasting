r"""Exploratory: a triggering kernel modulated by the static Coulomb stress change of large events.

Everything here is a first, exploratory version (lab report, Coulomb section). Training years only.

Sources. The heads of seqmodel.define (magnitude 5.5 or more, 2009-2013, target box) are matched
to the Global CMT catalog (monthly ndk files, time within MATCH_S seconds, epicentre within
MATCH_KM). Of the two nodal planes, the one whose strike is closer to the major axis of the head's
aftershock zone (seqmodel shape) is taken as the fault; when the strikes of the two planes are
within TIE_DEG of each other (modulo 180), the axis cannot choose and the first GCMT plane is
taken. Rupture length and width follow an empirical magnitude scaling (SCALING; the source is a
placeholder in the lab report and the coefficients must be checked against it). The rupture is a
rectangle centred horizontally on the AFAD epicentre, at the GCMT centroid depth, moved down if its
top would lie above TOP_KM. Uniform slip from the GCMT moment: slip = M0 / (mu L W).

Stress. Okada's (1992) solution for a rectangular dislocation in an elastic half-space, as
implemented in pyrocko (pyrocko.modelling.okada_ext), with lambda = mu = SHEAR_MOD. The Coulomb
stress change on receivers with the source's own strike, dip and rake is
dCFS = d tau + MU_EFF d sigma_n (tension positive), averaged over the depths DEPTHS_KM.

Kernel. For a source event j the spatial kernel of its direct aftershocks becomes

    f_j^C(x) = f_j(x) w_j(x) / Z_j,   w_j(x) = eps where dCFS_j(x) < -THRESH_MPA and x lies more
                                       than NEAR_KM from the fault's surface projection, else 1,

with Z_j = 1 - (1 - eps) n_j, n_j the mass of f_j where w_j = eps. eps is one free parameter
(optimized as log eps); eps = 1 is the isotropic model. Only the direct aftershocks of the sources
are affected; their secondary aftershocks keep the isotropic kernel. The masses n_j, and the part
of them inside the target region, are sums over a grid of GRID_KM spacing within GRID_HALF_KM.
"""
import numpy as np
import pandas as pd

from etas_forecasting import geo, model, protocol

MATCH_S, MATCH_KM = 60.0, 100.0
TIE_DEG = 20.0
# log10 L = a + b M, log10 W = c + d M (km), all slip types. Placeholder source, see the lab report.
SCALING = {"length": (-2.44, 0.59), "width": (-1.01, 0.32)}
TOP_KM = 0.5
SHEAR_MOD = 3.0e10
MU_EFF = 0.4
DEPTHS_KM = (5.0, 10.0, 15.0)
THRESH_MPA = 0.01
NEAR_KM = 5.0
GRID_KM, GRID_HALF_KM = 1.0, 200.0
EPS_BOUNDS = (np.log(0.01), np.log(10.0))
GCMT_URL = "https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/NEW_MONTHLY/{year}/{mon}.ndk"


def read_ndk(path):
    """Events of a GCMT ndk file: PDE time and place, centroid, moment and both nodal planes."""
    lines = open(path).read().splitlines()
    rows = []
    for k in range(0, len(lines) - 4, 5):
        l1, l2, l3, l4, l5 = lines[k:k + 5]
        date, tm = l1[5:15].strip(), l1[16:26].strip()
        c = l3.split()
        e = l4.split()
        v = l5.split()
        m0 = float(v[10]) * 10.0 ** int(e[0]) * 1e-7               # dyne-cm to N m
        hh, mm, ss = tm.split(":")                     # seconds may read 60.0
        t = (pd.Timestamp(date.replace("/", "-")) + pd.Timedelta(hours=int(hh), minutes=int(mm))
             + pd.Timedelta(seconds=float(ss)))
        rows.append({"name": l2[:16].strip(), "time": t,
                     "lat": float(l1[27:33]), "lon": float(l1[34:41]), "region": l1[56:80].strip(),
                     "c_lat": float(c[3]), "c_lon": float(c[5]), "c_depth_km": float(c[7]),
                     "m0": m0, "mw": 2 / 3 * (np.log10(m0 * 1e7) - 16.1),
                     "planes": [(float(v[11]), float(v[12]), float(v[13])),
                                (float(v[14]), float(v[15]), float(v[16]))]})
    return pd.DataFrame(rows)


def match(heads, gcmt):
    """GCMT row (dict) for each head, or None."""
    out = []
    t = gcmt["time"].to_numpy("datetime64[s]").astype(float) / 86400
    gx, gy = geo.project(gcmt["lon"].to_numpy(), gcmt["lat"].to_numpy())
    for h in heads:
        th = h["t"] + float((protocol.EPOCH - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "D"))
        x, y = geo.project(h["lon"], h["lat"])
        ok = (np.abs(t - th) * 86400 < MATCH_S) & (np.hypot(gx - x, gy - y) < MATCH_KM)
        out.append(gcmt[ok].iloc[np.argmin(np.abs(t[ok] - th))].to_dict() if ok.any() else None)
    return out


def axis_strike_deg(theta):
    """Strike (degrees from north, clockwise, modulo 180) of a major axis at theta (radians from east)."""
    return (90.0 - np.degrees(theta)) % 180.0


def strike_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def choose_plane(planes, head):
    """(plane, rule): the plane closer in strike to the aftershock axis, or the first on a tie."""
    if head.get("axis", 1.0) <= 1.0 + 1e-9:
        return planes[0], "no aftershock axis; first GCMT plane"
    if strike_diff(planes[0][0], planes[1][0]) < TIE_DEG:
        return planes[0], f"plane strikes within {TIE_DEG:g} deg; first GCMT plane"
    ax = axis_strike_deg(head["theta"])
    d = [strike_diff(p[0], ax) for p in planes]
    return planes[int(np.argmin(d))], f"closer to the aftershock axis ({ax:.0f} deg; {d[0]:.0f} vs {d[1]:.0f})"


def rupture(mw, m0, dip, centroid_depth_km):
    """Length, width (km), slip (m) and the depth of the centre (km)."""
    L = 10 ** (SCALING["length"][0] + SCALING["length"][1] * mw)
    W = 10 ** (SCALING["width"][0] + SCALING["width"][1] * mw)
    slip = m0 / (SHEAR_MOD * L * 1e3 * W * 1e3)
    half_dz = 0.5 * W * np.sin(np.radians(dip))
    zc = max(centroid_depth_km, TOP_KM + half_dz)
    return L, W, slip, zc


def unit_vectors(strike, dip, rake):
    """Normal (into the hanging wall) and slip direction, north-east-down coordinates."""
    f, d, r = np.radians(strike), np.radians(dip), np.radians(rake)
    n = np.array([-np.sin(d) * np.sin(f), np.sin(d) * np.cos(f), -np.cos(d)])
    s = np.array([np.cos(r) * np.cos(f) + np.sin(r) * np.cos(d) * np.sin(f),
                  np.cos(r) * np.sin(f) - np.sin(r) * np.cos(d) * np.cos(f), -np.sin(r) * np.sin(d)])
    return n, s


def okada(src, x_km, y_km, depth_km, nthreads=1):
    """Displacement (m) and its gradient at receivers (x east, y north, km from the epicentre).

    Returns:
        (u, G): u (n, 3) north-east-down, G (n, 3, 3) with G[:, i, j] = du_i / dx_j.
    """
    from pyrocko.modelling import okada_ext
    L, W = src["length_km"] * 1e3, src["width_km"] * 1e3
    patch = np.array([[0.0, 0.0, src["depth_km"] * 1e3, src["strike"], src["dip"],
                       -L / 2, L / 2, -W / 2, W / 2]])
    r = np.radians(src["rake"])
    disl = np.array([[np.cos(r) * src["slip_m"], np.sin(r) * src["slip_m"], 0.0]])
    rec = np.c_[np.ravel(y_km) * 1e3, np.ravel(x_km) * 1e3,
                np.broadcast_to(depth_km, np.ravel(x_km).shape) * 1e3].astype(float)
    res = okada_ext.okada(patch, disl, rec, SHEAR_MOD, SHEAR_MOD, nthreads=nthreads)
    return res[:, :3], res[:, 3:12].reshape(-1, 3, 3)


def dcfs(src, x_km, y_km, depth_km, nthreads=1):
    """Coulomb stress change (MPa) on receivers with the source's mechanism."""
    _, G = okada(src, x_km, y_km, depth_km, nthreads)
    eps = 0.5 * (G + np.transpose(G, (0, 2, 1)))
    tr = np.trace(eps, axis1=1, axis2=2)
    sig = SHEAR_MOD * tr[:, None, None] * np.eye(3) + 2 * SHEAR_MOD * eps      # lambda = mu
    n, s = unit_vectors(src["strike"], src["dip"], src["rake"])
    t = sig @ n
    return (t @ s + MU_EFF * (t @ n)) / 1e6


def near_fault(src, x_km, y_km):
    """Within NEAR_KM of the surface projection of the rupture rectangle."""
    f = np.radians(src["strike"])
    ux, uy = np.sin(f), np.cos(f)                     # along strike (east, north)
    vx, vy = np.cos(f), -np.sin(f)                    # horizontal, toward the dip direction
    a = x_km * ux + y_km * uy
    b = x_km * vx + y_km * vy
    hw = 0.5 * src["width_km"] * np.cos(np.radians(src["dip"]))
    da = np.maximum(np.abs(a) - src["length_km"] / 2, 0.0)
    db = np.maximum(np.abs(b) - hw, 0.0)
    return np.hypot(da, db) < NEAR_KM


def sources(heads, gcmt):
    """Source dicts for the heads that match a GCMT event, with the provenance of each choice."""
    out = []
    for h, g in zip(heads, match(heads, gcmt)):
        if g is None:
            out.append({"head": h, "gcmt": None})
            continue
        (strike, dip, rake), rule = choose_plane(g["planes"], h)
        L, W, slip, zc = rupture(g["mw"], g["m0"], dip, g["c_depth_km"])
        out.append({"head": h, "gcmt": {k: (str(v) if k == "time" else v) for k, v in g.items()},
                    "strike": strike, "dip": dip, "rake": rake, "plane_rule": rule,
                    "length_km": L, "width_km": W, "slip_m": slip, "depth_km": zc,
                    "lon": h["lon"], "lat": h["lat"], "x": h["x"], "y": h["y"]})
    return out


class Grid:
    """The sign map of one source on a square grid centred on its epicentre."""

    def __init__(self, src, region, nthreads=1, neg_fn=None):
        """neg_fn(dx, dy), if given, replaces the stress computation (for tests)."""
        h = np.arange(-GRID_HALF_KM, GRID_HALF_KM + 1e-9, GRID_KM)
        self.h = h
        X, Y = np.meshgrid(h, h)
        self.dx, self.dy = X.ravel(), Y.ravel()
        if neg_fn is not None:
            self.dcfs = np.where(neg_fn(self.dx, self.dy), -1.0, 1.0)
            self.near = np.zeros(len(self.dx), bool)
        else:
            self.dcfs = np.mean([dcfs(src, self.dx, self.dy, z, nthreads) for z in DEPTHS_KM], axis=0)
            self.near = near_fault(src, self.dx, self.dy)
        self.neg = (self.dcfs < -THRESH_MPA) & ~self.near
        self.inside = region.contains(src["x"] + self.dx, src["y"] + self.dy)
        self.r2 = self.dx ** 2 + self.dy ** 2
        self.x0, self.y0 = src["x"], src["y"]

    def lookup(self, dx, dy):
        """Negative-lobe flag at offsets (km) from the epicentre, nearest grid node; False outside."""
        n = len(self.h)
        i = np.rint((np.asarray(dx) + GRID_HALF_KM) / GRID_KM).astype(int)
        j = np.rint((np.asarray(dy) + GRID_HALF_KM) / GRID_KM).astype(int)
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        out = np.zeros(np.shape(dx), bool)
        out[ok] = self.neg[j[ok] * n + i[ok]]
        return out

    def masses(self, s, q, which=None):
        """Mass of the kernel (scale s) on the negative lobes, and its derivatives in log s and
        log(q - 1): over the whole plane, and inside the target region."""
        sel = self.neg if which is None else (self.neg & which)
        r2 = self.r2[sel]
        z = r2 / s
        f = (q - 1) / (np.pi * s) * (1 + z) ** (-q) * GRID_KM ** 2
        d_ls = f * (-1 + q * z / (1 + z))
        d_q = f * (1 - (q - 1) * np.log1p(z))
        return np.array([f.sum(), d_ls.sum(), d_q.sum()])


class CoulombExtension:
    """One extra parameter, log eps, on the direct-aftershock kernel of the source events.

    Interface as seqmodel.Extension, for model.fit and the CLI.
    """

    def __init__(self, w, srcs, grids, eps=None):
        self.srcs = [s for s in srcs if s.get("gcmt") is not None]
        self.grids = grids
        self.K = 0 if eps is not None else 1
        self.eps_fixed = eps
        self.names = ("eps",) if eps is None else ()
        self.bounds = [EPS_BOUNDS] * self.K
        self.init = np.zeros(self.K)
        n = len(w.ev)
        self.fixed_logpsi = np.zeros(n)
        self.axis, self.theta = np.ones(n), np.zeros(n)
        # The window's event of each source: same place, time within a second.
        self.src_ev = []
        for s in self.srcs:
            d = np.hypot(w.ev.x - s["x"], w.ev.y - s["y"]) + np.abs(w.ev.t - s["head"]["t"]) * 86400
            j = int(np.argmin(d))
            assert d[j] < 1e-3, "source event not in the window"
            self.src_ev.append(j)
        self.src_ev = np.array(self.src_ev, int)
        self.src_of = np.full(n, -1)
        self.src_of[self.src_ev] = np.arange(len(self.src_ev))
        # Pairs whose parent is a source, and whether the child lies on a negative lobe.
        self.pair_src = self.src_of[w.pj]
        on = self.pair_src >= 0
        self.pair_on = np.nonzero(on)[0]
        neg = np.zeros(len(w.pj), bool)
        for k, j in enumerate(self.src_ev):
            sel = self.pair_on[self.pair_src[self.pair_on] == k]
            i = w.tgt[w.pi[sel]]
            neg[sel] = grids[k].lookup(w.ev.x[i] - w.ev.x[j], w.ev.y[i] - w.ev.y[j])
        self.pair_neg = neg

    def eps(self, extra):
        return self.eps_fixed if self.eps_fixed is not None else float(np.exp(extra[0]))

    def named(self, extra):
        return {"eps": self.eps(extra)} if self.K else {}

    def _src_terms(self, P, w, eps):
        """Per source: n, n_in and their log s and log(q-1) derivatives, and Z."""
        s = P["D"] * np.exp(P["gamma"] * w.m[self.src_ev])
        a = np.array([g.masses(si, P["q"]) for g, si in zip(self.grids, s)]).reshape(-1, 3)
        b = np.array([g.masses(si, P["q"], g.inside) for g, si in zip(self.grids, s)]).reshape(-1, 3)
        Z = 1 - (1 - eps) * a[:, 0]
        return a, b, Z

    def pair_rates(self, theta, w):
        P = model.from_theta(theta[:len(model.NAMES)])
        eps = self.eps(theta[len(model.NAMES):])
        mj = w.m[w.pj]
        lt = np.log1p(w.tau / P["c"])
        lsig = np.log(P["D"]) + P["gamma"] * mj
        z = w.r2 * np.exp(-lsig)
        lz = np.log1p(z)
        lh = (np.log(P["A"]) + P["alpha"] * mj + np.log(P["p"] - 1) - np.log(P["c"])
              - P["p"] * lt + np.log(P["q"] - 1) - np.log(np.pi) - lsig - P["q"] * lz)
        a, b, Z = self._src_terms(P, w, eps)
        if len(self.pair_on):
            po = self.pair_on
            lh[po] += np.where(self.pair_neg[po], np.log(eps), 0.0) - np.log(Z[self.pair_src[po]])
        return P, eps, np.exp(lh), mj, lt, z, lz, a, b, Z

    def kernel_mass(self, w, P, eps, a, b, Z):
        F, F_ls, F_q = model.kernel_mass(w.start, w.end, P["D"] * np.exp(P["gamma"] * w.m), P["q"])
        F, F_ls, F_q = F.copy(), F_ls.copy(), F_q.copy()
        if len(self.src_ev):
            j = self.src_ev
            FC = (F[j] - (1 - eps) * b[:, 0]) / Z
            F_ls[j] = (F_ls[j] - (1 - eps) * b[:, 1]) / Z + FC * (1 - eps) * a[:, 1] / Z
            F_q[j] = (F_q[j] - (1 - eps) * b[:, 2]) / Z + FC * (1 - eps) * a[:, 2] / Z
            F[j] = FC
        return F, F_ls, F_q

    def objective(self, theta, w, u_t, bg_count, extra=None):
        P, eps, h, mj, lt, z, lz, a, b, Z = self.pair_rates(theta, w)
        mu, A, al, c, p, D, q, ga = (P[k] for k in model.NAMES)
        lam = mu * u_t + np.bincount(w.pi, h, minlength=w.n_t)
        wt = h / lam[w.pi]
        sdf = -1 + q * z / (1 + z)
        qdf = 1 - (q - 1) * lz
        # Derivatives of log(w / Z) for pairs of a source parent.
        dls = np.zeros(len(h))
        dq = np.zeros(len(h))
        deps = np.zeros(len(h))
        po = self.pair_on
        if len(po):
            k = self.pair_src[po]
            dls[po] = (1 - eps) * a[k, 1] / Z[k]
            dq[po] = (1 - eps) * a[k, 2] / Z[k]
            deps[po] = self.pair_neg[po] - eps * a[k, 0] / Z[k]
        g = np.array([np.sum(mu * u_t / lam), wt.sum(), np.sum(wt * al * mj),
                      np.sum(wt * (-1 + p * w.tau / (c + w.tau))), np.sum(wt * (1 - (p - 1) * lt)),
                      np.sum(wt * (sdf + dls)), np.sum(wt * (qdf + dq)),
                      np.sum(wt * ga * mj * (sdf + dls))])
        ll = np.log(lam).sum()
        if extra is not None:
            extra["lam"] = lam
        m = w.m
        k_ = A * np.exp(al * m)
        vs, vs_c, vs_p = model._omori_tail(w.tau_s, c, p)
        ve, ve_c, ve_p = model._omori_tail(w.tau_e, c, p)
        dg, dg_c, dg_p = vs - ve, vs_c - ve_c, vs_p - ve_p
        F, F_ls, F_q = self.kernel_mass(w, P, eps, a, b, Z)
        each = k_ * dg * F
        integral = mu * bg_count + each.sum()
        gi = np.array([mu * bg_count, each.sum(), np.sum(each * al * m), np.sum(k_ * dg_c * F),
                       np.sum(k_ * dg_p * F), np.sum(k_ * dg * F_ls), np.sum(k_ * dg * F_q),
                       np.sum(k_ * dg * F_ls * ga * m)])
        if not self.K:
            return -(ll - integral), -(g - gi)
        j = self.src_ev
        FC = F[j]
        dF_eps = eps * (b[:, 0] - FC * a[:, 0]) / Z
        g_eps = np.sum(wt * deps)
        gi_eps = np.sum(k_[j] * dg[j] * dF_eps)
        return -(ll - integral), -np.r_[g - gi, g_eps - gi_eps]

    def parts(self, theta, w, u_t):
        P, _, h, *_ = self.pair_rates(theta, w)
        return P["mu"] * u_t, np.bincount(w.pi, h, minlength=w.n_t)

    def productivity(self, theta, w):
        P = model.from_theta(theta[:len(model.NAMES)])
        eps = self.eps(theta[len(model.NAMES):])
        a, b, Z = self._src_terms(P, w, eps)
        return P["A"] * np.exp(P["alpha"] * w.m), self.kernel_mass(w, P, eps, a, b, Z)[0]

    def transformed_times(self, theta, w, rate):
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
        P, _, h, *_ = self.pair_rates(theta, w)
        lam = P["mu"] * u_t + np.bincount(w.pi, h, minlength=w.n_t)
        obs = np.bincount(w.pj, h / lam[w.pi], minlength=len(w.ev))
        k, F = self.productivity(theta, w)
        share = model.time_cdf(P, w.tau_e) - model.time_cdf(P, w.tau_s)
        return obs, k * share * F

    def cell_mass_fn(self, sig, q, eps=None):
        """mass_fn for labels.cell_masses (asks for the cell): the modulated kernel's mass in it."""
        eps = self.eps_fixed if eps is None else eps
        Z = np.array([1 - (1 - eps) * g.masses(sig[j], q)[0]
                      for g, j in zip(self.grids, self.src_ev)])
        boxes = {}

        def fn(start, end, sel, cell):
            out = model.kernel_mass(start, end, sig[sel], q)[0]
            for k, j in enumerate(self.src_ev):
                hit = np.nonzero(sel == j)[0]
                if not len(hit):
                    continue
                key = (k, cell["cell"])
                if key not in boxes:
                    g = self.grids[k]
                    reg = geo.Region.box((cell["lon0"], cell["lon1"], cell["lat0"], cell["lat1"]))
                    boxes[key] = reg.contains(g.x0 + g.dx, g.y0 + g.dy)
                neg_in_cell = self.grids[k].masses(sig[j], q, boxes[key])[0]
                out[hit] = (out[hit] - (1 - eps) * neg_in_cell) / Z[k]
            return out
        fn.wants_cell = True
        return fn


def hit_rate(src, grid, ev, t_end, km=100.0, days=365.0):
    """Events after a source on positive and negative lobes, against the area of each.

    Events (any in ev, target box) from the source time for `days` (before t_end), within `km` of the
    epicentre and outside the near-fault zone. The area is that of the grid nodes inside the target
    region under the same conditions. Neutral: |dCFS| below THRESH_MPA.
    """
    t0 = src["head"]["t"]
    dx, dy = ev.x - src["x"], ev.y - src["y"]
    sel = (ev.t > t0) & (ev.t < min(t0 + days, t_end)) & ev.target & (np.hypot(dx, dy) < km)
    i = np.rint((dx[sel] + GRID_HALF_KM) / GRID_KM).astype(int)
    j = np.rint((dy[sel] + GRID_HALF_KM) / GRID_KM).astype(int)
    n = len(grid.h)
    node = j * n + i
    c, near = grid.dcfs[node], grid.near[node]
    ok = ~near
    area = (np.hypot(grid.dx, grid.dy) < km) & grid.inside & ~grid.near

    def shares(v, m):
        tot = max(int(m.sum()), 1)
        return {"positive": float(np.sum(m & (v > THRESH_MPA)) / tot),
                "negative": float(np.sum(m & (v < -THRESH_MPA)) / tot),
                "neutral": float(np.sum(m & (np.abs(v) <= THRESH_MPA)) / tot), "n": int(m.sum())}
    return {"events": shares(c, ok), "area": shares(grid.dcfs, area),
            "events_near_fault": int(near.sum())}


def scaled(src, factor):
    """The source with rupture length and width times `factor`, slip rescaled to keep the moment."""
    out = dict(src)
    out["length_km"] = src["length_km"] * factor
    out["width_km"] = src["width_km"] * factor
    out["slip_m"] = src["slip_m"] / factor ** 2
    half_dz = 0.5 * out["width_km"] * np.sin(np.radians(src["dip"]))
    out["depth_km"] = max(src["gcmt"]["c_depth_km"], TOP_KM + half_dz)
    return out
