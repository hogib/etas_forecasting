"""Observed and ETAS-expected counts per grid cell and day, and contrast labels between cells.

Cells are the 0.5 degree grid of the GNSS forecasting project: row counted from 35.5 N, column from
25.5 E, ids "r{row:02d}c{col:02d}". Only cells inside the ETAS target box are used; they tile it.

Expected counts are the integral of the fitted intensity over each cell and day (the compensator),
computed from the actual history including events earlier the same day. Each trigger's spatial
kernel mass in a cell, and each background kernel's mass, use the exact ray integration of geo.py,
restricted to kernels that reach the cell.

Contrast label. For a window W, N_W is the number of target events in all cells and
pi_cW = E_cW / sum_c E_cW is the share ETAS gives to cell c. Conditional on N_W the counts are
multinomial(N_W, pi_W) under ETAS. Any factor that multiplies the intensity of all cells in W alike
(a change of magnitude calibration or of detection) cancels from pi_W. A model f scores by the
conditional log-likelihood sum_c O_cW log softmax_c(log E_cW + f_cW); the contrast residual is
O_cW - N_W pi_cW.

Mask. Inside large sequences the contrasts mostly describe the shape of the aftershock zone, which
the isotropic kernel does not follow, and GNSS records the coseismic offsets of the same events.
Cell-days within MASK_KM of the epicentre of an event of magnitude MASK_MAG or more (target or
auxiliary area, burn-in included) are masked from that event's day for MASK_DAYS days. Window sums,
N_W and the shares pi_cW are then taken over the cell-days kept.
"""
import numpy as np

from etas_forecasting import geo, model, protocol

GRID_LAT0, GRID_LON0, CELL_DEG = 35.5, 25.5, 0.5     # as gnss_forecasting/protocol.py BOX, CELL_DEG
CELL_MARGIN_KM = 45.0                                 # more than half a cell diagonal in the box
TAIL_MASS = 1e-3                                      # kernel mass ignored beyond the reach radius
MASK_MAG, MASK_KM, MASK_DAYS = 5.0, 50.0, 365.0      # chosen on the 2009-2013 labels (exploratory)


def cells_in_box(box=protocol.TARGET_BOX):
    """List of dicts: cell, row, col, lon0, lon1, lat0, lat1, lon, lat (centre)."""
    lon0, lon1, lat0, lat1 = box
    out = []
    for r in range(int(round((lat0 - GRID_LAT0) / CELL_DEG)), int(round((lat1 - GRID_LAT0) / CELL_DEG))):
        for c in range(int(round((lon0 - GRID_LON0) / CELL_DEG)),
                       int(round((lon1 - GRID_LON0) / CELL_DEG))):
            la, lo = GRID_LAT0 + r * CELL_DEG, GRID_LON0 + c * CELL_DEG
            out.append({"cell": f"r{r:02d}c{c:02d}", "row": r, "col": c, "lon0": lo,
                        "lon1": lo + CELL_DEG, "lat0": la, "lat1": la + CELL_DEG,
                        "lon": lo + CELL_DEG / 2, "lat": la + CELL_DEG / 2})
    return out


def cell_masses(cells, x, y, reach_km, mass_fn, n_theta=72):
    """Mass of each point's kernel in each cell, shape (n_points, n_cells).

    mass_fn(start, end, sel) returns the masses of points sel for the segments given.
    Kernels farther than reach_km (per point) + CELL_MARGIN_KM from the cell centre count as zero.
    """
    reach_km = np.broadcast_to(np.asarray(reach_km, float), np.shape(x))
    # A point exactly on a shared cell edge would count as inside both cells; a shift of a
    # millimetre settles it without changing any mass measurably.
    x, y = np.asarray(x, float) + 1.3e-6, np.asarray(y, float) + 0.7e-6
    M = np.zeros((len(x), len(cells)))
    for k, c in enumerate(cells):
        cx, cy = geo.project(c["lon"], c["lat"])
        sel = np.nonzero(np.hypot(x - cx, y - cy) < reach_km + CELL_MARGIN_KM)[0]
        if len(sel) == 0:
            continue
        reg = geo.Region.box((c["lon0"], c["lon1"], c["lat0"], c["lat1"]))
        start, end = reg.ray_segments(x[sel], y[sel], n_theta)
        M[sel, k] = (mass_fn(start, end, sel, c) if getattr(mass_fn, "wants_cell", False)
                     else mass_fn(start, end, sel))
    return M


def expected_counts(P, w, bg, cells, day_edges, factors=None, mode=None, n_theta=72, ext=None,
                    day_ahead=False):
    """ETAS-expected target events per cell and day.

    Args:
        P: Fitted parameters (untapered or tapered).
        w: Window of the fit (triggers w.ev, magnitudes above the cutoff w.m).
        bg: Background with the fitted phi.
        cells: From cells_in_box.
        day_edges: Day boundaries in model days, length n_days + 1.
        factors: Optional factor per day (yearly factor models).
        mode: "background" or "all" for factor fits.
        ext: Optional seqmodel.Extension on w (productivity per sequence, oriented kernel).
        day_ahead: If true, each day counts only the triggers before the day's start (a one-day
            forecast); otherwise triggers earlier the same day count too (the compensator).

    Returns:
        (E_background, E_triggered), each (n_cells, n_days).
    """
    q = P["q"]
    sig = P["D"] * np.exp(P["gamma"] * w.m)
    reach = np.sqrt(sig * (TAIL_MASS ** (-1.0 / (q - 1)) - 1))
    if ext is None:
        Mt = cell_masses(cells, w.ev.x, w.ev.y, reach,
                         lambda s, e, sel: model.kernel_mass(s, e, sig[sel], q)[0], n_theta)
    else:
        Mt = cell_masses(cells, w.ev.x, w.ev.y, reach * np.sqrt(ext.axis),
                         ext.cell_mass_fn(sig, q), n_theta)
    Mb = cell_masses(cells, bg.x, bg.y, 5 * bg.bw,
                     lambda s, e, sel: geo.gaussian_mass(s, e, bg.bw[sel]), n_theta)
    k = P["A"] * np.exp(P["alpha"] * w.m)
    if ext is not None:
        k = k * np.exp(ext.fixed_logpsi)
    table = model._taper_table(P["c"], P["p"], P["tau"]) if "tau" in P else None
    days = np.diff(day_edges)
    E_trig = np.zeros((len(cells), len(days)))
    for s in range(0, len(days), 200):
        ed = day_edges[s:s + 201]
        lag = np.clip(ed[None, :] - w.ev.t[:, None], 0, None)
        dG = np.diff(model.time_cdf(P, lag, table), axis=1)        # (n_trig, chunk)
        if day_ahead:
            dG = np.where(w.ev.t[:, None] < ed[None, :-1], dG, 0.0)
        E_trig[:, s:s + 200] = Mt.T @ (k[:, None] * dG)
    E_bg = np.outer(P["mu"] / bg.T * (Mb.T @ bg.phi), days)
    if factors is not None:
        E_bg = E_bg * factors[None, :]
        if mode == "all":
            E_trig = E_trig * factors[None, :]
    return E_bg, E_trig


def event_cells(w, cells, day_edges):
    """Cell index and day index of each target event (-1 or out of range when outside)."""
    lon, lat, t = w.ev.lon[w.tgt], w.ev.lat[w.tgt], w.ev.t[w.tgt]
    r = np.floor((lat - GRID_LAT0) / CELL_DEG).astype(int)
    c = np.floor((lon - GRID_LON0) / CELL_DEG).astype(int)
    index = {(cl["row"], cl["col"]): i for i, cl in enumerate(cells)}
    ci = np.array([index.get((a, b), -1) for a, b in zip(r, c)])
    return ci, np.searchsorted(day_edges, t, side="right") - 1


def observed_counts(w, cells, day_edges):
    """Target events per cell and day, (n_cells, n_days)."""
    ci, di = event_cells(w, cells, day_edges)
    O = np.zeros((len(cells), len(day_edges) - 1), dtype=np.int32)
    ok = (ci >= 0) & (di >= 0) & (di < O.shape[1])
    np.add.at(O, (ci[ok], di[ok]), 1)
    return O, int((~ok).sum())


def mask_after_large(ev, cells, day_edges, mag=MASK_MAG, km=MASK_KM, days=MASK_DAYS):
    """Boolean (n_cells, n_days), True where the cell-day is kept."""
    cx, cy = geo.project(np.array([c["lon"] for c in cells]), np.array([c["lat"] for c in cells]))
    keep = np.ones((len(cells), len(day_edges) - 1), bool)
    day_start = day_edges[:-1]
    for i in np.nonzero(ev.m >= mag)[0]:
        t0 = np.floor(ev.t[i] - day_edges[0]) + day_edges[0]          # start of the event's day
        hit = (day_start >= t0) & (day_start < t0 + days)
        if not hit.any():
            continue
        near = np.hypot(cx - ev.x[i], cy - ev.y[i]) < km
        keep[np.ix_(near, hit)] = False
    return keep


def windows(O, E, length):
    """Sums over consecutive non-overlapping windows of `length` days (a partial last window is dropped)."""
    n = O.shape[1] // length
    cut = n * length
    return (O[:, :cut].reshape(len(O), n, length).sum(-1),
            E[:, :cut].reshape(len(E), n, length).sum(-1))


def contrast(Ow, Ew):
    """Contrast residuals O - N pi per cell and window, the shares pi, and N."""
    N = Ow.sum(0)
    pi = Ew / Ew.sum(0, keepdims=True)
    return Ow - N[None, :] * pi, pi, N


def conditional_loglik(Ow, Ew, f=None):
    """Multinomial log-likelihood of the cell counts given each window's total (without the
    multinomial coefficient, which does not depend on the model)."""
    pos = Ew > 0                                   # masked cell-windows have Ew = 0 and Ow = 0
    lg = np.where(pos, np.log(np.where(pos, Ew, 1.0)) + (0.0 if f is None else f), -np.inf)
    top = lg.max(0)
    lg = lg - np.log(np.exp(lg - top).sum(0)) - top
    return float(np.sum(np.where(pos, Ow * lg, 0.0)))
