"""Why the fit under-predicts the large sequences: productivity by parent magnitude, and
observed against expected counts around each large event by time since it. Training years only.

Two views of a fitted model.

Parents. For trigger j, the observed number of direct aftershocks is sum_i h_ij / lambda_i over
the target events i (the probability that i is a child of j), and the expected number is
k(m_j) times the share of j's time kernel inside the window times the share of its spatial
kernel inside the target region. At the maximum of the likelihood the two sums agree over all
triggers, and so do their magnitude-weighted sums, so the fit is right on average and in its
linear trend with magnitude; a departure can only show as curvature or event by event.

Sequences. For a head event of magnitude HEAD_MAG or more, the observed and expected counts
of the cell-day labels (unmasked) are summed over the cells whose centre lies within `km` of
the epicentre, in bins of days since the event's day. The expectation is the full conditional
intensity given the actual history, secondary aftershocks included. Expected below observed
early and above it late points to the decay; below it throughout points to the productivity.
A head within `km` and `days` of an earlier head is attached to that head and not listed.
"""
import numpy as np

from etas_forecasting import geo, model

HEAD_MAG = 5.5
LAG_EDGES = (0, 1, 3, 10, 30, 100, 365)
MAG_EDGES = (3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 9.9)


def parents(P, w, u_t):
    """Observed and expected direct aftershocks per trigger of the window, shape (n_events,)."""
    mj = w.m[w.pj]
    sig = P["D"] * np.exp(P["gamma"] * mj)
    h = (P["A"] * np.exp(P["alpha"] * mj) * np.exp(model.log_g(P, w.tau))
         * (P["q"] - 1) / (np.pi * sig) * (1 + w.r2 / sig) ** (-P["q"]))
    lam = P["mu"] * u_t + np.bincount(w.pi, h, minlength=w.n_t)
    obs = np.bincount(w.pj, h / lam[w.pi], minlength=len(w.ev))
    k = P["A"] * np.exp(P["alpha"] * w.m)
    F = model.kernel_mass(w.start, w.end, P["D"] * np.exp(P["gamma"] * w.m), P["q"])[0]
    share = model.time_cdf(P, w.tau_e) - model.time_cdf(P, w.tau_s)
    return obs, k * share * F, k


def by_magnitude(mag, obs, exp, k, edges=MAG_EDGES):
    """Rows per parent-magnitude bin: parents, observed and expected direct aftershocks."""
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (mag >= lo - 1e-9) & (mag < hi - 1e-9)
        rows.append({"mag_from": lo, "mag_to": hi, "parents": int(sel.sum()),
                     "observed": float(obs[sel].sum()), "expected": float(exp[sel].sum()),
                     "k_unlimited": float(k[sel].sum())})
    return rows


def heads(ev, mag_abs, t1, t2, km, days, head_mag=HEAD_MAG):
    """Indices of head events in [t1, t2), in time order, without those inside an earlier head's zone."""
    out = []
    for i in np.nonzero((mag_abs >= head_mag - 1e-9) & (ev.t >= t1) & (ev.t < t2) & ev.target)[0]:
        if any(ev.t[i] - ev.t[j] < days and np.hypot(ev.x[i] - ev.x[j], ev.y[i] - ev.y[j]) < km
               for j in out):
            continue
        out.append(int(i))
    return out


def lag_table(ev, i, cells, day_edges, O, E, km, edges=LAG_EDGES):
    """Observed and expected counts near head i per bin of days since its day."""
    cx, cy = geo.project(np.array([c["lon"] for c in cells]), np.array([c["lat"] for c in cells]))
    near = np.hypot(cx - ev.x[i], cy - ev.y[i]) < km
    d0 = int(np.floor(ev.t[i] - day_edges[0]))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        a, b = d0 + lo, min(d0 + hi, O.shape[1])
        if a >= O.shape[1]:
            break
        rows.append({"day_from": lo, "day_to": hi, "days_in_window": b - a,
                     "observed": float(O[near, a:b].sum()), "expected": float(E[near, a:b].sum())})
    before = slice(max(d0 - 365, 0), d0)
    return {"cells": int(near.sum()), "rows": rows,
            "year_before": {"days": before.stop - before.start,
                            "observed": float(O[near, before].sum()),
                            "expected": float(E[near, before].sum())}}
