"""Does the change of AFAD's reported magnitude at 2014 harm the contrast labels of 2014-2015?

The training-year fit is run forward on the validation years (labels with --end 2016-01-01).
Nothing is refitted and no physical-data model is involved; these are checks of the labels.

Criterion. Written on 2026-12-01, before this module or the forward run had computed anything
on 2014-2015. (The catalog summary of 30 November had shown yearly counts, b-values and
magnitude types of 2014-2016 once; see the lab report's deviation note.)

The contrast labels cancel any factor common to all cells of a window. The change to Mw can
therefore harm them in two ways only: if it is not common across the region, or if it changes
the balance between the triggered and the background part of the expectation, which the
magnitudes of the parent events set through exp(alpha m). Each validation year is judged
against the same statistic in the five training years.

  C1, common factor. Observed and expected counts over the kept cell-days are summed in the
      eight sub-areas of the per-area check. The dispersion is sum_a z_a^2 with
      z_a = (O_a - R E_a) / sqrt(R E_a) and R the year's overall ratio. A validation year is
      flagged when its dispersion exceeds both 18.48 (the 99% point of chi-square with 7
      degrees of freedom) and the largest training-year value.
  C2, triggering balance. On 14-day windows of the kept cell-days of a year, the shares are
      taken proportional to E_background + kappa E_triggered and kappa is estimated by
      maximum conditional likelihood. A magnitude shift of delta units gives
      kappa = exp(alpha delta). A validation year is flagged when its kappa lies outside
      [1/1.5, 1.5] (a shift of about 0.25 units at the fitted alpha) and outside the range of
      the five training-year values.
  C3, magnitude distribution. The b-value at the cutoff, all types, of each validation year
      is flagged when it lies outside the range of the five training-year values.

Reading. No flag: the validation labels are used as built. C1: the labels of that year are not
used without a regional treatment. C2: the triggered part needs rescaling before use. C3 alone:
the contrasts stand, since a common factor cancels, but the plain ETAS score of that year does
not. Reported and not judged: the yearly ratio of observed to expected counts (it cancels from
the contrasts), the gain of the ETAS shares over background-only shares, the magnitude types.

Deviation, 2026-12-01, after the first run (runs/m35/valcheck_2014_2015). C2 as written cannot
judge anything: kappa ran to its upper bound of 50 in all seven years, the five training years
included. The expectation of a window contains the aftershocks of the events inside the same
window, so cells with events always gain from more triggered weight. C2 is replaced by C2e,
written before it was computed; the band and the rule against the training range are unchanged.

  C2e, triggering balance at the events. For the events on kept cell-days of a year, the
      intensity is taken as r (b_i + kappa t_i), with b_i and t_i the background and triggered
      parts of the training fit at event i (history strictly before the event) and r a free
      common factor. With B and T the expected background and triggered counts over the kept
      cell-days of the year, r is profiled out and kappa maximises
      sum_i log(b_i + kappa t_i) - n log(B + kappa T).
      Flagged as C2: outside [1/1.5, 1.5] and outside the range of the training-year values.

The window kappa stays in the output as kappa_window, for the record.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from etas_forecasting import labels

CHI2_7_99 = 18.48
KAPPA_BAND = (1 / 1.5, 1.5)


def area_index(cells, lon_edges, lat_edges):
    """Sub-area number of each cell by its centre, and the sub-area names."""
    lon = np.array([c["lon"] for c in cells])
    lat = np.array([c["lat"] for c in cells])
    i = np.searchsorted(lon_edges, lon, side="right") - 1
    j = np.searchsorted(lat_edges, lat, side="right") - 1
    names = [f"{lon_edges[a]:g}-{lon_edges[a + 1]:g}E {lat_edges[b]:g}-{lat_edges[b + 1]:g}N"
             for a in range(len(lon_edges) - 1) for b in range(len(lat_edges) - 1)]
    return i * (len(lat_edges) - 1) + j, names


def dispersion(O_a, E_a):
    """Overall ratio R and sum of squared standardised departures from it."""
    R = O_a.sum() / E_a.sum()
    ok = E_a > 0
    z = (O_a[ok] - R * E_a[ok]) / np.sqrt(R * E_a[ok])
    return float(R), float(np.sum(z ** 2))


def kappa(Ow, Ebw, Etw):
    """kappa maximising the conditional likelihood of shares E_bg + kappa E_tr.

    Returns:
        (kappa, log-likelihood gain over kappa = 1).
    """
    f = lambda lk: -labels.conditional_loglik(Ow, Ebw + np.exp(lk) * Etw)
    res = minimize_scalar(f, bounds=(np.log(0.02), np.log(50.0)), method="bounded",
                          options={"xatol": 1e-6})
    return float(np.exp(res.x)), float(f(0.0) - res.fun)


def kappa_events(b, t, B, T):
    """kappa of C2e: maximises sum log(b_i + kappa t_i) - n log(B + kappa T).

    Returns:
        (kappa, log-likelihood gain over kappa = 1).
    """
    n = len(b)
    f = lambda lk: -(np.sum(np.log(b + np.exp(lk) * t)) - n * np.log(B + np.exp(lk) * T))
    res = minimize_scalar(f, bounds=(np.log(0.02), np.log(50.0)), method="bounded",
                          options={"xatol": 1e-6})
    return float(np.exp(res.x)), float(f(0.0) - res.fun)


def b_value(m, cut):
    """Aki maximum-likelihood b with the half-bin correction, its standard error, and n."""
    m = m[m >= cut - 1e-9]
    if len(m) < 20:
        return None, None, int(len(m))
    b = np.log10(np.e) / (m.mean() - (cut - 0.05))
    return float(b), float(b / np.sqrt(len(m))), int(len(m))


def per_year(lab, cells, lon_edges, lat_edges, window=14):
    """The C1 and C2 statistics and the reported quantities for every calendar year."""
    years = np.array([int(d[:4]) for d in lab["days"]])
    keep = lab["keep"]
    O, E, Eb = (lab[k].astype(float) for k in ("observed", "expected", "expected_background"))
    area, names = area_index(cells, lon_edges, lat_edges)
    out = {}
    for y in np.unique(years):
        d = years == y
        Oy, Ey, Eby, ky = O[:, d], E[:, d], Eb[:, d], keep[:, d]
        Ok, Ek, Ebk = np.where(ky, Oy, 0.0), np.where(ky, Ey, 0.0), np.where(ky, Eby, 0.0)
        O_a = np.bincount(area, Ok.sum(1), minlength=len(names))
        E_a = np.bincount(area, Ek.sum(1), minlength=len(names))
        R, disp = dispersion(O_a, E_a)
        Ow, Ew = labels.windows(Ok, Ek, window)
        Ebw = labels.windows(Ok, Ebk, window)[1]
        kap, kap_gain = kappa(Ow, Ebw, Ew - Ebw)
        n = Ow.sum()
        ll = labels.conditional_loglik(Ow, Ew)
        out[int(y)] = {
            "observed_all": float(Oy.sum()), "expected_all": float(Ey.sum()),
            "observed_kept": float(Ok.sum()), "expected_kept": float(Ek.sum()),
            "ratio_kept": R, "dispersion": disp, "kappa_window": kap,
            "kappa_window_loglik_gain": kap_gain,
            "expected_background_kept": float(Ebk.sum()),
            "events_in_windows": float(n),
            "gain_per_event_etas_over_background_only":
                float((ll - labels.conditional_loglik(Ow, Ebw)) / max(n, 1)),
            "areas": {nm: [float(o), float(e)] for nm, o, e in zip(names, O_a, E_a)}}
    return out


def verdict(stats, b_year, train_years, val_years):
    """Applies C1 to C3 of the module docstring. Returns flags per validation year."""
    tr_disp = [stats[y]["dispersion"] for y in train_years]
    tr_kap = [stats[y]["kappa_event"] for y in train_years]
    tr_b = [b_year[y] for y in train_years]
    out = {}
    for y in val_years:
        d, k, b = stats[y]["dispersion"], stats[y]["kappa_event"], b_year[y]
        out[int(y)] = {
            "C1_common_factor": bool(d > CHI2_7_99 and d > max(tr_disp)),
            "C2_triggering_balance": bool(not (KAPPA_BAND[0] <= k <= KAPPA_BAND[1])
                                          and not (min(tr_kap) <= k <= max(tr_kap))),
            "C3_magnitude_distribution": bool(not (min(tr_b) <= b <= max(tr_b)))}
    return {"flags": out,
            "training_ranges": {"dispersion_max": max(tr_disp), "kappa": [min(tr_kap), max(tr_kap)],
                                "b": [min(tr_b), max(tr_b)]},
            "thresholds": {"chi2_7_99": CHI2_7_99, "kappa_band": list(KAPPA_BAND)}}
