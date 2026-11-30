"""etas-forecasting {check-catalog, fit, score, plot, areas, labels}.

    etas-forecasting check-catalog --catalog data/catalog/X.csv --out runs/catalog_check
    etas-forecasting fit --catalog X.csv --mag-min 3.5 --fit-start 2009-01-01 \
        --fit-end 2014-01-01 --burn-start 2007-01-01 --out runs/m35
    etas-forecasting score --run runs/m35_2012 --end 2014-01-01
    etas-forecasting plot --run runs/m35 --out lab_report/figures
    etas-forecasting areas --run runs/m35
    etas-forecasting labels --run runs/m35 --out runs/m35/labels

Every command refuses windows that reach past 2014-01-01 (validation and test).
Outputs go to a temporary name first; provenance.json is written last.
"""
import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from etas_forecasting import catalog, geo, labels, model, protocol


def _git_commit():
    try:
        root = Path(__file__).resolve().parents[2]
        c = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (c or "none") + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def _write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist()
                              if isinstance(o, np.ndarray) else float(o)))
    tmp.replace(path)


def _provenance(out_dir, extra):
    _write_json(out_dir / "provenance.json", {
        "argv": sys.argv, "commit": _git_commit(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__},
        "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **extra})


def _logger(path):
    f = open(path, "a", buffering=1)

    def log(s):
        line = f"{dt.datetime.now():%H:%M:%S} {s}"
        print(line, flush=True)
        f.write(line + "\n")
    return log


def _fresh_dir(path):
    path = Path(path)
    if (path / "provenance.json").exists():
        sys.exit(f"{path} holds a finished run; choose another --out")
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_catalog(a):
    out = _fresh_dir(a.out)
    rows = []
    for name, box in (("target", protocol.TARGET_BOX), ("aux", protocol.AUX_BOX)):
        t, bad = catalog.completeness_table(a.catalog, box, a.start, a.end)
        t.insert(0, "box", name)
        rows.append(t)
    table = pd.concat(rows, ignore_index=True)
    if table.empty:
        print("no events", file=sys.stderr)
        return 1
    table.to_csv(out / "completeness.csv.tmp", index=False)
    (out / "completeness.csv.tmp").replace(out / "completeness.csv")
    print(table[table.box == "target"].to_string(index=False))
    _provenance(out, {"catalog": a.catalog, "catalog_sha256": catalog.sha256(a.catalog),
                      "unparseable_dates": bad, "start": a.start, "end": a.end})
    return 0


def _build(a, end):
    region = geo.Region.box(protocol.TARGET_BOX)
    ev = catalog.load(a.catalog, a.mag_min, a.burn_start, end, region)
    return region, ev


def fit_cmd(a):
    out = _fresh_dir(a.out)
    log = _logger(out / "fit.log")
    t_start, t_end = np.datetime64(a.fit_start), np.datetime64(a.fit_end)
    region, ev = _build(a, t_end)
    t1, t2 = float(protocol.to_days(t_start)), float(protocol.to_days(t_end))
    w = model.Window(ev, a.mag_min, t1, t2, region, a.n_theta)
    log(f"{len(ev)} events M>={a.mag_min} from {a.burn_start}; {w.n_t} targets in "
        f"[{a.fit_start}, {a.fit_end}); {len(w.pi)} pairs; target area {region.area:.0f} km^2")
    if w.n_t < 50:
        log("fewer than 50 target events; nothing fitted")
        return 1
    bg = model.Background(w.x_t, w.y_t, t2 - t1, region, n_p=a.n_p, eps=a.eps,
                          n_theta=a.n_theta)
    t0 = time.time()
    periods = None
    if a.yearly_background and a.yearly_catalog:
        log("--yearly-background and --yearly-catalog exclude each other")
        return 1
    if a.yearly_background or a.yearly_catalog:
        ed = pd.date_range(a.fit_start, a.fit_end, freq="YS")
        if str(ed[0].date()) != a.fit_start or str(ed[-1].date()) != a.fit_end:
            log("--yearly-background needs a window from 1 January to 1 January")
            return 1
        mode = "all" if a.yearly_catalog else "background"
        periods = model.Periods(protocol.to_days(ed.to_numpy("datetime64[s]")), w, mode)
        log(f"factor per calendar year on the {'whole intensity' if mode == 'all' else 'background'}"
            f", {periods.K} periods, first fixed at 1")
    res = model.fit(w, bg, init=model.INIT_TAPERED if a.taper else model.INIT, periods=periods,
                    outer_max=a.outer_max, log=log)
    log(f"fit done in {time.time() - t0:.0f} s, converged={res['converged']}, "
        f"nll {res['nll']:.3f}")

    # Diagnostics on the fit window.
    u_t = bg.density(w.x_t, w.y_t)
    bpart, tpart = model.intensity_parts(res["theta"], w, u_t, periods)
    Lam = model.transformed_times(res["theta"], w, bg.expected(1.0), periods)
    gaps = np.diff(np.r_[0.0, Lam])
    from scipy.stats import kstest
    ks = kstest(gaps, "expon")
    m_t = ev.m[w.tgt]
    b = np.log10(np.e) / (m_t.mean() - (a.mag_min - 0.05))
    # Poisson reference: the same smoothing with all events as background.
    mu0 = w.n_t / bg.expected(t2 - t1, phi=np.ones(w.n_t))
    ll_pois = float(np.sum(np.log(mu0 * bg.density(w.x_t, w.y_t, phi=np.ones(w.n_t)))) - w.n_t)

    # Observed and expected counts per calendar year of the fit window.
    years = pd.date_range(a.fit_start, a.fit_end, freq="YS")
    ty = protocol.to_days(years.to_numpy("datetime64[s]"))
    ti = ev.t[w.tgt]
    total = float(np.sum(np.log(bpart + tpart)) + res["nll"])  # the likelihood's integral
    lam_y = np.interp(ty, np.r_[t1, ti, t2], np.r_[0.0, Lam, total])
    yearly = {"year_start": [str(y.date()) for y in years[:-1]],
              "observed": np.histogram(ti, bins=ty)[0].tolist(),
              "expected": np.diff(lam_y).tolist()}
    log("per year observed / expected: " + ", ".join(
        f"{y[:4]} {o}/{e:.0f}" for y, o, e in zip(yearly["year_start"], yearly["observed"],
                                                   yearly["expected"])))

    ev_t = ev.subset(w.tgt)
    table = pd.DataFrame({
        "event_id": ev_t.event_id, "time": protocol.from_days(ev_t.t).astype(str),
        "lon": ev_t.lon, "lat": ev_t.lat, "mag": ev_t.m, "mag_type": ev_t.mag_type,
        "phi": bg.phi, "bandwidth_km": bg.bw, "lambda_background": bpart,
        "lambda_triggered": tpart, "transformed_time": Lam})
    table.to_csv(out / "events.csv.tmp", index=False)
    (out / "events.csv.tmp").replace(out / "events.csv")

    lon_g = np.arange(protocol.TARGET_BOX[0], protocol.TARGET_BOX[1] + 1e-9, 0.05)
    lat_g = np.arange(protocol.TARGET_BOX[2], protocol.TARGET_BOX[3] + 1e-9, 0.05)
    LO, LA = np.meshgrid(lon_g, lat_g)
    gx, gy = geo.project(LO.ravel(), LA.ravel())
    u_grid = (res["params"]["mu"] * bg.density(gx, gy)).reshape(LO.shape)
    np.savez_compressed(out / "background.tmp.npz", lon=lon_g, lat=lat_g, rate=u_grid)
    (out / "background.tmp.npz").replace(out / "background.npz")

    summary = {
        "settings": {k: v for k, v in vars(a).items() if k != "func"},
        "n_events_loaded": len(ev), "n_targets": w.n_t, "target_area_km2": region.area,
        "params": res["params"], "nll": res["nll"], "converged": res["converged"],
        "rounds": res["rounds"], "history": res["history"],
        "b_value_aki": b, "branching_ratio": model.branching_ratio(res["params"], b),
        "background_events": float(bg.phi.sum()), "background_share": float(bg.phi.mean()),
        "loglik_etas": -res["nll"], "loglik_poisson_smoothed": ll_pois,
        "info_gain_per_event_in_sample": (-res["nll"] - ll_pois) / w.n_t,
        "yearly": yearly,
        "transformed_time_total": float(Lam[-1]), "ks_interevent_exp": {
            "statistic": float(ks.statistic), "pvalue": float(ks.pvalue)},
    }
    _write_json(out / "fit.json", summary)
    _provenance(out, {"catalog": a.catalog, "catalog_sha256": catalog.sha256(a.catalog),
                      "outputs": ["fit.json", "events.csv", "background.npz", "fit.log"]})
    log(f"wrote {out}")
    return 0


def _rebuild_fit(run_dir):
    s = json.loads((run_dir / "fit.json").read_text())
    st = argparse.Namespace(**s["settings"])
    region = geo.Region.box(protocol.TARGET_BOX)
    ev = catalog.load(st.catalog, st.mag_min, st.burn_start, np.datetime64(st.fit_end), region)
    t1 = float(protocol.to_days(np.datetime64(st.fit_start)))
    t2 = float(protocol.to_days(np.datetime64(st.fit_end)))
    w = model.Window(ev, st.mag_min, t1, t2, region, st.n_theta)
    bg = model.Background(w.x_t, w.y_t, t2 - t1, region, n_p=st.n_p, eps=st.eps,
                          n_theta=st.n_theta)
    bg.phi = pd.read_csv(run_dir / "events.csv")["phi"].to_numpy()
    assert len(bg.phi) == w.n_t
    return s, st, region, w, bg


def score_cmd(a):
    """Scores a fitted model on the window from its fit end to --end (training years only)."""
    run = Path(a.run)
    s, st, region, wf, bg = _rebuild_fit(run)
    end = np.datetime64(a.end)
    ev = catalog.load(st.catalog, st.mag_min, st.burn_start, end, region)
    t1 = float(protocol.to_days(np.datetime64(st.fit_end)))
    t2 = float(protocol.to_days(end))
    w = model.Window(ev, st.mag_min, t1, t2, region, st.n_theta)
    if w.n_t == 0:
        print("no events in the scoring window", file=sys.stderr)
        return 1
    if "r1" in s["params"]:
        print("a fit with yearly background factors has no factor for later years; "
              "not scored", file=sys.stderr)
        return 1
    theta = model.to_theta(s["params"])
    u_t = bg.density(w.x_t, w.y_t)
    f, _ = model.objective(theta, w, u_t, bg.expected(t2 - t1))
    ones = np.ones(wf.n_t)
    mu0 = wf.n_t / bg.expected(wf.t2 - wf.t1, phi=ones)
    ll_p = float(np.sum(np.log(mu0 * bg.density(w.x_t, w.y_t, phi=ones)))
                 - mu0 * bg.expected(t2 - t1, phi=ones))
    bpart, tpart = model.intensity_parts(theta, w, u_t)
    Lam = model.transformed_times(theta, w, bg.expected(1.0))
    # Monthly comparison of expected and observed counts.
    months = pd.date_range(str(st.fit_end), str(a.end), freq="MS")
    tm = protocol.to_days(months.to_numpy("datetime64[s]"))
    ti = ev.t[w.tgt]
    lam_at = np.interp(tm, np.r_[t1, ti], np.r_[0.0, Lam])
    exp_m = np.diff(lam_at)
    obs_m = np.histogram(ti, bins=tm)[0]
    out = {
        "run": str(run), "window": [str(st.fit_end), str(a.end)], "n_events": w.n_t,
        "loglik_etas": -float(f), "loglik_poisson_smoothed": ll_p,
        "info_gain_per_event": (-float(f) - ll_p) / w.n_t,
        "expected_etas": float(np.sum(np.log(bpart + tpart)) + f),
        "expected_poisson": float(mu0 * bg.expected(t2 - t1, phi=ones)),
        "share_background_mean": float(np.mean(bpart / (bpart + tpart))),
        "monthly": {"month_start": [str(m.date()) for m in months[:-1]],
                    "expected_etas": exp_m.tolist(), "observed": obs_m.tolist()},
    }
    name = f"score_{a.end}.json"
    _write_json(run / name, out)
    print(json.dumps({k: v for k, v in out.items() if k != "monthly"}, indent=2))
    return 0

# Sub-boxes of the target box for the per-area check: four longitude bands, split at 39N.
AREA_LON = (26.0, 31.0, 36.0, 40.0, 45.0)
AREA_LAT = (36.0, 39.0, 42.0)


def areas_cmd(a):
    """Observed and expected counts per sub-box and calendar year of a fit window.

    A year that is low by the same factor in every sub-box points to the catalog
    or network; a year low only in some sub-boxes points to a real rate change.
    """
    run = Path(a.run)
    s, st, region, w, bg = _rebuild_fit(run)
    P = s["params"]
    r_year = np.r_[1.0, [P[f"r{k}"] for k in range(1, 99) if f"r{k}" in P]]
    years = pd.date_range(st.fit_start, st.fit_end, freq="YS")
    ty = protocol.to_days(years.to_numpy("datetime64[s]"))
    ev = w.ev
    k = P["A"] * np.exp(P["alpha"] * w.m)                       # productivity per trigger
    sig = P["D"] * np.exp(P["gamma"] * w.m)
    table = model._taper_table(P["c"], P["p"], P["tau"]) if "tau" in P else None
    xt, yt = w.x_t, w.y_t
    ti = ev.t[w.tgt]
    mt = ev.mag_type[w.tgt]
    rows = []
    for i, (lo0, lo1) in enumerate(zip(AREA_LON[:-1], AREA_LON[1:])):
        for j, (la0, la1) in enumerate(zip(AREA_LAT[:-1], AREA_LAT[1:])):
            sub = geo.Region.box((lo0, lo1, la0, la1))
            st_t, en_t = sub.ray_segments(ev.x, ev.y, st.n_theta)
            mass_trig = model.kernel_mass(st_t, en_t, sig, P["q"])[0]
            st_b, en_b = sub.ray_segments(bg.x, bg.y, st.n_theta)
            mass_bg = geo.gaussian_mass(st_b, en_b, bg.bw)
            inside = sub.contains(xt, yt)
            for y0, y1, ylab in zip(ty[:-1], ty[1:], years[:-1]):
                lag1 = np.clip(y1 - ev.t, 0, None)
                lag0 = np.clip(y0 - ev.t, 0, None)
                cdf = (model.time_cdf(P, lag1, table) - model.time_cdf(P, lag0, table))
                cdf = np.where(ev.t < y1, cdf, 0.0)
                e_trig = float(np.sum(k * cdf * mass_trig))
                ky = int(ylab.year) - int(years[0].year)
                r_y = r_year[ky] if len(r_year) > 1 else 1.0
                e_bg = float(r_y * P["mu"] * (y1 - y0) / bg.T * np.sum(bg.phi * mass_bg))
                if getattr(st, "yearly_catalog", False):
                    e_trig *= r_y
                sel = inside & (ti >= y0) & (ti < y1)
                types = pd.Series(mt[sel]).value_counts().to_dict()
                rows.append({"area": f"{lo0:g}-{lo1:g}E {la0:g}-{la1:g}N",
                             "year": int(ylab.year), "observed": int(sel.sum()),
                             "expected_background": e_bg, "expected_triggered": e_trig,
                             "expected": e_bg + e_trig,
                             "mag_types": {str(t): int(n) for t, n in types.items()}})
    df = pd.DataFrame(rows)
    # Sum over areas must reproduce the fit's yearly expected counts.
    # Runs fitted before fit.json carried "yearly" skip this check.
    tot = df.groupby("year")["expected"].sum().to_numpy()
    check = None
    if "yearly" in s:
        check = float(np.max(np.abs(tot - np.asarray(s["yearly"]["expected"]))))
    out = {"run": str(run), "areas_lon": AREA_LON, "areas_lat": AREA_LAT,
           "expected_per_year_all_areas": tot.tolist(),
           "check_sum_vs_fit_yearly_max_abs": check, "rows": rows}
    _write_json(run / "areas.json", out)
    piv = df.pivot(index="area", columns="year", values=["observed", "expected"])
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(piv.round(0).astype(int))
        print("expected per year, all areas:", np.round(tot, 1))
        print("sum over areas minus fit's yearly expected, max abs:", check)
    return 0


def labels_cmd(a):
    """Observed and expected counts per 0.5 degree cell and day of a fit window, and
    contrast-label diagnostics on windows of --window days."""
    run = Path(a.run)
    out = _fresh_dir(a.out)
    s, st, region, w, bg = _rebuild_fit(run)
    P = s["params"]
    cells = labels.cells_in_box()
    days = pd.date_range(st.fit_start, st.fit_end, freq="D")
    edges = protocol.to_days(days.to_numpy("datetime64[s]")).astype(float)
    factors, mode = None, None
    if "r1" in P:
        mode = "all" if getattr(st, "yearly_catalog", False) else "background"
        r = np.r_[1.0, [P[f"r{k}"] for k in range(1, 99) if f"r{k}" in P]]
        factors = r[days[:-1].year - days[0].year]
    t0 = time.time()
    E_bg, E_tr = labels.expected_counts(P, w, bg, cells, edges, factors, mode, st.n_theta)
    O, outside = labels.observed_counts(w, cells, edges)
    E = E_bg + E_tr
    print(f"{len(cells)} cells x {O.shape[1]} days in {time.time() - t0:.0f} s; "
          f"{O.sum()} events in cells, {outside} outside")
    # Totals per year against the fit's own yearly expectation.
    yr = days[:-1].year.to_numpy()
    per_year = {int(y): (int(O[:, yr == y].sum()), float(E[:, yr == y].sum())) for y in np.unique(yr)}
    print("per year observed / expected:", {y: (o, round(e, 1)) for y, (o, e) in per_year.items()})
    ref = None
    if "yearly" in s:
        ref = s["yearly"]["expected"]
    elif (run / "areas.json").exists():
        ref = json.loads((run / "areas.json").read_text()).get("expected_per_year_all_areas")
    check = None if ref is None else float(np.max(np.abs(
        np.array([e for _, e in per_year.values()]) - np.asarray(ref))))
    print("max abs difference to the fit's yearly expectation:", check)

    keep = labels.mask_after_large(w.ev, cells, edges, a.mask_mag, a.mask_km, a.mask_days)
    print(f"mask: M>={a.mask_mag} within {a.mask_km:g} km for {a.mask_days:g} days; "
          f"{1 - keep.mean():.3f} of cell-days and {1 - O[keep].sum() / O.sum():.3f} of events masked")
    full = {"observed": O, "expected": E}
    O, E, E_bg_k = np.where(keep, O, 0), np.where(keep, E, 0.0), np.where(keep, E_bg, 0.0)

    # Contrast diagnostics on non-overlapping windows, over the kept cell-days.
    Ow, Ew = labels.windows(O, E, a.window)
    res, pi, N = labels.contrast(Ow, Ew)
    ll_etas = labels.conditional_loglik(Ow, Ew)
    ll_unif = labels.conditional_loglik(Ow, np.where(Ew > 0, 1.0, 0.0))
    Eb_w = labels.windows(O, E_bg_k, a.window)[1]
    ll_bg = labels.conditional_loglik(Ow, Eb_w)
    n_ev = int(N.sum())
    diag = {"window_days": a.window, "n_windows": int(Ow.shape[1]), "events": n_ev,
            "conditional_loglik_etas": ll_etas,
            "conditional_loglik_background_only": ll_bg,
            "conditional_loglik_uniform": ll_unif,
            "gain_per_event_etas_over_background_only": (ll_etas - ll_bg) / n_ev,
            "gain_per_event_etas_over_uniform": (ll_etas - ll_unif) / n_ev,
            "max_abs_diff_yearly": check, "events_outside_cells": outside,
            "mask": {"mag": a.mask_mag, "km": a.mask_km, "days": a.mask_days,
                     "cell_days_masked": float(1 - keep.mean()),
                     "events_masked": float(1 - O.sum() / full["observed"].sum())}}
    print(json.dumps(diag, indent=2))

    tmp = out / "labels.tmp.npz"
    np.savez_compressed(tmp, cells=np.array([c["cell"] for c in cells]),
                        days=np.array([str(d.date()) for d in days[:-1]]),
                        observed=full["observed"].astype(np.int16),
                        expected=full["expected"].astype(np.float32),
                        expected_background=E_bg.astype(np.float32), keep=keep)
    tmp.replace(out / "labels.npz")
    pd.DataFrame(cells).to_csv(out / "cells.csv", index=False)
    _write_json(out / "diagnostics.json", {**diag, "per_year": per_year})
    _provenance(out, {"run": str(run), "fit_settings": s["settings"],
                      "outputs": ["labels.npz", "cells.csv", "diagnostics.json"]})
    if O.sum() == 0:
        print("no events in any cell", file=sys.stderr)
        return 1
    return 0


def plot_cmd(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    run = Path(a.run)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = json.loads((run / "fit.json").read_text())
    evs = pd.read_csv(run / "events.csv", parse_dates=["time"])
    bgz = np.load(run / "background.npz")
    tag = a.tag or run.name

    coast = []
    cpath = Path(a.basemap) / "ne_10m_coastline.geojson"
    if cpath.exists():
        for f in json.loads(cpath.read_text())["features"]:
            g = f["geometry"]
            for ln in (g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]):
                ln = np.asarray(ln)
                if ln[:, 0].max() > 24 and ln[:, 0].min() < 47 and ln[:, 1].max() > 34 \
                        and ln[:, 1].min() < 44:
                    coast.append(ln)

    # Background rate map, events per year per 100 km^2.
    fig, ax = plt.subplots(figsize=(8.0, 3.6), layout="constrained")
    rate = bgz["rate"] * 365.25 * 100
    im = ax.pcolormesh(bgz["lon"], bgz["lat"], rate, cmap="Blues",
                       norm=LogNorm(vmin=max(rate.max() * 1e-3, 1e-4), vmax=rate.max()),
                       shading="nearest", rasterized=True)
    for ln in coast:
        ax.plot(ln[:, 0], ln[:, 1], color="0.35", lw=0.5)
    ax.set_xlim(protocol.TARGET_BOX[0], protocol.TARGET_BOX[1])
    ax.set_ylim(protocol.TARGET_BOX[2], protocol.TARGET_BOX[3])
    ax.set_aspect(1 / np.cos(np.radians(39)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label(f"Background M≥{s['settings']['mag_min']}\nper year per 100 km²")
    fig.savefig(out / f"background_{tag}.pdf")
    plt.close(fig)

    # Cumulative counts: all events, expected background share, and the model's expectation.
    fig, ax = plt.subplots(figsize=(7.0, 3.2), layout="constrained")
    t = evs["time"]
    ax.plot(t, np.arange(1, len(t) + 1), color="#0f4a96", lw=1.6, label="All events")
    ax.plot(t, np.cumsum(evs["phi"]), color="#519ced", lw=1.6, label="Background (sum of φ)")
    ax.plot(t, evs["transformed_time"], color="0.45", lw=1.0, ls="--",
            label="Expected by the fitted model")
    ax.set_ylabel("Cumulative events")
    ax.grid(axis="y", color="0.9", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(out / f"cumulative_{tag}.pdf")
    plt.close(fig)

    # Transformed-time residual: observed index minus transformed time.
    fig, ax = plt.subplots(figsize=(7.0, 2.6), layout="constrained")
    n = np.arange(1, len(t) + 1)
    lam = evs["transformed_time"].to_numpy()
    ax.plot(lam, n - lam, color="#0f4a96", lw=1.2)
    band = 1.96 * np.sqrt(np.maximum(lam, 1))
    ax.fill_between(lam, -band, band, color="0.9", lw=0)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Transformed time (expected events)")
    ax.set_ylabel("Observed − expected")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(out / f"residual_{tag}.pdf")
    plt.close(fig)
    print(f"wrote figures for {tag} to {out}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="etas-forecasting", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)

    c = sub.add_parser("check-catalog")
    c.add_argument("--catalog", required=True)
    c.add_argument("--start", default="2005-01-01")
    c.add_argument("--end", default=str(protocol.VAL_START))
    c.add_argument("--out", required=True)
    c.set_defaults(func=check_catalog)

    f = sub.add_parser("fit")
    f.add_argument("--catalog", required=True)
    f.add_argument("--mag-min", type=float, default=3.5)
    f.add_argument("--fit-start", default=str(protocol.TRAIN_START))
    f.add_argument("--fit-end", default=str(protocol.VAL_START))
    f.add_argument("--burn-start", default="2007-01-01")
    f.add_argument("--n-p", type=int, default=15)
    f.add_argument("--eps", type=float, default=5.0)
    f.add_argument("--n-theta", type=int, default=72)
    f.add_argument("--outer-max", type=int, default=25)
    f.add_argument("--taper", action="store_true",
                   help="Omori decay with an exponential cutoff time (a ninth parameter)")
    f.add_argument("--yearly-background", action="store_true",
                   help="one background factor per calendar year, the first fixed at 1")
    f.add_argument("--yearly-catalog", action="store_true",
                   help="one factor per calendar year on the whole intensity, the first fixed at 1")
    f.add_argument("--out", required=True)
    f.set_defaults(func=fit_cmd)

    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--end", required=True)
    s.set_defaults(func=score_cmd)

    pl = sub.add_parser("plot")
    pl.add_argument("--run", required=True)
    pl.add_argument("--out", required=True)
    pl.add_argument("--tag")
    pl.add_argument("--basemap", default="data/basemap")
    pl.set_defaults(func=plot_cmd)

    ar = sub.add_parser("areas")
    ar.add_argument("--run", required=True)
    ar.set_defaults(func=areas_cmd)

    lb = sub.add_parser("labels")
    lb.add_argument("--run", required=True)
    lb.add_argument("--out", required=True)
    lb.add_argument("--window", type=int, default=14, help="window length in days for the diagnostics")
    lb.add_argument("--mask-mag", type=float, default=labels.MASK_MAG)
    lb.add_argument("--mask-km", type=float, default=labels.MASK_KM)
    lb.add_argument("--mask-days", type=float, default=labels.MASK_DAYS)
    lb.set_defaults(func=labels_cmd)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
