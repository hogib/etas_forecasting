"""etas-forecasting {check-catalog, fit, score, plot, areas, labels, val-check, sequences}.

    etas-forecasting check-catalog --catalog data/catalog/X.csv --out runs/catalog_check
    etas-forecasting fit --catalog X.csv --mag-min 3.5 --fit-start 2009-01-01 \
        --fit-end 2014-01-01 --burn-start 2007-01-01 --out runs/m35
    etas-forecasting score --run runs/m35_2012 --end 2014-01-01
    etas-forecasting plot --run runs/m35 --out lab_report/figures
    etas-forecasting areas --run runs/m35
    etas-forecasting labels --run runs/m35 --out runs/m35/labels
    etas-forecasting labels --run runs/m35 --end 2016-01-01 --allow-validation --out runs/m35/labels_2009_2015
    etas-forecasting val-check --labels runs/m35/labels_2009_2015 --out runs/m35/valcheck
    etas-forecasting sequences --run runs/m35 --labels runs/m35/labels --out runs/m35/sequences

Every command refuses windows that reach past 2014-01-01 (validation and test), except
labels with --allow-validation and val-check on its output, which stop at 2016-01-01.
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

from etas_forecasting import catalog, geo, labels, model, protocol, seqmodel, sequences, valcheck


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
    fixed = {k: float(v) for k, v in (kv.split("=") for kv in a.fix or [])}
    if fixed:
        log(f"held fixed: {fixed}")
    ext, heads, coulomb_info = None, None, None
    if a.coulomb_gcmt and (a.seq_productivity or a.seq_aniso):
        log("--coulomb-gcmt and the sequence extensions exclude each other")
        return 1
    if a.coulomb_gcmt:
        if a.taper or periods is not None:
            log("the Coulomb kernel needs the untapered kernel and no yearly factors")
            return 1
        ext, coulomb_info = _coulomb_setup(w, ev, t1, t2, region, a.coulomb_gcmt, log, a.threads)
        if ext is None:
            return 1
    if a.seq_productivity or a.seq_aniso:
        if a.taper or periods is not None:
            log("sequence extensions need the untapered kernel and no yearly factors")
            return 1
        heads = seqmodel.define(ev, t1, t2, productivity=a.seq_productivity, aniso=a.seq_aniso)
        ext = seqmodel.Extension(w, heads)
        for h in seqmodel.heads_to_json(heads):
            log(f"sequence {h['time'][:10]} M{h['mag']:.1f} {h['lon']:.2f}E {h['lat']:.2f}N: "
                f"{h['n_members']} members, free factor {h['free']}, axis ratio {h['axis']:.2f} "
                f"at {h['theta_deg']:.0f} deg from east")
    res = model.fit(w, bg, init=model.INIT_TAPERED if a.taper else model.INIT, periods=periods,
                    outer_max=a.outer_max, log=log, fixed=fixed or None, ext=ext)
    log(f"fit done in {time.time() - t0:.0f} s, converged={res['converged']}, "
        f"nll {res['nll']:.3f}")

    # Diagnostics on the fit window.
    u_t = bg.density(w.x_t, w.y_t)
    if ext is not None:
        bpart, tpart = ext.parts(res["theta"], w, u_t)
        Lam = ext.transformed_times(res["theta"], w, bg.expected(1.0))
    else:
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
    if coulomb_info is not None:
        summary["coulomb"] = coulomb_info
        summary["n_parameters"] = len(res["theta"])
        obs, exp_ = ext.parents(res["theta"], w, u_t)
        summary["direct_aftershocks_of_sources"] = [
            {"head": src["head"]["time"] if "time" in src["head"] else src["gcmt"]["time"],
             "observed": float(obs[j]), "expected": float(exp_[j])}
            for src, j in zip(ext.srcs, ext.src_ev)]
    elif ext is not None:
        nb = len(model.NAMES)
        summary["sequences"] = seqmodel.heads_to_json(heads, res["theta"][nb:], ext.names)
        psi_t = np.exp(ext.logpsi(res["theta"][nb:]))[w.tgt]
        summary["branching_ratio_effective"] = float(summary["branching_ratio"] * psi_t.mean())
        summary["n_parameters"] = len(res["theta"])
        obs, exp_ = ext.parents(res["theta"], w, u_t)
        summary["direct_aftershocks_by_sequence"] = [
            {"head": h["time"], "observed": float(obs[ext.seq == k].sum()),
             "expected": float(exp_[ext.seq == k].sum())}
            for k, h in enumerate(summary["sequences"])]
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


def _extension(s, w, threads=1):
    """The extension of a fit on window w, its parameters held at the fitted values, or None."""
    if "sequences" in s:
        return seqmodel.Extension(w, seqmodel.heads_from_json(s["sequences"]))
    if "coulomb" in s:
        from etas_forecasting import coulomb
        region = geo.Region.box(protocol.TARGET_BOX)
        srcs = [c for c in s["coulomb"]["sources"] if c.get("gcmt") is not None]
        grids = [coulomb.Grid(c, region, threads) for c in srcs]
        return coulomb.CoulombExtension(w, srcs, grids, eps=s["params"]["eps"])
    return None


def _coulomb_setup(w, ev, t1, t2, region, gcmt_dir, log, threads=1):
    """Sources, stress grids and the extension of the exploratory Coulomb kernel (coulomb.py)."""
    from etas_forecasting import coulomb
    files = sorted(Path(gcmt_dir).glob("*.ndk"))
    if not files:
        log(f"no ndk files in {gcmt_dir}")
        return None, None
    gcmt = pd.concat([coulomb.read_ndk(f) for f in files], ignore_index=True)
    heads = seqmodel.define(ev, t1, t2, productivity=False, aniso=True)
    srcs = coulomb.sources(heads, gcmt)
    for c in srcs:
        c["head"]["time"] = str(protocol.from_days(c["head"]["t"]))
        if c["gcmt"] is None:
            log(f"head {c['head']['time']} M{c['head']['mag']:.1f}: no GCMT match; isotropic")
            continue
        g = c["gcmt"]
        log(f"head {c['head']['time']} M{c['head']['mag']:.1f}: GCMT {g['name']} Mw {g['mw']:.2f}, "
            f"plane {c['strike']:.0f}/{c['dip']:.0f}/{c['rake']:.0f} ({c['plane_rule']}); "
            f"L {c['length_km']:.1f} km, W {c['width_km']:.1f} km, slip {c['slip_m']:.2f} m, "
            f"centre depth {c['depth_km']:.1f} km")
    used = [c for c in srcs if c["gcmt"] is not None]
    t0 = time.time()
    grids = [coulomb.Grid(c, region, threads) for c in used]
    for c, g in zip(used, grids):
        c["grid_share_negative"] = float(g.neg.mean())
    log(f"stress grids for {len(used)} sources in {time.time() - t0:.0f} s")
    info = {"sources": srcs, "gcmt_files": {f.name: catalog.sha256(f) for f in files},
            "gcmt_url_pattern": coulomb.GCMT_URL,
            "settings": {k: getattr(coulomb, k) for k in (
                "MATCH_S", "MATCH_KM", "TIE_DEG", "SCALING", "TOP_KM", "SHEAR_MOD", "MU_EFF",
                "DEPTHS_KM", "THRESH_MPA", "NEAR_KM", "GRID_KM", "GRID_HALF_KM")}}
    return coulomb.CoulombExtension(w, used, grids), info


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


def _forward_window(st, region, end, allow_validation, adjust=None):
    """The fit's window extended to `end`: later events are targets and triggers, nothing is refitted."""
    ev = catalog.load(st.catalog, st.mag_min, st.burn_start, np.datetime64(end), region,
                      allow_validation=allow_validation, adjust=adjust)
    return model.Window(ev, st.mag_min, float(protocol.to_days(np.datetime64(st.fit_start))),
                        float(protocol.to_days(np.datetime64(end))), region, st.n_theta)


def _contrast_diag(O, E, E_bg, keep, window):
    """Contrast diagnostics on non-overlapping windows over the kept cell-days of one segment."""
    Ok, Ek, Ebk = np.where(keep, O, 0), np.where(keep, E, 0.0), np.where(keep, E_bg, 0.0)
    Ow, Ew = labels.windows(Ok, Ek, window)
    N = labels.contrast(Ow, Ew)[2]
    ll_etas = labels.conditional_loglik(Ow, Ew)
    ll_unif = labels.conditional_loglik(Ow, np.where(Ew > 0, 1.0, 0.0))
    ll_bg = labels.conditional_loglik(Ow, labels.windows(Ok, Ebk, window)[1])
    n_ev = int(N.sum())
    return {"window_days": window, "n_windows": int(Ow.shape[1]), "events": n_ev,
            "empty_windows": int((N == 0).sum()), "median_events_per_window": float(np.median(N)),
            "conditional_loglik_etas": ll_etas,
            "conditional_loglik_background_only": ll_bg,
            "conditional_loglik_uniform": ll_unif,
            "gain_per_event_etas_over_background_only": (ll_etas - ll_bg) / max(n_ev, 1),
            "gain_per_event_etas_over_uniform": (ll_etas - ll_unif) / max(n_ev, 1),
            "cell_days_masked": float(1 - keep.mean()),
            "events_masked": float(1 - Ok.sum() / max(O.sum(), 1))}


def _top_cells(O, E, cells, window, n=8):
    """Cells with the largest sums of contrast residuals over the windows, and the largest sum."""
    Ow, Ew = labels.windows(O, E, window)
    R = labels.contrast(Ow, np.where(Ew > 0, Ew, 0.0))[0]
    tot = np.nan_to_num(R).sum(1)
    order = np.argsort(-np.abs(tot))[:n]
    return [{"cell": cells[i]["cell"], "lon": cells[i]["lon"], "lat": cells[i]["lat"],
             "observed": int(Ow[i].sum()), "sum_contrast": float(tot[i])} for i in order]


def labels_cmd(a):
    """Observed and expected counts per 0.5 degree cell and day of a fit window, and
    contrast-label diagnostics on windows of --window days.

    With --end after the fit window (and --allow-validation), the fitted parameters and the
    fitted background are run forward on the later catalog: the expectation of every day uses
    the actual history up to it, nothing is refitted, and the later segment gets its own
    diagnostics on windows that start at the end of the fit window."""
    run = Path(a.run)
    out = _fresh_dir(a.out)
    s, st, region, w, bg = _rebuild_fit(run)
    P = s["params"]
    cells = labels.cells_in_box()
    end = a.end or st.fit_end
    forward = np.datetime64(end) > np.datetime64(st.fit_end)
    if forward and "sequences" in s:
        print("a fit with sequence extensions is not run past its fit window", file=sys.stderr)
        return 1
    if forward:
        if "r1" in P:
            print("a fit with yearly factors has no factor for later years; not run forward",
                  file=sys.stderr)
            return 1
        w = _forward_window(st, region, end, a.allow_validation, catalog.parse_adjust(a.mag_adjust))
    elif a.mag_adjust:
        print("--mag-adjust is for a forward run only", file=sys.stderr)
        return 1
    days = pd.date_range(st.fit_start, end, freq="D")
    n_fit = int((days[:-1] < pd.Timestamp(st.fit_end)).sum())
    edges = protocol.to_days(days.to_numpy("datetime64[s]")).astype(float)
    factors, mode = None, None
    if "r1" in P:
        mode = "all" if getattr(st, "yearly_catalog", False) else "background"
        r = np.r_[1.0, [P[f"r{k}"] for k in range(1, 99) if f"r{k}" in P]]
        factors = r[days[:-1].year - days[0].year]
    t0 = time.time()
    ext = _extension(s, w)
    E_bg, E_tr = labels.expected_counts(P, w, bg, cells, edges, factors, mode, st.n_theta, ext=ext)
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
    exp_fit = np.array([e for y, (_, e) in per_year.items() if y < pd.Timestamp(st.fit_end).year])
    check = None if ref is None else float(np.max(np.abs(exp_fit - np.asarray(ref))))
    print("max abs difference to the fit's yearly expectation:", check)

    keep = labels.mask_after_large(w.ev, cells, edges, a.mask_mag, a.mask_km, a.mask_days)
    print(f"mask: M>={a.mask_mag} within {a.mask_km:g} km for {a.mask_days:g} days; "
          f"{1 - keep.mean():.3f} of cell-days and {1 - O[keep].sum() / O.sum():.3f} of events masked")

    # Contrast diagnostics per segment: the fit window, and the days run forward after it.
    sl = slice(0, n_fit)
    diag = {**_contrast_diag(O[:, sl], E[:, sl], E_bg[:, sl], keep[:, sl], a.window),
            "max_abs_diff_yearly": check, "events_outside_cells": outside,
            "mask": {"mag": a.mask_mag, "km": a.mask_km, "days": a.mask_days}}
    if forward:
        sl = slice(n_fit, None)
        diag["forward"] = {"start": str(st.fit_end), "end": str(end),
                           **_contrast_diag(O[:, sl], E[:, sl], E_bg[:, sl], keep[:, sl], a.window)}
    diag["top_cells"] = {"unmasked": _top_cells(O[:, :n_fit], E[:, :n_fit], cells, a.window),
                         "masked": _top_cells(np.where(keep, O, 0)[:, :n_fit],
                                              np.where(keep, E, 0.0)[:, :n_fit], cells, a.window)}
    print(json.dumps(diag, indent=2))

    tmp = out / "labels.tmp.npz"
    np.savez_compressed(tmp, cells=np.array([c["cell"] for c in cells]),
                        days=np.array([str(d.date()) for d in days[:-1]]),
                        observed=O.astype(np.int16), expected=E.astype(np.float32),
                        expected_background=E_bg.astype(np.float32), keep=keep)
    tmp.replace(out / "labels.npz")
    pd.DataFrame(cells).to_csv(out / "cells.csv", index=False)
    _write_json(out / "diagnostics.json", {**diag, "per_year": per_year})
    _provenance(out, {"run": str(run), "fit_settings": s["settings"], "end": str(end),
                      "allow_validation": bool(a.allow_validation), "mag_adjust": a.mag_adjust,
                      "catalog_sha256": catalog.sha256(st.catalog),
                      "outputs": ["labels.npz", "cells.csv", "diagnostics.json"]})
    if O.sum() == 0:
        print("no events in any cell", file=sys.stderr)
        return 1
    return 0


def val_check_cmd(a):
    """Applies the criterion of valcheck.py to labels run forward over 2014-2015."""
    lab_dir = Path(a.labels)
    out = _fresh_dir(a.out)
    lab = np.load(lab_dir / "labels.npz")
    prov = json.loads((lab_dir / "provenance.json").read_text())
    st = argparse.Namespace(**prov["fit_settings"])
    end = np.datetime64(prov["end"])
    protocol.check_end(end, allow_validation=True)
    cells = pd.read_csv(lab_dir / "cells.csv").to_dict("records")
    assert [c["cell"] for c in cells] == list(lab["cells"])
    stats = valcheck.per_year(lab, cells, AREA_LON, AREA_LAT, a.window)

    # C2e: background and triggered parts of the training fit at each event on a kept cell-day.
    s, st_fit, region, _, bg = _rebuild_fit(Path(prov["run"]))
    adjust = catalog.parse_adjust(prov.get("mag_adjust"))
    w = _forward_window(st_fit, region, str(end), True, adjust)
    edges = protocol.to_days(pd.date_range(st.fit_start, str(end), freq="D")
                             .to_numpy("datetime64[s]")).astype(float)
    ci, di = labels.event_cells(w, cells, edges)
    bpart, tpart = model.intensity_parts(model.to_theta(s["params"]), w, bg.density(w.x_t, w.y_t))
    kept = lab["keep"][ci, di]
    ev_year = np.array([int(d[:4]) for d in lab["days"]])[di]
    for y, row in stats.items():
        sel = kept & (ev_year == y)
        assert sel.sum() == row["observed_kept"], (y, sel.sum(), row["observed_kept"])
        B = row["expected_background_kept"]
        row["kappa_event"], row["kappa_event_loglik_gain"] = valcheck.kappa_events(
            bpart[sel], tpart[sel], B, row["expected_kept"] - B)
        row["triggered_share_at_events"] = float(np.mean(tpart[sel] / (bpart[sel] + tpart[sel])))

    # Magnitudes of the target box per year: b at the cutoff, by reported type, types per sub-area.
    df, _ = catalog.read_afad(st.catalog)
    box = protocol.TARGET_BOX
    df = df[(df["dt"] >= pd.Timestamp(st.fit_start)) & (df["dt"] < pd.Timestamp(str(end)))
            & df["Longitude"].between(box[0], box[1]) & df["Latitude"].between(box[2], box[3])]
    df = df.assign(Magnitude=catalog.adjusted_magnitudes(df, adjust))
    df = df[df["Magnitude"].to_numpy(float) >= st.mag_min - 1e-9]
    mags = []
    for year, g in df.groupby(df["dt"].dt.year):
        m = np.round(g["Magnitude"].to_numpy(float), 1)
        b, se, n = valcheck.b_value(m, st.mag_min)
        row = {"year": int(year), "n": n, "b": b, "b_se": se, "types": {}, "mw_share_by_area": {}}
        for t, gt in g.groupby("Type"):
            bt, set_, nt = valcheck.b_value(np.round(gt["Magnitude"].to_numpy(float), 1), st.mag_min)
            row["types"][str(t)] = {"n": nt, "b": bt, "b_se": set_,
                                    "n_ge_4": int((gt["Magnitude"] >= 3.95).sum())}
        ai = (np.searchsorted(AREA_LON, g["Longitude"], side="right") - 1).clip(0, 3) * 2 \
            + (np.searchsorted(AREA_LAT, g["Latitude"], side="right") - 1).clip(0, 1)
        is_mw = g["Type"].astype(str).str.upper().str.startswith("MW").to_numpy()
        for k in range(8):
            if (ai == k).any():
                row["mw_share_by_area"][k] = [int((ai == k).sum()), float(is_mw[ai == k].mean())]
        mags.append(row)
    b_year = {r["year"]: r["b"] for r in mags}
    fit_end_year = pd.Timestamp(st.fit_end).year
    train = [y for y in stats if y < fit_end_year]
    val = [y for y in stats if y >= fit_end_year]
    if not val:
        print("the labels hold no year after the fit window", file=sys.stderr)
        return 1
    ver = valcheck.verdict(stats, b_year, train, val)
    for y in stats:
        s_ = stats[y]
        print(f"{y}: kept O/E {s_['observed_kept']:.0f}/{s_['expected_kept']:.1f} "
              f"(all {s_['observed_all']:.0f}/{s_['expected_all']:.1f}) R {s_['ratio_kept']:.2f}  "
              f"dispersion {s_['dispersion']:.1f}  kappa at events {s_['kappa_event']:.2f} "
              f"(+{s_['kappa_event_loglik_gain']:.1f} nats; window kappa {s_['kappa_window']:.1f})  "
              f"triggered share {s_['triggered_share_at_events']:.2f}  gain over background-only "
              f"{s_['gain_per_event_etas_over_background_only']:.2f}  b {b_year[y]:.2f}")
    print(json.dumps(ver, indent=2))
    _write_json(out / "valcheck.json", {"per_year": stats, "magnitudes": mags, "mag_adjust":
                                        prov.get("mag_adjust"), **ver})
    _provenance(out, {"labels": str(lab_dir), "labels_sha256": catalog.sha256(lab_dir / "labels.npz"),
                      "catalog": st.catalog, "catalog_sha256": catalog.sha256(st.catalog),
                      "window": a.window, "outputs": ["valcheck.json"]})
    return 0


def sequences_cmd(a):
    """Productivity by parent magnitude and counts around the large events (sequences.py)."""
    run = Path(a.run)
    out = _fresh_dir(a.out)
    s, st, region, w, bg = _rebuild_fit(run)
    P = s["params"]
    if "r1" in P or "tau" in P:
        print("sequences needs a fit without yearly factors or taper", file=sys.stderr)
        return 1
    ev = w.ev
    mag = w.m + st.mag_min
    ext = _extension(s, w)
    if ext is None:
        obs, exp, k = sequences.parents(P, w, bg.density(w.x_t, w.y_t))
    else:
        theta = model.to_theta({n: P[n] for n in model.NAMES})
        obs, exp = ext.parents(theta, w, bg.density(w.x_t, w.y_t))
        k = ext.productivity(theta, w)[0]
    by_mag = sequences.by_magnitude(mag, obs, exp, k)
    print(f"direct aftershocks, all parents: observed {obs.sum():.1f}, expected {exp.sum():.1f}")
    print(pd.DataFrame(by_mag).round(1).to_string(index=False))

    lab = np.load(Path(a.labels) / "labels.npz")
    cells = pd.read_csv(Path(a.labels) / "cells.csv").to_dict("records")
    n_days = int((pd.Timestamp(st.fit_end) - pd.Timestamp(st.fit_start)).days)
    assert lab["days"][0] == st.fit_start and len(lab["days"]) >= n_days
    O = lab["observed"][:, :n_days].astype(float)
    E = lab["expected"][:, :n_days].astype(float)
    edges = float(protocol.to_days(np.datetime64(st.fit_start))) + np.arange(n_days + 1.0)
    rows = []
    for i in sequences.heads(ev, mag, w.t1, w.t2, a.km, a.days):
        t = sequences.lag_table(ev, i, cells, edges, O, E, a.km)
        o = sum(r["observed"] for r in t["rows"])
        e = sum(r["expected"] for r in t["rows"])
        rows.append({"time": str(protocol.from_days(ev.t[i])), "lon": float(ev.lon[i]),
                     "lat": float(ev.lat[i]), "mag": float(mag[i]), "mag_type": str(ev.mag_type[i]),
                     "direct_observed": float(obs[i]), "direct_expected": float(exp[i]),
                     "k_unlimited": float(k[i]), "observed": o, "expected": e, **t})
        print(f"\n{rows[-1]['time']}  M{mag[i]:.1f} {ev.mag_type[i]}  {ev.lon[i]:.2f}E {ev.lat[i]:.2f}N  "
              f"direct {obs[i]:.1f} obs / {exp[i]:.1f} exp (k {k[i]:.0f});  within {a.km:g} km: "
              f"{o:.0f} obs / {e:.1f} exp;  year before {t['year_before']['observed']:.0f} / "
              f"{t['year_before']['expected']:.1f}")
        print("   days  " + "  ".join(f"{r['day_from']}-{r['day_to']}: {r['observed']:.0f}/{r['expected']:.1f}"
                                      for r in t["rows"]))
    _write_json(out / "sequences.json", {"run": str(run), "params": P, "by_parent_magnitude": by_mag,
                                         "km": a.km, "days": a.days, "heads": rows})
    _provenance(out, {"run": str(run), "labels": str(a.labels),
                      "labels_sha256": catalog.sha256(Path(a.labels) / "labels.npz"),
                      "catalog_sha256": catalog.sha256(st.catalog), "outputs": ["sequences.json"]})
    if not rows:
        print("no head event in the window", file=sys.stderr)
        return 1
    return 0


def fetch_isc_cmd(a):
    """Downloads ISC Bulletin magnitudes (all agencies) for the auxiliary box, in chunks of 14 days."""
    from etas_forecasting import isc
    end = np.datetime64(a.end)
    protocol.check_end(end, allow_validation=True)
    out = _fresh_dir(a.out)
    log = _logger(out / "fetch.log")
    raw_dir = out / "raw"
    raw_dir.mkdir(exist_ok=True)
    edges = isc.chunk_edges(a.start, a.end, a.days)
    chunks, frames, t0 = [], [], time.time()
    for k, (c0, c1) in enumerate(zip(edges[:-1], edges[1:])):
        f = raw_dir / f"{c0}.xml"
        url = isc.query_url(c0, c1, protocol.AUX_BOX, a.min_mag)
        if f.exists():
            raw = f.read_bytes()
        else:
            url, raw = isc.fetch(c0, c1, protocol.AUX_BOX, a.min_mag)
            tmp = f.with_suffix(".tmp")
            tmp.write_bytes(raw)
            tmp.replace(f)
        df = isc.parse(raw)
        frames.append(df)
        chunks.append({"start": str(c0), "end": str(c1), "url": url, "bytes": len(raw),
                       "sha256": isc.sha256_bytes(raw), "events": int(df["isc_evid"].nunique())})
        dt_ = (time.time() - t0) / (k + 1)
        log(f"chunk {k + 1}/{len(edges) - 1} {c0}: {chunks[-1]['events']} events, "
            f"{len(raw) / 1e6:.2f} MB  {dt_:.1f} s/chunk  ETA {dt_ * (len(edges) - 2 - k):.0f} s")
    allrows = pd.concat(frames, ignore_index=True).drop_duplicates()
    if allrows.empty:
        log("no events fetched")
        return 1
    allrows.to_csv(out / "magnitudes.csv.tmp", index=False)
    (out / "magnitudes.csv.tmp").replace(out / "magnitudes.csv")
    _provenance(out, {"service": isc.URL, "box": protocol.AUX_BOX, "start": a.start, "end": a.end,
                      "min_mag": a.min_mag, "chunk_days": a.days, "chunks": chunks,
                      "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                      "outputs": ["magnitudes.csv", "raw/*.xml", "fetch.log"]})
    log(f"wrote {out}: {allrows['isc_evid'].nunique()} events, {len(allrows)} magnitudes")
    return 0


def mag_compare_cmd(a):
    """AFAD minus ISK local magnitude per year and AFAD type, on events matched to the ISC Bulletin."""
    from etas_forecasting import isc
    out = _fresh_dir(a.out)
    src = Path(a.isc)
    prov = json.loads((src / "provenance.json").read_text())
    end = np.datetime64(prov["end"])
    protocol.check_end(end, allow_validation=True)
    rows = pd.read_csv(src / "magnitudes.csv", dtype={"isc_evid": str})
    df, _ = catalog.read_afad(a.catalog)
    box = protocol.TARGET_BOX
    df = df[(df["dt"] >= pd.Timestamp(prov["start"])) & (df["dt"] < pd.Timestamp(str(end)))
            & df["Longitude"].between(box[0], box[1]) & df["Latitude"].between(box[2], box[3])
            & (np.round(df["Magnitude"].to_numpy(float), 1) >= a.mag_min - 1e-9)].reset_index(drop=True)
    pairs, unmatched = isc.match(df, rows)
    pairs["same_as_isc"] = np.isclose(pairs["afad_mag"], pairs["isc_afad_mag"].round(1))
    pairs.to_csv(out / "pairs.csv", index=False)
    tab = isc.offsets(pairs)
    tab.to_csv(out / "offsets.csv", index=False)
    yr = pd.to_datetime(pairs["dt"]).dt.year
    summary = {"afad_events": len(df), "matched": len(pairs), "unmatched": unmatched,
               "with_isk_ml": int(pairs["isk_ml"].notna().sum()),
               "afad_magnitude_equal_to_isc_afad_entry": float(pairs["same_as_isc"].mean()),
               "isc_events_with_two_afad_magnitudes": int((pairs["isc_afad_n"] > 1).sum()),
               "matched_by_year": yr.value_counts().sort_index().to_dict(),
               "scale_shift": isc.scale_shift(pairs), "reference_check": isc.agency_offsets(rows)}
    for r in summary["reference_check"]:
        print(f"ISK ML - {r['other']} {r['year']}: {r['n']} events, mean {r['mean']:+.3f}")
    for r in summary["scale_shift"]:
        print(f"{r['year']} {r['type']} (ISK {r['isk_range']}): {r['n']} events, shift to the "
              f"2012-2013 Ml scale {r['shift']:+.3f}")
    print(json.dumps(summary, indent=2, default=int))
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(tab.round(3).to_string(index=False))
    _write_json(out / "summary.json", summary)
    _provenance(out, {"isc": str(src), "isc_magnitudes_sha256": catalog.sha256(src / "magnitudes.csv"),
                      "catalog": a.catalog, "catalog_sha256": catalog.sha256(a.catalog),
                      "mag_min": a.mag_min, "outputs": ["pairs.csv", "offsets.csv", "summary.json"]})
    if pairs.empty:
        print("no AFAD event matched", file=sys.stderr)
        return 1
    return 0


def csep_cmd(a):
    """Pseudo-prospective N, L, S and T tests of one or more fits on the training years after their
    fit window, against the smoothed Poisson model (prospective.py). Nothing is refitted."""
    from etas_forecasting import prospective
    out = _fresh_dir(a.out)
    log = _logger(out / "csep.log")
    end = np.datetime64(a.end)
    protocol.check_end(end)
    runs = [Path(r) for r in a.run]
    fits = [_rebuild_fit(r) for r in runs]
    s0, st0, region, wf0, bg0 = fits[0]
    keys = ("catalog", "mag_min", "burn_start", "fit_start", "fit_end", "n_p", "eps", "n_theta")
    for r, (s, st, *_) in zip(runs, fits):
        if any(getattr(st, k) != getattr(st0, k) for k in keys):
            log(f"{r} differs from {runs[0]} in {keys}; not compared")
            return 1
        if "r1" in s["params"] or "tau" in s["params"]:
            log(f"{r}: fits with yearly factors or taper are not scored here")
            return 1
    ev = catalog.load(st0.catalog, st0.mag_min, st0.burn_start, end, region)
    t1, t2 = float(protocol.to_days(np.datetime64(st0.fit_end))), float(protocol.to_days(end))
    w = model.Window(ev, st0.mag_min, t1, t2, region, st0.n_theta)
    if w.n_t == 0:
        log("no events in the scoring window")
        return 1
    cells = labels.cells_in_box()
    days = pd.date_range(st0.fit_end, a.end, freq="D")
    edges = protocol.to_days(days.to_numpy("datetime64[s]")).astype(float)
    O, outside = labels.observed_counts(w, cells, edges)
    log(f"scoring [{st0.fit_end}, {a.end}): {w.n_t} target events, {O.sum()} in cells, {outside} outside; "
        f"{len(cells)} cells x {O.shape[1]} days")

    # The smoothed Poisson model of the template score: all fitted events, weight one.
    ones = np.ones(wf0.n_t)
    mu0 = wf0.n_t / bg0.expected(wf0.t2 - wf0.t1, phi=ones)
    Mb = labels.cell_masses(cells, bg0.x, bg0.y, 5 * bg0.bw,
                            lambda s_, e_, sel: geo.gaussian_mass(s_, e_, bg0.bw[sel]), st0.n_theta)
    forecasts = {"poisson": np.outer(mu0 / bg0.T * Mb.sum(0), np.diff(edges))}
    ll_p = float(np.sum(np.log(mu0 * bg0.density(w.x_t, w.y_t, phi=ones)))
                 - mu0 * bg0.expected(t2 - t1, phi=ones))
    continuous = {"poisson": {"loglik": ll_p, "expected": float(mu0 * bg0.expected(t2 - t1, phi=ones))}}
    for r, (s, st, _, wf, bg) in zip(runs, fits):
        t0 = time.time()
        P = s["params"]
        ext = _extension(s, w)
        Eb, Et = labels.expected_counts(P, w, bg, cells, edges, n_theta=st.n_theta, ext=ext,
                                        day_ahead=True)
        forecasts[r.name] = Eb + Et
        theta = model.to_theta({n: P[n] for n in model.NAMES})
        u_t = bg.density(w.x_t, w.y_t)
        f = (ext.objective(theta, w, u_t, bg.expected(t2 - t1))[0] if ext is not None
             else model.objective(theta, w, u_t, bg.expected(t2 - t1))[0])
        bpart, tpart = (ext.parts(theta, w, u_t) if ext is not None
                        else model.intensity_parts(theta, w, u_t))
        continuous[r.name] = {"loglik": -float(f), "info_gain_per_event_over_poisson":
                              (-float(f) - ll_p) / w.n_t,
                              "expected": float(np.sum(np.log(bpart + tpart)) + f)}
        log(f"{r.name}: day-ahead forecast {forecasts[r.name].sum():.1f} events; continuous score "
            f"{-f:.1f}, gain over Poisson {continuous[r.name]['info_gain_per_event_over_poisson']:.3f} "
            f"nats/event ({time.time() - t0:.0f} s)")

    rng = np.random.default_rng(a.seed)
    years = sorted(set(days[:-1].year))
    segments = {f"{st0.fit_end}..{a.end}": np.ones(O.shape[1], bool)}
    if len(years) > 1:
        segments.update({str(y): days[:-1].year.to_numpy() == y for y in years})
    names = list(forecasts)
    result = {"window": [str(st0.fit_end), str(a.end)], "runs": [str(r) for r in runs],
              "n_sim": a.n_sim, "seed": a.seed, "continuous": continuous, "segments": {}}
    for seg, sel in segments.items():
        Os = O[:, sel]
        res = {"events": int(Os.sum()), "tests": {}, "t_vs_poisson": {}, "t_vs_first": {}}
        for n in names:
            res["tests"][n] = prospective.all_tests(Os, forecasts[n][:, sel], rng, a.n_sim)
            if n != "poisson":
                res["t_vs_poisson"][n] = prospective.t_test(Os, forecasts[n][:, sel],
                                                            forecasts["poisson"][:, sel])
            if n not in ("poisson", names[1]):
                res["t_vs_first"][n] = prospective.t_test(Os, forecasts[n][:, sel],
                                                          forecasts[names[1]][:, sel])
            t = res["tests"][n]
            log(f"{seg} {n}: N {t['N']['observed']}/{t['N']['forecast']:.1f} (d1 {t['N']['delta1']:.3f}, "
                f"d2 {t['N']['delta2']:.3f}); L gamma {t['L']['gamma']:.3f}; S zeta {t['S']['zeta']:.3f}"
                + (f"; T vs Poisson {res['t_vs_poisson'][n]['info_gain_per_event']:.3f} "
                   f"(t {res['t_vs_poisson'][n]['t']:.1f})" if n != "poisson" else ""))
        result["segments"][seg] = res
    months = pd.date_range(str(st0.fit_end), str(a.end), freq="MS")
    mi = np.searchsorted(months.to_numpy("datetime64[D]"), days[:-1].to_numpy("datetime64[D]"),
                         side="right") - 1
    result["monthly"] = {"month_start": [str(m.date()) for m in months[:-1]],
                         "observed": np.bincount(mi, O.sum(0), minlength=len(months) - 1).tolist(),
                         **{n: np.bincount(mi, forecasts[n].sum(0), minlength=len(months) - 1).tolist()
                            for n in names}}
    tmp = out / "forecasts.tmp.npz"
    np.savez_compressed(tmp, cells=np.array([c["cell"] for c in cells]),
                        days=np.array([str(d.date()) for d in days[:-1]]), observed=O.astype(np.int16),
                        **{n: forecasts[n].astype(np.float32) for n in names})
    tmp.replace(out / "forecasts.npz")
    _write_json(out / "csep.json", result)
    _provenance(out, {"runs": [str(r) for r in runs], "end": str(end),
                      "catalog_sha256": catalog.sha256(st0.catalog),
                      "fit_sha256": {str(r): catalog.sha256(r / "fit.json") for r in runs},
                      "outputs": ["csep.json", "forecasts.npz", "csep.log"]})
    return 0


def coulomb_check_cmd(a):
    """Exploratory: events on the positive and negative Coulomb lobes of the M>=5.5 heads, against
    the area of each lobe (training years; coulomb.hit_rate). Rupture sizes x0.5, x1 and x2."""
    from etas_forecasting import coulomb
    out = _fresh_dir(a.out)
    log = _logger(out / "check.log")
    region = geo.Region.box(protocol.TARGET_BOX)
    end = np.datetime64(a.end)
    t1 = float(protocol.to_days(np.datetime64(a.fit_start)))
    t2 = float(protocol.to_days(end))
    ev_fit = catalog.load(a.catalog, 3.5, a.burn_start, end, region)
    files = sorted(Path(a.gcmt).glob("*.ndk"))
    gcmt = pd.concat([coulomb.read_ndk(f) for f in files], ignore_index=True)
    heads = seqmodel.define(ev_fit, t1, t2, productivity=False, aniso=True)
    srcs = coulomb.sources(heads, gcmt)
    rows = []
    for mag in a.mags:
        ev = catalog.load(a.catalog, mag, a.burn_start, end, region)
        for c in srcs:
            if c["gcmt"] is None:
                continue
            for f in (0.5, 1.0, 2.0):
                sc = coulomb.scaled(c, f)
                g = coulomb.Grid(sc, region, a.threads)
                r = coulomb.hit_rate(sc, g, ev, t2, a.km, a.days)
                rows.append({"head": str(protocol.from_days(c["head"]["t"])), "head_mag": c["head"]["mag"],
                             "mag_min": mag, "rupture_factor": f, "plane": [c["strike"], c["dip"], c["rake"]],
                             "plane_rule": c["plane_rule"], **r})
                log(f"{rows[-1]['head'][:10]} M>={mag} x{f}: events neg/pos/neutral "
                    f"{r['events']['negative']:.2f}/{r['events']['positive']:.2f}/{r['events']['neutral']:.2f} "
                    f"(n {r['events']['n']}, {r['events_near_fault']} near the fault); area "
                    f"{r['area']['negative']:.2f}/{r['area']['positive']:.2f}/{r['area']['neutral']:.2f}")
    _write_json(out / "coulomb_check.json", {"sources": srcs, "rows": rows, "km": a.km, "days": a.days})
    _provenance(out, {"catalog": a.catalog, "catalog_sha256": catalog.sha256(a.catalog),
                      "gcmt_files": {f.name: catalog.sha256(f) for f in files},
                      "outputs": ["coulomb_check.json", "check.log"]})
    if not rows:
        log("no source matched a GCMT event")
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
    f.add_argument("--seq-productivity", action="store_true",
                   help="a free productivity factor per sequence of an M>=5.5 head (seqmodel.py)")
    f.add_argument("--seq-aniso", action="store_true",
                   help="kernel oriented along each sequence's aftershock zone (seqmodel.py)")
    f.add_argument("--coulomb-gcmt", metavar="DIR",
                   help="exploratory: Coulomb-modulated kernel of the M>=5.5 heads, GCMT ndk files in DIR")
    f.add_argument("--threads", type=int, default=1, help="threads for the stress computation")
    f.add_argument("--fix", action="append", metavar="NAME=VALUE",
                   help="hold a parameter at a value (profile fits), e.g. --fix alpha=2.0")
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
    lb.add_argument("--end", help="run the fit forward to this date (default: the fit's end)")
    lb.add_argument("--allow-validation", action="store_true",
                    help="open 2014-2015 for --end; the test years stay refused")
    lb.add_argument("--mag-adjust", metavar="TYPE:SHIFT:FROM",
                    help="diagnostic: add SHIFT to magnitudes of TYPE from FROM in the forward run")
    lb.set_defaults(func=labels_cmd)

    vc = sub.add_parser("val-check")
    vc.add_argument("--labels", required=True, help="labels run forward with --end 2016-01-01")
    vc.add_argument("--window", type=int, default=14)
    vc.add_argument("--out", required=True)
    vc.set_defaults(func=val_check_cmd)

    sq = sub.add_parser("sequences")
    sq.add_argument("--run", required=True)
    sq.add_argument("--labels", required=True, help="cell-day labels of the same run")
    sq.add_argument("--km", type=float, default=labels.MASK_KM)
    sq.add_argument("--days", type=float, default=labels.MASK_DAYS)
    sq.add_argument("--out", required=True)
    sq.set_defaults(func=sequences_cmd)

    fi = sub.add_parser("fetch-isc", help="ISC Bulletin magnitudes of all agencies (to 2016-01-01 at most)")
    fi.add_argument("--start", default="2012-01-01")
    fi.add_argument("--end", default=str(protocol.TEST_START))
    fi.add_argument("--min-mag", type=float, default=2.9)
    fi.add_argument("--days", type=int, default=14)
    fi.add_argument("--out", required=True)
    fi.set_defaults(func=fetch_isc_cmd)

    mc = sub.add_parser("mag-compare", help="AFAD minus ISK magnitude by year and AFAD type")
    mc.add_argument("--isc", required=True, help="output folder of fetch-isc")
    mc.add_argument("--catalog", required=True)
    mc.add_argument("--mag-min", type=float, default=3.0)
    mc.add_argument("--out", required=True)
    mc.set_defaults(func=mag_compare_cmd)

    cs = sub.add_parser("csep", help="pseudo-prospective N, L, S, T tests inside the training years")
    cs.add_argument("--run", action="append", required=True,
                    help="fit run; repeat to compare (same fit window and settings)")
    cs.add_argument("--end", required=True)
    cs.add_argument("--n-sim", type=int, default=1000)
    cs.add_argument("--seed", type=int, default=20261206)
    cs.add_argument("--out", required=True)
    cs.set_defaults(func=csep_cmd)

    cc = sub.add_parser("coulomb-check", help="exploratory: events on Coulomb lobes against lobe area")
    cc.add_argument("--catalog", required=True)
    cc.add_argument("--gcmt", required=True, help="folder of GCMT ndk files")
    cc.add_argument("--fit-start", default=str(protocol.TRAIN_START))
    cc.add_argument("--end", default=str(protocol.VAL_START))
    cc.add_argument("--burn-start", default="2007-01-01")
    cc.add_argument("--mags", type=float, nargs="+", default=[3.5, 3.0])
    cc.add_argument("--km", type=float, default=100.0)
    cc.add_argument("--days", type=float, default=365.0)
    cc.add_argument("--threads", type=int, default=1)
    cc.add_argument("--out", required=True)
    cc.set_defaults(func=coulomb_check_cmd)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
