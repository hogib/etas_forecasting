"""Magnitudes of other agencies from the ISC Bulletin, to compare AFAD's Ml and Mw on a common reference.

The AFAD catalog gives one magnitude per event, and so does the ISC Bulletin for AFAD (Ml before
2014, mostly Mw from 2014 for events of about 3.3 or more). No event carries both. KOERI (ISC agency
code ISK) reports a local magnitude for most of the same events throughout, so it can serve as the
common reference: the change of AFAD minus ISK at the start of 2014, in bins of the ISK magnitude,
measures the shift of AFAD's reported magnitude.

Data come from the ISC FDSN event service (QuakeML, all magnitudes). Fetching refuses any window that
ends after the validation years; nothing here reads 2016 or later.
"""
import hashlib
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from etas_forecasting import geo, protocol

URL = "https://www.isc.ac.uk/fdsnws/event/1/query"
QML = "{http://quakeml.org/xmlns/bed/1.2}"
USER_AGENT = "etas-forecasting-research"


def chunk_edges(start, end, days=14):
    """Window edges from start to end (exclusive), `days` long, the last one shorter."""
    s, e = np.datetime64(start, "D"), np.datetime64(end, "D")
    edges = list(np.arange(s, e, np.timedelta64(days, "D")))
    return edges + [e]


def query_url(t0, t1, box, min_mag):
    """URL of one query; t1 is exclusive (the query ends one second before it)."""
    end = (np.datetime64(t1, "s") - np.timedelta64(1, "s")).astype(str)
    return (f"{URL}?starttime={np.datetime64(t0, 's')}&endtime={end}"
            f"&minlatitude={box[2]}&maxlatitude={box[3]}&minlongitude={box[0]}&maxlongitude={box[1]}"
            f"&minmagnitude={min_mag}&includeallmagnitudes=true")


def fetch(t0, t1, box, min_mag, retries=4, timeout=300):
    """Raw bytes of one query (b"" when the service answers 204, no events)."""
    protocol.check_end(np.datetime64(t1), allow_validation=True)
    url = query_url(t0, t1, box, min_mag)
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return url, (b"" if r.status == 204 else r.read())
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(30 * (k + 1))


def parse(raw):
    """Rows (one per event and reported magnitude) from QuakeML bytes.

    The service appends a stray byte after the closing tag at times; anything after it is cut.

    Returns:
        DataFrame with isc_evid, time (preferred origin, UTC), lon, lat, author, mag_type, mag.
    """
    if not raw:
        return pd.DataFrame(columns=["isc_evid", "time", "lon", "lat", "author", "mag_type", "mag"])
    s = raw.decode("utf-8", errors="replace")
    s = s[:s.rfind("</q:quakeml>") + len("</q:quakeml>")]
    root = ET.fromstring(s)
    rows = []
    for ev in root.iter(QML + "event"):
        evid = ev.get("publicID", "").split("evid=")[-1]
        pref = ev.findtext(QML + "preferredOriginID")
        origin = None
        for o in ev.findall(QML + "origin"):
            if o.get("publicID") == pref:
                origin = o
        if origin is None:
            continue
        t = origin.findtext(f"{QML}time/{QML}value")
        lon = float(origin.findtext(f"{QML}longitude/{QML}value"))
        lat = float(origin.findtext(f"{QML}latitude/{QML}value"))
        for m in ev.findall(QML + "magnitude"):
            v = m.findtext(f"{QML}mag/{QML}value")
            if v is None:
                continue
            rows.append({"isc_evid": evid, "time": t.rstrip("Z"), "lon": lon, "lat": lat,
                         "author": m.findtext(f"{QML}creationInfo/{QML}author") or "?",
                         "mag_type": m.findtext(QML + "type") or "?", "mag": float(v)})
    return pd.DataFrame(rows)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def match(afad, isc, max_s=5.0, max_km=30.0):
    """Pairs each AFAD event with the nearest ISC event in time within max_s and max_km.

    Args:
        afad: DataFrame with dt, Longitude, Latitude, Type, Magnitude, EventID (the AFAD catalog).
        isc: Rows of `parse`, any number of magnitudes per event.

    Returns:
        DataFrame, one row per matched AFAD event: AFAD time, place, type and magnitude, the ISC
        event id, the AFAD magnitude and type that ISC holds, and the ISK local magnitude (NaN if none).
    """
    ev = isc.groupby("isc_evid").agg(time=("time", "first"), lon=("lon", "first"),
                                     lat=("lat", "first")).reset_index()
    ev["t"] = pd.to_datetime(ev["time"]).to_numpy("datetime64[ms]").astype(float) / 1000
    ev = ev.sort_values("t").reset_index(drop=True)
    ex, ey = geo.project(ev["lon"].to_numpy(), ev["lat"].to_numpy())
    ta = afad["dt"].to_numpy("datetime64[ms]").astype(float) / 1000
    ax, ay = geo.project(afad["Longitude"].to_numpy(float), afad["Latitude"].to_numpy(float))
    te = ev["t"].to_numpy()
    lo = np.searchsorted(te, ta - max_s)
    hi = np.searchsorted(te, ta + max_s)
    best = np.full(len(afad), -1)
    for i in np.nonzero(hi > lo)[0]:
        cand = np.arange(lo[i], hi[i])
        d = np.hypot(ex[cand] - ax[i], ey[cand] - ay[i])
        ok = d < max_km
        if ok.any():
            best[i] = cand[ok][np.argmin(np.abs(te[cand[ok]] - ta[i]))]
    sel = best >= 0
    out = pd.DataFrame({"event_id": afad["EventID"].to_numpy()[sel], "dt": afad["dt"].to_numpy()[sel],
                        "lon": afad["Longitude"].to_numpy(float)[sel],
                        "lat": afad["Latitude"].to_numpy(float)[sel],
                        "afad_type": afad["Type"].astype(str).to_numpy()[sel],
                        "afad_mag": np.round(afad["Magnitude"].to_numpy(float)[sel], 1),
                        "isc_evid": ev["isc_evid"].to_numpy()[best[sel]]})

    def first(author, types):
        r = isc[(isc["author"] == author) & isc["mag_type"].str.upper().isin(types)]
        return r.groupby("isc_evid").agg(mag=("mag", "first"), mag_type=("mag_type", "first"))

    isk = first("ISK", ["ML"])
    out["isk_ml"] = out["isc_evid"].map(isk["mag"])
    af = isc[isc["author"] == "AFAD"].groupby("isc_evid").agg(
        mag=("mag", "first"), mag_type=("mag_type", "first"), n=("mag", "size"))
    out["isc_afad_mag"] = out["isc_evid"].map(af["mag"])
    out["isc_afad_type"] = out["isc_evid"].map(af["mag_type"])
    out["isc_afad_n"] = out["isc_evid"].map(af["n"]).fillna(0).astype(int)
    return out, int((~sel).sum())


def is_mw(types):
    return pd.Series(types).astype(str).str.upper().str.startswith("MW").to_numpy()


def offsets(pairs, bins=(3.0, 3.5, 4.0, 4.5, 6.0), years=None):
    """Median and mean of AFAD minus ISK per year, AFAD type group and bin of the ISK magnitude.

    Binning on the reference (ISK) and not on AFAD's own magnitude keeps a change of AFAD's scale
    from moving events between bins.
    """
    p = pairs.dropna(subset=["isk_ml"]).copy()
    p["year"] = pd.to_datetime(p["dt"]).dt.year
    if years is not None:
        p = p[p["year"].isin(years)]
    p["group"] = np.where(is_mw(p["afad_type"]), "Mw", "Ml")
    p["bin"] = pd.cut(p["isk_ml"], bins, right=False)
    p["d"] = p["afad_mag"] - p["isk_ml"]
    g = p.groupby(["year", "group", "bin"], observed=True)["d"]
    t = pd.DataFrame({"n": g.size(), "median": g.median(), "mean": g.mean(),
                      "se": g.std() / np.sqrt(g.size())}).reset_index()
    t["bin"] = t["bin"].astype(str)
    return t


def scale_shift(pairs, years=(2014, 2015), ref_years=(2012, 2013),
                bins=(3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 6.0), ranges=None):
    """What to add to AFAD's magnitudes of each type and year to put them on the reference scale.

    For an ISK bin b, shift_b = mean(AFAD - ISK | reference years, Ml) - mean(AFAD - ISK | year, type);
    the shift of a type and year is the mean of shift_b over the bins in its range, weighted by the
    events of that type and year. Positive: the type reads lower than AFAD's Ml of the reference years.

    Args:
        ranges: ISK range per type, default Ml (3.0, 3.75) and Mw (3.5, 6.0), where each type has
            enough events.

    Returns:
        List of dicts: year, type, isk_range, n, shift, and the per-bin rows.
    """
    ranges = ranges or {"Ml": (3.0, 3.75), "Mw": (3.5, 6.0)}
    p = pairs.dropna(subset=["isk_ml"]).copy()
    p["year"] = pd.to_datetime(p["dt"]).dt.year
    p["group"] = np.where(is_mw(p["afad_type"]), "Mw", "Ml")
    p["bin"] = pd.cut(p["isk_ml"], bins, right=False)
    p["d"] = p["afad_mag"] - p["isk_ml"]
    ref = p[p["year"].isin(ref_years) & (p["group"] == "Ml")].groupby("bin", observed=True)["d"].mean()
    out = []
    for y in years:
        for grp, (lo, hi) in ranges.items():
            q = p[(p["year"] == y) & (p["group"] == grp) & (p["isk_ml"] >= lo) & (p["isk_ml"] < hi)]
            g = q.groupby("bin", observed=True)["d"].agg(["size", "mean"])
            g = g[g.index.isin(ref.index)]
            if g["size"].sum() == 0:
                continue
            sh = ref.reindex(g.index) - g["mean"]
            out.append({"year": int(y), "type": grp, "isk_range": [lo, hi], "n": int(g["size"].sum()),
                        "shift": float(np.average(sh, weights=g["size"])),
                        "bins": [{"bin": str(b), "n": int(n), "shift": float(v)}
                                 for b, n, v in zip(g.index, g["size"], sh)]})
    return out


def agency_offsets(rows, ref="ISK", others=(("ATH", "ML"), ("THE", "ML"), ("ISC", "MB")), min_ref=3.0):
    """Median and mean of the reference agency's local magnitude minus another agency's magnitude,
    per year, on the ISC events that carry both (reference magnitude min_ref or more). A step in
    one year that all comparisons share points to the reference."""
    r = rows.copy()
    r["year"] = pd.to_datetime(r["time"]).dt.year
    r["mt"] = r["mag_type"].str.upper()
    yr = r.groupby("isc_evid")["year"].first()
    base = r[(r["author"] == ref) & (r["mt"] == "ML")].groupby("isc_evid")["mag"].first()
    out = []
    for agency, mtype in others:
        o = r[(r["author"] == agency) & (r["mt"] == mtype)].groupby("isc_evid")["mag"].first()
        d = (base - o).dropna()
        d = d[base.reindex(d.index) >= min_ref]
        for y, g in d.groupby(yr.reindex(d.index)):
            out.append({"other": f"{agency} {mtype}", "year": int(y), "n": int(len(g)),
                        "median": float(g.median()), "mean": float(g.mean())})
    return out
