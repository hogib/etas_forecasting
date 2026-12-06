"""Reading the AFAD catalog into arrays, with the held-out guard applied."""
import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from etas_forecasting import geo, protocol


@dataclass
class Events:
    """Catalog events in model units, sorted by time.

    t is days since protocol.EPOCH, x and y are projected km, m is magnitude,
    target marks events inside the target polygon.
    """
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    m: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    target: np.ndarray
    event_id: np.ndarray
    mag_type: np.ndarray

    def __len__(self):
        return len(self.t)

    def subset(self, keep):
        return Events(**{k: getattr(self, k)[keep] for k in self.__dataclass_fields__})


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_afad(path):
    """The whole AFAD CSV with a parsed `dt` column; unparseable dates dropped.

    Returns:
        (DataFrame, number of rows dropped for an unparseable date).
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["dt"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    bad = int(df["dt"].isna().sum())
    return df[df["dt"].notna()].reset_index(drop=True), bad


def parse_adjust(spec):
    """'TYPE:SHIFT:FROM' (e.g. 'ML:0.3:2014-01-01') as (type, shift, from), or None."""
    if not spec:
        return None
    t, shift, start = spec.split(":")
    return t, float(shift), start


def adjusted_magnitudes(df, adjust):
    """Magnitudes rounded to 0.1, with `shift` added to events of exactly `type` from `from` on.

    A diagnostic of the magnitude scale only; no documented fit uses it.
    """
    mag = df["Magnitude"].to_numpy(float).copy()
    if adjust is not None:
        t, shift, start = adjust
        sel = (df["Type"].astype(str).to_numpy() == t) & (df["dt"] >= pd.Timestamp(start)).to_numpy()
        mag[sel] += shift
    return np.round(mag, 1)


def load(path, mag_min, start, end, region, aux_box=protocol.AUX_BOX, allow_heldout=False,
         allow_validation=False, adjust=None):
    """Events of magnitude >= mag_min in the auxiliary box, start <= t < end.

    Args:
        path: AFAD catalog CSV.
        mag_min: Magnitude cutoff (inclusive, after rounding to 0.1).
        start, end: numpy datetime64 bounds.
        region: geo.Region of the target.
        aux_box: (lon0, lon1, lat0, lat1) of events kept as triggers.
        allow_heldout: Lifts the guard on windows after the training years.
        allow_validation: Opens the validation years only; the test years stay refused.
        adjust: Optional (type, shift, from) of parse_adjust.

    Returns:
        Events.
    """
    protocol.check_end(end, allow_heldout, allow_validation)
    df, _ = read_afad(path)
    dt = df["dt"].to_numpy("datetime64[s]")
    lon, lat = df["Longitude"].to_numpy(float), df["Latitude"].to_numpy(float)
    mag = adjusted_magnitudes(df, adjust)
    keep = ((dt >= np.datetime64(start)) & (dt < np.datetime64(end))
            & (mag >= mag_min - 1e-9)
            & (lon >= aux_box[0]) & (lon <= aux_box[1])
            & (lat >= aux_box[2]) & (lat <= aux_box[3]))
    order = np.argsort(dt[keep], kind="stable")
    lon, lat, mag = lon[keep][order], lat[keep][order], mag[keep][order]
    x, y = geo.project(lon, lat)
    return Events(t=protocol.to_days(dt[keep][order]), x=x, y=y, m=mag, lon=lon, lat=lat,
                  target=region.contains(x, y),
                  event_id=df["EventID"].to_numpy()[keep][order],
                  mag_type=df["Type"].to_numpy(str)[keep][order])


def completeness_table(path, box, start, end, allow_heldout=False):
    """Per-year counts, magnitude types, maximum-curvature completeness and b-values.

    b is the Aki maximum-likelihood value with the half-bin correction.
    """
    protocol.check_end(end, allow_heldout)
    df, bad = read_afad(path)
    df = df[(df["dt"] >= pd.Timestamp(start)) & (df["dt"] < pd.Timestamp(end))
            & df["Longitude"].between(box[0], box[1]) & df["Latitude"].between(box[2], box[3])]
    rows = []
    for year, g in df.groupby(df["dt"].dt.year):
        m = np.round(g["Magnitude"].to_numpy(float), 1)
        vals, counts = np.unique(m, return_counts=True)
        row = {"year": int(year), "n": len(m), "mc_maxc": float(vals[counts.argmax()])}
        for cut in (3.0, 3.5, 4.0):
            mm = m[m >= cut - 1e-9]
            row[f"n_ge_{cut}"] = len(mm)
            row[f"b_{cut}"] = (np.log10(np.e) / (mm.mean() - (cut - 0.05))) if len(mm) > 20 else np.nan
        for t, n in g["Type"].value_counts().items():
            row[f"type_{t}"] = int(n)
        rows.append(row)
    out = pd.DataFrame(rows)
    types = [c for c in out.columns if c.startswith("type_")]
    out[types] = out[types].fillna(0).astype(int)
    return out, bad
