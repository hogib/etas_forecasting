import numpy as np
import pandas as pd
import pytest

from etas_forecasting import isc

QML = b"""<?xml version="1.0" encoding="UTF-8"?>
<q:quakeml xmlns="http://quakeml.org/xmlns/bed/1.2" xmlns:q="http://quakeml.org/xmlns/quakeml/1.2">
 <eventParameters>
  <event publicID="smi:ISC/evid=11">
   <preferredOriginID>smi:ISC/origid=1</preferredOriginID>
   <origin publicID="smi:ISC/origid=1"><time><value>2014-03-01T10:00:00.50Z</value></time>
    <latitude><value>38.0</value></latitude><longitude><value>30.0</value></longitude></origin>
   <magnitude publicID="m1"><mag><value>3.40</value></mag><type>MW</type>
    <creationInfo><author>AFAD</author></creationInfo></magnitude>
   <magnitude publicID="m2"><mag><value>3.80</value></mag><type>ML</type>
    <creationInfo><author>ISK</author></creationInfo></magnitude>
  </event>
  <event publicID="smi:ISC/evid=12">
   <preferredOriginID>smi:ISC/origid=2</preferredOriginID>
   <origin publicID="smi:ISC/origid=2"><time><value>2014-03-02T00:00:00.00Z</value></time>
    <latitude><value>39.0</value></latitude><longitude><value>40.0</value></longitude></origin>
   <magnitude publicID="m3"><mag><value>3.1</value></mag><type>ML</type>
    <creationInfo><author>AFAD</author></creationInfo></magnitude>
  </event>
 </eventParameters>
</q:quakeml>
?"""


def test_parse_cuts_trailing_bytes_and_reads_all_magnitudes():
    df = isc.parse(QML)
    assert len(df) == 3
    assert set(df["author"]) == {"AFAD", "ISK"}
    assert df.loc[df["author"] == "ISK", "mag"].item() == 3.8
    assert isc.parse(b"").empty


def test_match_pairs_by_time_and_distance():
    df = isc.parse(QML)
    afad = pd.DataFrame({"dt": pd.to_datetime(["2014-03-01 10:00:02", "2014-03-02 00:00:30",
                                               "2014-03-02 00:00:01"]),
                         "Longitude": [30.05, 40.0, 41.5], "Latitude": [38.0, 39.0, 39.0],
                         "Type": ["Mw", "ML", "ML"], "Magnitude": [3.4, 3.1, 3.0],
                         "EventID": [1, 2, 3]})
    pairs, unmatched = isc.match(afad, df)
    # Event 2 is 30 s off, event 3 is 130 km off: neither matches.
    assert list(pairs["event_id"]) == [1] and unmatched == 2
    assert pairs["isk_ml"].item() == 3.8 and pairs["isc_afad_type"].item() == "MW"
    t = isc.offsets(pairs)
    assert t["median"].item() == pytest.approx(-0.4)


def test_fetch_refuses_the_test_years():
    with pytest.raises(ValueError):
        isc.fetch("2015-12-20", "2016-01-03", (25, 46, 35, 43), 3.0)


def test_chunks_end_exactly_at_the_end():
    e = isc.chunk_edges("2015-12-01", "2016-01-01", 14)
    assert e[0] == np.datetime64("2015-12-01") and e[-1] == np.datetime64("2016-01-01")
    assert "endtime=2015-12-31T23:59:59" in isc.query_url(e[-2], e[-1], (25, 46, 35, 43), 2.9)


def test_scale_shift_recovers_a_planted_offset():
    rng = np.random.default_rng(2)
    rows = []
    for year, typ, off in ((2012, "Ml", 0.1), (2013, "Ml", 0.1), (2014, "ML", -0.2), (2014, "Mw", 0.1)):
        isk = rng.uniform(3.0, 4.5, 400)
        rows.append(pd.DataFrame({"dt": pd.Timestamp(f"{year}-06-01"), "afad_type": typ,
                                  "isk_ml": isk, "afad_mag": isk + off + rng.normal(0, 0.05, 400)}))
    out = {(r["year"], r["type"]): r["shift"] for r in isc.scale_shift(pd.concat(rows), years=(2014,))}
    assert out[(2014, "Ml")] == pytest.approx(0.3, abs=0.02)
    assert out[(2014, "Mw")] == pytest.approx(0.0, abs=0.02)


def test_magnitude_adjustment_hits_only_the_type_and_dates():
    from etas_forecasting import catalog
    df = pd.DataFrame({"Magnitude": [3.2, 3.2, 3.2], "Type": ["ML", "Ml", "ML"],
                       "dt": pd.to_datetime(["2014-02-01", "2014-02-01", "2013-12-31"])})
    m = catalog.adjusted_magnitudes(df, catalog.parse_adjust("ML:0.3:2014-01-01"))
    assert list(m) == [3.5, 3.2, 3.2]
    assert list(catalog.adjusted_magnitudes(df, None)) == [3.2, 3.2, 3.2]


def test_agency_offsets_finds_a_step_of_the_reference():
    rows = []
    for k, year in enumerate((2013, 2014)):
        for e in range(30):
            ev = f"{year}{e}"
            rows += [{"isc_evid": ev, "time": f"{year}-05-01T00:00:00", "author": "ISK", "mag_type": "ML",
                      "mag": 3.5 + 0.1 * k}, {"isc_evid": ev, "time": f"{year}-05-01T00:00:00",
                                              "author": "ATH", "mag_type": "ML", "mag": 3.3}]
    out = {r["year"]: r["mean"] for r in isc.agency_offsets(pd.DataFrame(rows), others=(("ATH", "ML"),))}
    assert out[2013] == pytest.approx(0.2) and out[2014] == pytest.approx(0.3)
