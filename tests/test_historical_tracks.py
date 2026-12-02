"""Adapter for non-ADS-B movers: output must load as canonical tracks.

Truth comes from pyproj (geodesic forward problem and WGS84 conversion), not
from the adapter's own formulas.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyproj import Geod

from dopplergeist.tracks import load_tracks

spec = importlib.util.spec_from_file_location(
    "historical_tracks", Path(__file__).resolve().parents[1] / "scripts" / "historical_tracks.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def test_waypoints_load_and_hit_fixes(tmp_path):
    src = tmp_path / "w.csv"
    pd.DataFrame({"flight_id": ["F4U-1"] * 3,
                  "time_utc": ["1943-11-01T21:00:00Z", "1943-11-01T21:01:00Z", "1943-11-01T21:02:00Z"],
                  "lat": [-6.30, -6.28, -6.26], "lon": [155.00, 155.02, 155.04],
                  "alt_ft": [3000, 3000, 3000]}).to_csv(src, index=False)
    out = tmp_path / "t.csv"
    adapter.main(["waypoints", str(src), "--out", str(out), "--typecode", "F4U"])
    tracks, report = load_tracks(out)
    assert report["segments"] == 1 and not report["unknown_types_excluded"]
    t = tracks[0]
    assert t.time[0] == pd.Timestamp("1943-11-01T21:00:00Z").timestamp()
    assert t.lat[-1] == pytest.approx(-6.26, abs=1e-6)
    assert t.altitude[0] == pytest.approx(914.4, abs=1e-3)
    assert np.allclose(np.diff(t.time), 1.0)


def test_dead_reckoning_matches_geodesic(tmp_path):
    src = tmp_path / "d.csv"
    rows = [{"flight_id": "LST-1", "time_utc": "1943-11-01T20:00:00Z", "lat": -6.40, "lon": 154.90},
            {"flight_id": "LST-1", "time_utc": "1943-11-01T20:10:00Z", "course_deg": 90, "speed_kn": 10},
            {"flight_id": "LST-1", "time_utc": "1943-11-01T20:20:00Z", "course_deg": 45, "speed_kn": 8}]
    pd.DataFrame(rows).to_csv(src, index=False)
    out = tmp_path / "t.csv"
    adapter.main(["dead-reckon", str(src), "--out", str(out), "--step", "10"])
    table = pd.read_csv(out)
    geod = Geod(ellps="WGS84")
    lon1, lat1, _ = geod.fwd(154.90, -6.40, 90, 600 * 10 * 0.514444)
    lon2, lat2, _ = geod.fwd(lon1, lat1, 45, 600 * 8 * 0.514444)
    # Short legs: spherical-step reckoning agrees with the geodesic to metres.
    for t_s, (lat, lon) in ((600, (lat1, lon1)), (1200, (lat2, lon2))):
        row = table.iloc[table.time_s.sub(table.time_s.iloc[0] + t_s).abs().argmin()]
        _, _, dist = geod.inv(row.lon, row.lat, lon, lat)
        assert dist < 25.0
    tracks, _ = load_tracks(out)
    assert tracks and tracks[0].aircraft_class == "piston"


def test_rejects_naive_timestamps(tmp_path):
    src = tmp_path / "w.csv"
    pd.DataFrame({"flight_id": ["x", "x"], "time_utc": ["1943-11-01T21:00:00", "1943-11-01T21:01:00"],
                  "lat": [0, 0.1], "lon": [0, 0.1]}).to_csv(src, index=False)
    with pytest.raises(ValueError, match="explicit UTC"):
        adapter.main(["waypoints", str(src), "--out", str(tmp_path / "o.csv")])
