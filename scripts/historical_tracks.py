"""Build canonical DOPPLERGEIST track CSVs from non-ADS-B sources.

ADSB.lol only covers the recent past. Older or non-broadcast movers (WWII
aircraft from action reports, ships from deck logs, AIS exports) can still be
modelled if their positions and times are known. This adapter turns such records
into the canonical track table that `dopplergeist.tracks.load_tracks` and the
configured research command (`dopplergeist run`, `"tracks": [...]`) already read:
columns flight_id, time_s (Unix UTC), lat, lon, alt_m, typecode, aircraft_class.

Two input modes:

waypoints   CSV with flight_id, time_utc, lat, lon and altitude (alt_m or alt_ft).
            Optional typecode, aircraft_class. Positions are interpolated onto
            a regular grid; sea-level movers use alt_m=0 (or omit altitude).
dead-reckon CSV of log legs: flight_id, time_utc, lat, lon (first row = fix),
            then rows with time_utc, course_deg, speed_kn (and optional alt_m).
            Position is advanced along each leg from the previous fix, which is
            how deck logs and action reports typically describe movement.

The model treats the sound source as a point moving on a cubic spline, so the
output is only as good as the timeline. A global clock error is something the
matcher can sweep (`scoring.time_sweep_s`, `filters.known_time_tolerance_s`);
position error across the pass is not, and shifts the inferred geometry.

Limits you must keep in mind:
* Jets are rejected by `load_tracks`; for ships use `--aircraft-class piston`,
  a label the loader accepts. It does not mean the vessel has a piston engine.
* The loader requires >= 3 samples per segment and no gaps over `max_track_gap_s`.
* Altitude is treated as ellipsoidal height in metres.

Example:
    python scripts/historical_tracks.py waypoints legs.csv --out tracks.csv --step 1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)
KNOT = 0.514444


def _ecef(lat, lon, h):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    return np.column_stack(((n + h) * np.cos(lat) * np.cos(lon),
                            (n + h) * np.cos(lat) * np.sin(lon),
                            (n * (1 - E2) + h) * np.sin(lat)))


def _geodetic(xyz):
    x, y, z = xyz.T
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - E2))
    for _ in range(6):
        n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - E2 * n / (n + h)))
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.rad2deg(lat), np.rad2deg(lon), h


def _utc(value):
    if isinstance(value, (int, float, np.number)):
        return float(value)
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError(f"time {value!r} needs an explicit UTC offset (use Z)")
    return stamp.timestamp()


def _altitude(row):
    if "alt_m" in row and pd.notna(row["alt_m"]):
        return float(row["alt_m"])
    if "alt_ft" in row and pd.notna(row["alt_ft"]):
        return float(row["alt_ft"]) * 0.3048
    return 0.0


def _labels(group, default_type, default_class):
    first = group.iloc[0]
    typecode = str(first["typecode"]) if "typecode" in group and pd.notna(first.get("typecode")) else default_type
    klass = (str(first["aircraft_class"]) if "aircraft_class" in group and pd.notna(first.get("aircraft_class"))
             else default_class)
    return typecode, klass


def _resample(times, xyz, step):
    """Linear resampling in ECEF between fixes (short legs: error << position error)."""
    # Offsets from the first fix: pre-1970 Unix times are large negatives where float eps is ~1e-7 s.
    grid = times[0] + np.arange(int(np.floor((times[-1] - times[0]) / step + 1e-6)) + 1) * step
    out = np.column_stack([np.interp(grid, times, xyz[:, i]) for i in range(3)])
    return grid, out


def from_waypoints(frame, step, default_type, default_class):
    frames = []
    for flight_id, group in frame.groupby("flight_id", sort=False):
        group = group.copy()
        group["_t"] = group["time_utc"].map(_utc)
        group = group.sort_values("_t")
        if group["_t"].duplicated().any():
            raise ValueError(f"{flight_id}: duplicate waypoint times")
        if len(group) < 2:
            raise ValueError(f"{flight_id}: need at least two waypoints")
        alt = group.apply(_altitude, axis=1).to_numpy()
        xyz = _ecef(group.lat.to_numpy(float), group.lon.to_numpy(float), alt)
        grid, pos = _resample(group["_t"].to_numpy(), xyz, step)
        lat, lon, h = _geodetic(pos)
        typecode, klass = _labels(group, default_type, default_class)
        frames.append(pd.DataFrame({"flight_id": flight_id, "time_s": grid, "lat": lat, "lon": lon,
                                    "alt_m": h, "typecode": typecode, "aircraft_class": klass}))
    return pd.concat(frames, ignore_index=True)


def from_dead_reckoning(frame, step, default_type, default_class):
    frames = []
    for flight_id, group in frame.groupby("flight_id", sort=False):
        group = group.reset_index(drop=True)
        fix = group.iloc[0]
        if pd.isna(fix.get("lat")) or pd.isna(fix.get("lon")):
            raise ValueError(f"{flight_id}: first row must be a position fix (lat, lon)")
        lat, lon, alt = float(fix.lat), float(fix.lon), _altitude(fix)
        t0 = _utc(fix.time_utc)
        times, lats, lons, alts = [t0], [lat], [lon], [alt]
        for _, leg in group.iloc[1:].iterrows():
            t1 = _utc(leg.time_utc)
            if t1 <= times[-1]:
                raise ValueError(f"{flight_id}: legs must be in increasing time order")
            dt = t1 - times[-1]
            course = np.deg2rad(float(leg.course_deg))
            speed = float(leg.speed_kn) * KNOT
            east, north = speed * np.sin(course), speed * np.cos(course)
            phi = np.deg2rad(lat)
            n = A / np.sqrt(1 - E2 * np.sin(phi) ** 2)
            m = A * (1 - E2) / (1 - E2 * np.sin(phi) ** 2) ** 1.5
            lat += np.rad2deg(north * dt / (m + alt))
            lon += np.rad2deg(east * dt / ((n + alt) * np.cos(phi)))
            if pd.notna(leg.get("alt_m")) or pd.notna(leg.get("alt_ft")):
                alt = _altitude(leg)
            times.append(t1); lats.append(lat); lons.append(lon); alts.append(alt)
        xyz = _ecef(np.array(lats), np.array(lons), np.array(alts))
        grid, pos = _resample(np.array(times), xyz, step)
        glat, glon, h = _geodetic(pos)
        typecode, klass = _labels(group, default_type, default_class)
        frames.append(pd.DataFrame({"flight_id": flight_id, "time_s": grid, "lat": glat, "lon": glon,
                                    "alt_m": h, "typecode": typecode, "aircraft_class": klass}))
    return pd.concat(frames, ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("waypoints", "dead-reckon"))
    parser.add_argument("source")
    parser.add_argument("--out", required=True)
    parser.add_argument("--step", type=float, default=1.0, help="output spacing in seconds (default 1)")
    parser.add_argument("--typecode", default="", help="default ICAO-style type label")
    parser.add_argument("--aircraft-class", default="piston", choices=("piston", "turbine"),
                        help="class label required by load_tracks; use piston for WWII aircraft and ships")
    args = parser.parse_args(argv)
    if args.step <= 0:
        parser.error("--step must be positive")
    frame = pd.read_csv(args.source)
    build = from_waypoints if args.mode == "waypoints" else from_dead_reckoning
    table = build(frame, args.step, args.typecode, args.aircraft_class)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"wrote {len(table)} samples for {table.flight_id.nunique()} movers to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
