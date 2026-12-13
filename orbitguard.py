"""ORBITGUARD AI: orbital catalogue, SGP4 propagation and research screening utilities.

Important: this is an educational research prototype, not an operational
space-surveillance or collision-avoidance service.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests
from sgp4.api import Satrec, jday
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php"
ALLOWED_GROUPS = {"stations", "active", "debris"}


def fetch_tle_group(group: str = "stations") -> str:
    """Download a public CelesTrak GP catalogue in name/line1/line2 format."""
    if group not in ALLOWED_GROUPS:
        raise ValueError(f"Unsupported group: {group}")
    response = requests.get(
        CELESTRAK_URL,
        params={"GROUP": group, "FORMAT": "TLE"},
        timeout=45,
        headers={"User-Agent": "ORBITGUARD-AI-Student-Research/1.0"},
    )
    response.raise_for_status()
    body = response.text.strip()
    if not body or "1 " not in body or "2 " not in body:
        raise ValueError("CelesTrak returned no usable TLE records. Try again later.")
    return body


def parse_tle_records(text: str) -> list[dict[str, Any]]:
    """Parse standard 3-line TLE records and skip malformed entries safely."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    records: list[dict[str, Any]] = []
    i = 0
    while i + 2 < len(lines):
        name, line1, line2 = lines[i:i + 3]
        if line1.startswith("1 ") and line2.startswith("2 "):
            try:
                sat = Satrec.twoline2rv(line1, line2)
                eccentricity_text = line2[26:33].strip()
                records.append({
                    "name": name.lstrip("0 ") or name,
                    "norad_id": int(sat.satnum),
                    "line1": line1,
                    "line2": line2,
                    "inclination_deg": float(line2[8:16]),
                    "raan_deg": float(line2[17:25]),
                    "eccentricity": float("0." + eccentricity_text),
                    "argument_perigee_deg": float(line2[34:42]),
                    "mean_anomaly_deg": float(line2[43:51]),
                    "mean_motion_rev_day": float(line2[52:63]),
                })
                i += 3
            except (ValueError, IndexError):
                i += 1
        else:
            i += 1
    return records


def _julian_parts(dt: datetime) -> tuple[float, float]:
    """Convert a datetime to SGP4 Julian date parts, treating naive values as UTC."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    seconds = dt.second + dt.microsecond / 1_000_000
    return jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, seconds)


def propagate_record(record: dict[str, Any], dt: datetime) -> dict[str, Any] | None:
    """Propagate one TLE with SGP4. Returns TEME position (km), velocity (km/s)."""
    sat = Satrec.twoline2rv(record["line1"], record["line2"])
    jd, fr = _julian_parts(dt)
    error, position, velocity = sat.sgp4(jd, fr)
    if error != 0:
        return None
    return {
        "name": record["name"],
        "norad_id": record["norad_id"],
        "x_km": float(position[0]),
        "y_km": float(position[1]),
        "z_km": float(position[2]),
        "vx_km_s": float(velocity[0]),
        "vy_km_s": float(velocity[1]),
        "vz_km_s": float(velocity[2]),
    }


def propagate_catalogue(
    records: list[dict[str, Any]], dt: datetime
) -> list[dict[str, Any]]:
    positions = []
    for record in records:
        try:
            result = propagate_record(record, dt)
            if result is not None:
                positions.append(result)
        except Exception:
            continue
    return positions


def build_orbit_trace(
    record: dict[str, Any],
    start: datetime,
    hours: int = 3,
    step_minutes: int = 5,
) -> list[dict[str, Any]]:
    """Generate sampled future positions for one satellite."""
    if step_minutes <= 0 or hours <= 0:
        raise ValueError("hours and step_minutes must be positive")
    count = int(hours * 60 / step_minutes) + 1
    points = []
    for index in range(count):
        point = propagate_record(
            record, start + timedelta(minutes=index * step_minutes)
        )
        if point is not None:
            points.append(point)
    return points


def screen_close_approaches(
    records: list[dict[str, Any]],
    start: datetime,
    horizon_hours: int = 6,
    step_minutes: int = 5,
    threshold_km: float = 25.0,
) -> list[dict[str, Any]]:
    """Coarse sampled pairwise geometric screen; not conjunction assessment."""
    if len(records) < 2:
        return []
    if horizon_hours <= 0 or step_minutes <= 0 or threshold_km <= 0:
        raise ValueError("Screening settings must be positive")

    best: dict[tuple[int, int], dict[str, Any]] = {}
    count = int(horizon_hours * 60 / step_minutes) + 1

    for index in range(count):
        sample_time = start + timedelta(minutes=index * step_minutes)
        positions = propagate_catalogue(records, sample_time)
        for i, a in enumerate(positions):
            for b in positions[i + 1:]:
                dx = a["x_km"] - b["x_km"]
                dy = a["y_km"] - b["y_km"]
                dz = a["z_km"] - b["z_km"]
                distance = (dx * dx + dy * dy + dz * dz) ** 0.5
                if distance <= threshold_km:
                    key = tuple(sorted((a["norad_id"], b["norad_id"])))
                    if key not in best or distance < best[key]["separation_km"]:
                        best[key] = {
                            "object_a": a["name"],
                            "norad_a": a["norad_id"],
                            "object_b": b["name"],
                            "norad_b": b["norad_id"],
                            "closest_sample_utc": sample_time.isoformat(),
                            "separation_km": round(distance, 3),
                            "screening_threshold_km": threshold_km,
                        }
    return sorted(best.values(), key=lambda item: item["separation_km"])


def detect_catalogue_outliers(
    records: list[dict[str, Any]], contamination: float = 0.05
) -> pd.DataFrame:
    """Flag cross-sectional orbital-element outliers using Isolation Forest."""
    features = [
        "inclination_deg",
        "eccentricity",
        "mean_motion_rev_day",
        "raan_deg",
        "argument_perigee_deg",
        "mean_anomaly_deg",
    ]
    df = pd.DataFrame(records)
    if len(df) < 10 or not set(features).issubset(df.columns):
        return pd.DataFrame()

    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([float("inf"), float("-inf")], float("nan"))
    valid = X.notna().all(axis=1)
    X = X.loc[valid]
    if len(X) < 10:
        return pd.DataFrame()

    scaled = StandardScaler().fit_transform(X)
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )
    labels = model.fit_predict(scaled)
    scores = model.decision_function(scaled)
    result = df.loc[X.index, ["name", "norad_id"] + features].copy()
    result["anomaly_label"] = ["OUTLIER" if value == -1 else "NORMAL" for value in labels]
    result["anomaly_score"] = scores
    return (
        result[result["anomaly_label"] == "OUTLIER"]
        .sort_values("anomaly_score")
        .reset_index(drop=True)
    )
