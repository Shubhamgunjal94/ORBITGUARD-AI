
"""
ORBITGUARD AI
Satellite Tracking and Space Debris Research System

Data:
- CelesTrak public GP/TLE catalogue
- NASA Orbital Debris research references

Processing:
- SGP4 propagation
- Orbital trajectory generation
- Close-approach screening
- Isolation Forest anomaly detection

Research prototype only. Not an operational collision warning system.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sgp4.api import Satrec, jday
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php"

ALLOWED_GROUPS = {
    "stations",
    "active",
    "debris",
}


# ============================================================
# NASA RESEARCH SOURCES
# ============================================================

def fetch_nasa_reference_data() -> dict[str, str]:
    """
    NASA research and reference sources.

    These are research links, not satellite TLE feeds.
    """

    return {
        "NASA Orbital Debris Program Office":
            "https://orbitaldebris.jsc.nasa.gov/",

        "NASA Orbital Debris Quarterly News":
            "https://orbitaldebris.jsc.nasa.gov/quarterly-news/",

        "NASA Technical Reports Server":
            "https://ntrs.nasa.gov/",

        "NASA Open Data Portal":
            "https://data.nasa.gov/",

        "NASA JPL Small Body Database":
            "https://ssd-api.jpl.nasa.gov/doc/",
    }


# ============================================================
# HTTP SESSION
# ============================================================

def _build_session() -> requests.Session:

    session = requests.Session()

    # Keep retries deliberately short. Streamlit apps should not block
    # for minutes when an external catalogue is unavailable.
    retry = Retry(
        total=1,
        connect=1,
        read=0,
        status=1,
        backoff_factor=0.25,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=False,
    )

    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=4,
        pool_maxsize=4,
    )

    session.mount("https://", adapter)

    session.headers.update({
        "User-Agent":
            "ORBITGUARD-AI-Student-Research/1.0",

        "Accept":
            "text/plain, application/json, */*",
    })

    return session


# ============================================================
# FETCH CELESTRAK DATA
# ============================================================

def fetch_tle_group(group: str = "stations") -> str:
    """
    Fetch satellite GP/TLE catalogue from CelesTrak.
    """

    if group not in ALLOWED_GROUPS:

        raise ValueError(
            f"Unsupported catalogue group: {group}"
        )

    session = _build_session()

    try:

        response = session.get(
            CELESTRAK_URL,

            params={
                "GROUP": group,
                "FORMAT": "TLE",
            },

            timeout=(5, 10),
        )

        response.raise_for_status()

        body = response.text.strip()

        if not body:
            raise ValueError("CelesTrak returned an empty response.")

        lines = [
            line.strip()
            for line in body.splitlines()
            if line.strip()
        ]

        valid_record = any(
            lines[index + 1].startswith("1 ")
            and lines[index + 2].startswith("2 ")
            for index in range(len(lines) - 2)
        )

        if not valid_record:
            preview = body[:250].replace("\n", " ")
            raise ValueError(
                "CelesTrak response did not contain valid three-line TLE records. "
                f"Response preview: {preview}"
            )

        return body

    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "CelesTrak request timed out after the short connection/read limits. "
            "The Streamlit server may not be able to reach celestrak.org, "
            "or the provider may be temporarily slow. "
            f"Details: {type(exc).__name__}: {exc}"
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            "CelesTrak connection failed. Check server network access, DNS, "
            "TLS, rate limits or service availability. "
            f"Details: {type(exc).__name__}: {exc}"
        ) from exc

    finally:

        session.close()


# ============================================================
# PARSE TLE RECORDS
# ============================================================

def parse_tle_records(
    text: str,
) -> list[dict[str, Any]]:

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    records = []

    index = 0

    while index + 2 < len(lines):

        name = lines[index]
        line1 = lines[index + 1]
        line2 = lines[index + 2]

        if not (
            line1.startswith("1 ")
            and line2.startswith("2 ")
        ):

            index += 1
            continue

        try:

            sat = Satrec.twoline2rv(
                line1,
                line2,
            )

            eccentricity = float(
                "0." + line2[26:33].strip()
            )

            record = {

                "name": name,

                "norad_id": int(sat.satnum),

                "line1": line1,

                "line2": line2,

                "inclination_deg":
                    float(line2[8:16]),

                "raan_deg":
                    float(line2[17:25]),

                "eccentricity":
                    eccentricity,

                "argument_perigee_deg":
                    float(line2[34:42]),

                "mean_anomaly_deg":
                    float(line2[43:51]),

                "mean_motion_rev_day":
                    float(line2[52:63]),
            }

            records.append(record)

            index += 3

        except (
            ValueError,
            IndexError,
        ):

            index += 1

    return records


# ============================================================
# DATETIME CONVERSION
# ============================================================

def _julian_parts(
    dt: datetime,
) -> tuple[float, float]:

    if dt.tzinfo is None:

        dt = dt.replace(
            tzinfo=timezone.utc
        )

    dt = dt.astimezone(
        timezone.utc
    )

    seconds = (
        dt.second
        + dt.microsecond / 1_000_000
    )

    return jday(
        dt.year,
        dt.month,
        dt.day,
        dt.hour,
        dt.minute,
        seconds,
    )


# ============================================================
# SINGLE SATELLITE PROPAGATION
# ============================================================

def propagate_record(
    record: dict[str, Any],
    dt: datetime,
) -> dict[str, Any] | None:

    sat = Satrec.twoline2rv(
        record["line1"],
        record["line2"],
    )

    jd, fr = _julian_parts(dt)

    error, position, velocity = sat.sgp4(
        jd,
        fr,
    )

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


# ============================================================
# PROPAGATE COMPLETE CATALOGUE
# ============================================================

def propagate_catalogue(
    records: list[dict[str, Any]],
    dt: datetime,
) -> list[dict[str, Any]]:

    positions = []

    for record in records:

        try:

            result = propagate_record(
                record,
                dt,
            )

            if result is not None:

                positions.append(result)

        except (
            ValueError,
            TypeError,
            KeyError,
        ):

            continue

    return positions


# ============================================================
# ORBIT TRAJECTORY
# ============================================================

def build_orbit_trace(
    record: dict[str, Any],
    start: datetime,
    hours: int = 3,
    step_minutes: int = 5,
) -> list[dict[str, Any]]:

    if hours <= 0 or step_minutes <= 0:

        raise ValueError(
            "hours and step_minutes must be positive."
        )

    count = int(
        hours * 60 / step_minutes
    ) + 1

    points = []

    for index in range(count):

        sample_time = (
            start
            + timedelta(
                minutes=index * step_minutes
            )
        )

        point = propagate_record(
            record,
            sample_time,
        )

        if point is not None:

            points.append(point)

    return points


# ============================================================
# CLOSE APPROACH SCREENING
# ============================================================

def screen_close_approaches(
    records: list[dict[str, Any]],
    start: datetime,
    horizon_hours: int = 6,
    step_minutes: int = 5,
    threshold_km: float = 25.0,
) -> list[dict[str, Any]]:

    """
    Coarse sampled geometric screening.

    NOT a validated conjunction assessment.
    Does not calculate collision probability.
    """

    if len(records) < 2:

        return []

    if (
        horizon_hours <= 0
        or step_minutes <= 0
        or threshold_km <= 0
    ):

        raise ValueError(
            "Screening settings must be positive."
        )

    best = {}

    sample_count = int(
        horizon_hours * 60 / step_minutes
    ) + 1

    for index in range(sample_count):

        sample_time = (
            start
            + timedelta(
                minutes=index * step_minutes
            )
        )

        positions = propagate_catalogue(
            records,
            sample_time,
        )

        for i, first in enumerate(positions):

            for second in positions[i + 1:]:

                dx = (
                    first["x_km"]
                    - second["x_km"]
                )

                dy = (
                    first["y_km"]
                    - second["y_km"]
                )

                dz = (
                    first["z_km"]
                    - second["z_km"]
                )

                distance = (
                    dx * dx
                    + dy * dy
                    + dz * dz
                ) ** 0.5

                if distance <= threshold_km:

                    pair_key = tuple(
                        sorted([
                            first["norad_id"],
                            second["norad_id"],
                        ])
                    )

                    if (
                        pair_key not in best
                        or distance
                        < best[pair_key]["separation_km"]
                    ):

                        best[pair_key] = {

                            "object_a":
                                first["name"],

                            "norad_a":
                                first["norad_id"],

                            "object_b":
                                second["name"],

                            "norad_b":
                                second["norad_id"],

                            "closest_sample_utc":
                                sample_time.isoformat(),

                            "separation_km":
                                round(distance, 3),

                            "screening_threshold_km":
                                threshold_km,
                        }

    return sorted(
        best.values(),
        key=lambda item: item["separation_km"],
    )


# ============================================================
# AI ANOMALY DETECTION
# ============================================================

def detect_catalogue_outliers(
    records: list[dict[str, Any]],
    contamination: float = 0.05,
) -> pd.DataFrame:

    features = [

        "inclination_deg",

        "eccentricity",

        "mean_motion_rev_day",

        "raan_deg",

        "argument_perigee_deg",

        "mean_anomaly_deg",
    ]

    df = pd.DataFrame(records)

    if len(df) < 10:

        return pd.DataFrame()

    if not set(features).issubset(df.columns):

        return pd.DataFrame()

    X = df[features].apply(
        pd.to_numeric,
        errors="coerce",
    )

    X = X.replace(
        [float("inf"), float("-inf")],
        float("nan"),
    )

    valid = X.notna().all(axis=1)

    X = X.loc[valid]

    if len(X) < 10:

        return pd.DataFrame()

    scaler = StandardScaler()

    scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )

    labels = model.fit_predict(scaled)

    scores = model.decision_function(scaled)

    result = df.loc[
        X.index,
        ["name", "norad_id"] + features,
    ].copy()

    result["anomaly_label"] = [

        "OUTLIER" if label == -1 else "NORMAL"

        for label in labels
    ]

    result["anomaly_score"] = scores

    return (

        result[
            result["anomaly_label"] == "OUTLIER"
        ]

        .sort_values("anomaly_score")

        .reset_index(drop=True)
    )
