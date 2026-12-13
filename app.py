from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from orbitguard import (
    detect_catalogue_outliers,
    fetch_tle_group,
    parse_tle_records,
    propagate_catalogue,
    screen_close_approaches,
)

st.set_page_config(
    page_title="ORBITGUARD AI",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {background: #07111f;}
    [data-testid="stMetric"] {
        background:#102238; padding:14px; border:1px solid #203b57;
        border-radius:12px;
    }
    h1,h2,h3 {color:#e8f3ff;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛰️ ORBITGUARD AI")
st.caption(
    "AI-powered space-debris research • Satellite tracking • "
    "Orbital close-approach screening"
)
st.warning(
    "Research prototype only. Public TLE/GP data is not live sensor telemetry. "
    "The close-approach tool is a coarse screening aid, not an operational "
    "collision warning or avoidance recommendation."
)

@st.cache_data(ttl=1800, show_spinner=False)
def load_catalogue(group: str):
    raw = fetch_tle_group(group)
    return parse_tle_records(raw)


with st.sidebar:
    st.header("Mission Control")
    group = st.selectbox(
        "Orbital catalogue",
        ["stations", "active", "debris"],
        format_func=lambda value: {
            "stations": "Space stations",
            "active": "Active satellites",
            "debris": "Debris catalogue",
        }[value],
    )
    max_objects = st.slider("Objects to display/process", 10, 500, 100, 10)
    refresh = st.button("↻ Fetch latest catalogue", type="primary", use_container_width=True)
    st.caption("Source: CelesTrak public General Perturbations (GP) catalogue")
    st.caption("Cache duration: 30 minutes. Use refresh to request new data.")

# Do not contact CelesTrak during application startup.
# Fetch data only after the user explicitly clicks the sidebar button.
if "catalogue_records" not in st.session_state:
    st.session_state.catalogue_records = None

if "catalogue_group" not in st.session_state:
    st.session_state.catalogue_group = None

if refresh:
    # Clear Streamlit's cached response only when the user requests a refresh.
    load_catalogue.clear()

    try:
        with st.spinner(f"Connecting to CelesTrak and loading {group}..."):
            fetched_records = load_catalogue(group)

        if not fetched_records:
            st.error("The data source returned no valid TLE records.")
        else:
            st.session_state.catalogue_records = fetched_records
            st.session_state.catalogue_group = group
            st.success(
                f"Successfully loaded {len(fetched_records):,} orbital records."
            )

    except Exception as exc:
        st.error("Could not retrieve the orbital catalogue.")
        st.code(f"{type(exc).__name__}: {exc}")
        st.info(
            "The dashboard is still available. CelesTrak could be temporarily "
            "unavailable, rate-limiting requests, or unreachable from the app host. "
            "Try fetching again later."
        )

all_records = st.session_state.catalogue_records
loaded_group = st.session_state.catalogue_group

if all_records is None:
    st.info(
        "Dashboard ready. No external request is made during startup. "
        "Choose a catalogue in Mission Control and click "
        "'Fetch latest catalogue' to load satellite data."
    )
    st.stop()

if loaded_group != group:
    st.warning(
        f"The loaded data is for '{loaded_group}'. Click "
        "'Fetch latest catalogue' to load the selected '{group}' catalogue."
    )
    st.stop()

if not all_records:
    st.error("The loaded catalogue contains no valid TLE records.")
    st.stop()

records = all_records[:max_objects]
now = datetime.now(timezone.utc)
positions = propagate_catalogue(records, now)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Catalogue records", f"{len(all_records):,}")
m2.metric("Objects selected", f"{len(records):,}")
m3.metric("Successful propagations", f"{len(positions):,}")
m4.metric("Data epoch view", now.strftime("%d %b %Y, %H:%M UTC"))

tab_tracker, tab_catalogue, tab_screen, tab_ai, tab_method = st.tabs(
    [
        "🌍 3D Earth Tracker",
        "📡 Satellite Catalogue",
        "⚠️ Close-Approach Screening",
        "🧠 AI Anomaly Screening",
        "📘 Methodology",
    ]
)

with tab_tracker:
    st.subheader("3D orbital-object view")
    if not positions:
        st.warning("No objects could be propagated at the current time.")
    else:
        fig = go.Figure()
        u = np.linspace(0, 2 * np.pi, 64)
        v = np.linspace(0, np.pi, 32)
        earth_radius = 6371.0
        x = earth_radius * np.outer(np.cos(u), np.sin(v))
        y = earth_radius * np.outer(np.sin(u), np.sin(v))
        z = earth_radius * np.outer(np.ones_like(u), np.cos(v))
        fig.add_trace(
            go.Surface(
                x=x, y=y, z=z,
                opacity=0.82,
                showscale=False,
                colorscale=[[0, "#0b3153"], [1, "#2877a8"]],
                name="Earth reference sphere",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[p["x_km"] for p in positions],
                y=[p["y_km"] for p in positions],
                z=[p["z_km"] for p in positions],
                mode="markers",
                marker={"size": 3.5, "color": "#ffb547"},
                text=[p["name"] for p in positions],
                customdata=[[p["norad_id"]] for p in positions],
                hovertemplate=(
                    "<b>%{text}</b><br>NORAD ID: %{customdata[0]}"
                    "<extra></extra>"
                ),
                name="Tracked objects",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            height=650,
            paper_bgcolor="#07111f",
            plot_bgcolor="#07111f",
            scene={
                "aspectmode": "data",
                "xaxis_title": "TEME X (km)",
                "yaxis_title": "TEME Y (km)",
                "zaxis_title": "TEME Z (km)",
                "bgcolor": "#07111f",
            },
            margin={"l": 0, "r": 0, "t": 20, "b": 0},
            legend={"orientation": "h"},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "SGP4 returns TEME coordinates. The sphere is a geometric Earth "
            "reference, not an Earth-fixed geographic map. A geospatial display "
            "requires a validated TEME-to-ITRF transformation."
        )

with tab_catalogue:
    st.subheader("Loaded orbital elements")
    catalogue_df = pd.DataFrame(records)
    display_cols = [
        "name", "norad_id", "inclination_deg", "eccentricity",
        "mean_motion_rev_day", "line1", "line2",
    ]
    st.dataframe(
        catalogue_df[display_cols],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "⬇ Download catalogue CSV",
        data=catalogue_df.to_csv(index=False).encode("utf-8"),
        file_name=f"orbitguard_{group}_catalogue.csv",
        mime="text/csv",
    )

with tab_screen:
    st.subheader("Sampled geometric close-approach screen")
    st.write(
        "The program propagates a limited subset at discrete future time steps "
        "and records object pairs that pass within the selected distance."
    )
    c1, c2 = st.columns(2)
    with c1:
        horizon = st.slider("Prediction horizon (hours)", 1, 24, 6)
        threshold = st.slider("Distance threshold (km)", 1, 100, 25)
    with c2:
        step = st.select_slider(
            "Time sampling interval (minutes)",
            options=[1, 2, 5, 10, 15],
            value=5,
        )
        if len(records) >= 2:
            pair_limit = st.slider(
                "Objects in screening subset",
                min_value=2,
                max_value=min(100, len(records)),
                value=min(30, len(records)),
                step=1,
            )
        else:
            pair_limit = 0
            st.warning(
                "At least two valid objects are required for close-approach screening."
            )
    st.caption(
        "Computation grows rapidly with object count and sampling frequency. "
        "Start with 20–30 objects."
    )
    if st.button(
        "▶ Run close-approach screen",
        type="primary",
        disabled=(len(records) < 2),
    ):
        with st.spinner("Propagating selected objects and comparing separations..."):
            try:
                events = screen_close_approaches(
                    records[:pair_limit],
                    now,
                    horizon_hours=horizon,
                    step_minutes=step,
                    threshold_km=float(threshold),
                )
                if events:
                    event_df = pd.DataFrame(events)
                    st.warning(f"{len(events)} candidate pair(s) found.")
                    st.dataframe(event_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "⬇ Download screening results",
                        event_df.to_csv(index=False).encode("utf-8"),
                        "orbitguard_close_approach_screen.csv",
                        "text/csv",
                    )
                else:
                    st.success(
                        "No pairs crossed this geometric threshold at the "
                        "sampled times in the selected subset."
                    )
            except Exception as exc:
                st.error(f"Screening failed: {exc}")
    st.info(
        "This is not a validated conjunction assessment. Discrete sampling can "
        "miss events between samples. No collision probability is calculated. "
        "Reliable probability assessment requires state covariance and a "
        "validated encounter-plane method."
    )

with tab_ai:
    st.subheader("Isolation Forest orbital-catalogue outlier screening")
    st.write(
        "The model identifies unusual combinations of orbital elements in the "
        "currently selected catalogue snapshot."
    )
    contamination = st.slider(
        "Expected outlier fraction (model setting)",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
    )
    if st.button("▶ Run AI anomaly screening", type="primary"):
        with st.spinner("Training Isolation Forest on selected orbital elements..."):
            try:
                outliers = detect_catalogue_outliers(records, contamination)
                if outliers.empty:
                    st.warning(
                        "Not enough valid records to run the model. Select a "
                        "larger catalogue group or increase the object limit."
                    )
                else:
                    st.metric("Potential statistical outliers", len(outliers))
                    st.dataframe(outliers, use_container_width=True, hide_index=True)
                    st.download_button(
                        "⬇ Download AI screening results",
                        outliers.to_csv(index=False).encode("utf-8"),
                        "orbitguard_ai_outliers.csv",
                        "text/csv",
                    )
            except Exception as exc:
                st.error(f"AI screening failed: {exc}")
    st.caption(
        "An outlier is not proof of a manoeuvre, fragmentation, malfunction, "
        "or any physical event. Temporal anomaly detection requires historical "
        "catalogue snapshots aligned by epoch."
    )

with tab_method:
    st.subheader("System architecture and scientific scope")
    st.markdown(
        """
        **1. Data acquisition** — retrieves public General Perturbations
        Two-Line Element (TLE) records from CelesTrak.

        **2. Parsing and validation** — extracts NORAD catalogue IDs and
        orbital elements from each TLE triplet.

        **3. Orbit propagation** — uses the SGP4 propagator to estimate
        satellite position and velocity in the TEME reference frame.

        **4. 3D visualization** — displays propagated object positions around
        a geometric Earth reference sphere.

        **5. Close-approach screening** — samples future positions and flags
        object pairs below a user-defined separation threshold.

        **6. AI anomaly screening** — applies feature scaling and Isolation
        Forest to identify statistical outliers in orbital elements.

        ### Current limitations

        - TLE/GP records are public catalogue data, not raw radar or optical
          observations and not guaranteed real-time sensor measurements.
        - This prototype does not independently detect previously uncatalogued
          debris.
        - The 3D view is not Earth-fixed; no geographic ground track is shown.
        - Pair screening is discrete and can miss a close approach between
          sample times.
        - No covariance-based collision probability or avoidance advice is
          produced.
        - Isolation Forest results are statistical flags, not confirmed events.

        ### Suggested research extensions

        - Store time-stamped historical TLE/OMM snapshots in a database.
        - Add temporal change-point/anomaly analysis.
        - Validate coordinate transformations and ground tracks.
        - Use conjunction data messages (CDMs) and covariance-aware methods
          where legitimately available.
        - Benchmark screening against labelled public research datasets.
        """
    )
    st.markdown(
        "[CelesTrak GP data](https://celestrak.org/NORAD/elements/) · "
        "[SGP4 Python package](https://pypi.org/project/sgp4/) · "
        "[NASA Orbital Debris Program](https://orbitaldebris.jsc.nasa.gov/)"
    )

st.divider()
st.caption(
    "ORBITGUARD AI • Academic project prototype • "
    f"Catalogue group: {group} • View generated at {now:%Y-%m-%d %H:%M:%S UTC}"
)
