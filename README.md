# ORBITGUARD AI
## AI-Powered Space Debris Detection, Satellite Tracking & Orbital Collision Risk Monitoring System

ORBITGUARD AI is a Streamlit-based academic research prototype for exploring public satellite catalogues, propagating orbital objects with SGP4, visualizing their positions in 3D, screening sampled close approaches, and flagging orbital-element outliers with Isolation Forest.

> **Scientific and safety limitation:** This is not an operational Space Situational Awareness (SSA) service. Public TLE/GP data is not live radar/optical telemetry. The close-approach module is a coarse geometric screening tool, not a validated conjunction assessment. It does not calculate collision probability or recommend avoidance manoeuvres.

## Features

- Fetches public TLE catalogues from CelesTrak: space stations, active satellites, and debris.
- Parses TLE records and extracts NORAD IDs and orbital elements.
- Propagates selected objects with the SGP4 model.
- Displays current propagated positions in an interactive Plotly 3D view.
- Downloads catalogue data as CSV.
- Runs a configurable, sampled pairwise close-approach screen.
- Runs Isolation Forest statistical outlier screening on orbital elements.
- Downloads screening results as CSV.
- Includes methodology, limitations, and research-extension notes.

## Files (kept flat for easy GitHub upload)

```text
ORBITGUARD_AI/
├── app.py
├── orbitguard.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Run on your computer

Recommended: Python 3.11.

1. Install Python 3.11 from https://www.python.org/downloads/ .
2. Download and extract this repository ZIP.
3. Open Terminal / Command Prompt in the `ORBITGUARD_AI` folder.
4. Create and activate a virtual environment (recommended).

Windows:
```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

5. Install dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

6. Start the app:
```bash
streamlit run app.py
```

7. Streamlit prints a local URL, usually `http://localhost:8501`. Open it in your browser.

The app requires an internet connection to retrieve TLE catalogue data from CelesTrak.

## Deploy free with GitHub + Streamlit Community Cloud

### Part A — Put the project on GitHub

1. Download `ORBITGUARD_AI_GitHub_Complete.zip` and extract it.
2. Sign in to https://github.com/ .
3. Click **New repository**.
4. Repository name: `ORBITGUARD-AI` (or your preferred name).
5. Choose **Public** if you want to use the free Streamlit Community Cloud deployment path easily.
6. Click **Create repository**.
7. Open the new, empty repository.
8. Click **Add file → Upload files**.
9. Open the extracted `ORBITGUARD_AI` folder on your computer.
10. Upload these five files directly into the repository root:
    - `app.py`
    - `orbitguard.py`
    - `requirements.txt`
    - `README.md`
    - `.gitignore`
11. Click **Commit changes**.

Important: upload the files, not an extra nested `ORBITGUARD_AI/ORBITGUARD_AI` folder. `app.py` and `requirements.txt` must be visible on the repository's first page.

### Part B — Deploy the GitHub repository

1. Open https://share.streamlit.io/ .
2. Sign in using the same GitHub account.
3. Authorize Streamlit Community Cloud to access the repository if prompted.
4. Click **Create app** / **New app**.
5. Select your GitHub repository: `YOUR-USERNAME/ORBITGUARD-AI`.
6. Branch: `main` (or the branch where you uploaded the files).
7. Main file path: `app.py`.
8. Click **Deploy**.
9. Wait while Streamlit installs `requirements.txt` and starts the app.
10. When deployment finishes, Streamlit gives you a public app URL. Open it and test the catalogue fetch.

### Part C — Update the deployed app later

1. Edit a file in GitHub using the pencil icon, or upload the replacement file.
2. Commit the changes to the same branch.
3. Streamlit Community Cloud normally detects the commit and redeploys automatically. If it does not, open the app dashboard and choose **Reboot**.

## Troubleshooting

**`ModuleNotFoundError`**
- Confirm `app.py`, `orbitguard.py`, and `requirements.txt` are all in the repository root.
- Do not upload only a parent folder that hides the Python files one level deeper.
- The imports in this project are intentionally flat: `from orbitguard import ...`.

**Dependency installation fails**
- The app is configured for Python 3.11-compatible pinned dependencies.
- In Streamlit Community Cloud, check the app's advanced settings/runtime selection if available, and use Python 3.11.
- Reboot the app after changing dependency files.

**CelesTrak request fails**
- The app needs outbound internet access to `celestrak.org`.
- CelesTrak may temporarily rate-limit or change service availability. Wait and retry with the sidebar refresh button.
- A network failure does not mean the Python application code is broken.

**App is slow**
- Start with 20–30 objects for close-approach screening.
- Increase the number of objects and reduce the time step only after testing performance. Pairwise comparisons grow approximately with the square of the number of objects.

## Methodology overview

1. CelesTrak public GP/TLE retrieval.
2. TLE parsing and orbital-element extraction.
3. SGP4 propagation to TEME position and velocity.
4. Interactive 3D geometric visualization.
5. Discrete-time pairwise separation screening.
6. StandardScaler + Isolation Forest statistical outlier screening.

## Important limitations and future research

- The current globe is a geometric reference sphere. Propagated TEME coordinates are not transformed into Earth-fixed ITRF coordinates, so this is not a geographic Earth map.
- The pairwise screen checks discrete sample times. It may miss a close approach between samples and does not use state covariance.
- Collision probability requires reliable uncertainty/covariance information and validated encounter-plane probability methods.
- The AI module analyzes one catalogue snapshot. It does not prove a satellite manoeuvre, detect fragmentation, or establish causation.
- This project does not independently discover uncatalogued debris from sensor observations.

Possible future work: historical TLE/OMM storage, temporal anomaly detection, validated coordinate transforms, conjunction data message integration, covariance-aware encounter analysis, model evaluation, and a database-backed alert history.

## References

- CelesTrak: https://celestrak.org/NORAD/elements/
- SGP4 Python package: https://pypi.org/project/sgp4/
- NASA Orbital Debris Program Office: https://orbitaldebris.jsc.nasa.gov/
- Streamlit Community Cloud: https://docs.streamlit.io/deploy/streamlit-community-cloud
