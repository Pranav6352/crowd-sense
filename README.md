# Crowd Sense

**ML-powered bus crowd estimation and journey planning for Hyderabad, Telangana.**

Crowd Sense is a full-stack transit intelligence prototype designed for passengers travelling on the TGSRTC bus network. It brings route discovery, estimated bus occupancy, journey comparison, passenger feedback and operator analytics into a single web application.

The aim is to help commuters make informed trade-offs between travel time, waiting time and crowd levels, rather than simply recommending the shortest route.

> **Project status:** Active development. This is an independent academic prototype, not an official TGSRTC service. Crowd estimates and model evaluation currently use synthetic passenger data; they are not verified live passenger counts.

## Features

| Module | Capabilities |
| :--- | :--- |
| **Journey Planner** | Search origin and destination stops, discover direct and transfer journeys, compare travel times and crowd levels, view boarding stops, route maps and trip timelines, and recalculate after a delay. |
| **Stops & Live** | Search individual stops and major hubs, view incoming buses and estimated occupancy, receive wait-or-board suggestions, submit crowd reports and view route forecasts. |
| **Operator Analytics** | Explore model evaluation metrics, busiest stops, hourly demand and geospatial crowd heatmaps. |
| **Transit integrations** | SQLite-backed GTFS route data, GPS telemetry ingestion and a GTFS-Realtime adapter with a simulated fallback. |
| **Operations diagnostics** | Inspect storage, recent journey anomalies and sanity-check results through diagnostic endpoints. |

## Architecture

```mermaid
flowchart TD
    U["React web app"] --> A["FastAPI REST API"]
    A --> J["Journey planning & ranking"]
    A --> C["Crowd prediction"]
    J --> C
    J --> D["SQLite / GTFS"]
    C --> M["XGBoost model"]
    C --> D
    T["Feedback & GPS telemetry"] --> A
    A --> O["Operator analytics"]
```

The journey engine discovers candidate routes from GTFS trips and stop sequences, evaluates transfer feasibility, estimates crowd occupancy and ranks the alternatives. Its ranking considers ride duration, waiting time, crowd level, transfers and walking distance.

The [Phase 1 development branch](https://github.com/Pranav6352/crowd-sense/tree/phase1/model-inference-fix) adds model-schema validation, trip-position-based inference, per-stop crowd estimates, distinct boarding and peak occupancy values, and explicit ML/fallback health reporting.

## Technology stack

| Layer | Technologies |
| :--- | :--- |
| Frontend | React, Vite, Tailwind CSS, Lucide icons |
| Maps and visualization | Leaflet, OpenStreetMap-based CARTO tiles, OSRM, Recharts |
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| Data | SQLite, GTFS, GTFS-Realtime adapter |
| Machine learning | XGBoost, scikit-learn, Pandas, NumPy, Joblib |
| Engineering | Git, GitHub, Git LFS, pytest, unittest |

Leaflet, Tailwind and map-related resources are loaded through external services in the current frontend, so internet access may be needed for the complete map and styling experience.

## Machine learning

The existing numeric XGBoost artifact estimates passenger counts from 11 features:

- **Time:** day of week, hour, weekend indicator, peak-hour indicator and cyclical sine/cosine encodings for day and hour.
- **Stop context:** number of serving routes and hub score.
- **Trip context:** normalized stop progress along a representative trip.

Occupancy is calculated against a prototype capacity of 60 passengers. This is an assumed reference capacity, not a verified capacity for every vehicle. The current numeric inference implementation is capped at that reference capacity; improved overcapacity and footboard handling remains on the roadmap.

### Prototype evaluation

The checked-in [model metrics](crowd-sense/backend/ml/model_metrics.json) report 36,000 synthetic training samples and 9,000 synthetic test samples for the existing artifact.

| Model | MAE (passengers) | RMSE | R² | Crowd classification accuracy |
| :--- | ---: | ---: | ---: | ---: |
| Random Forest | 3.376 | 4.200 | 0.6674 | 95.71% |
| **XGBoost (selected)** | **3.330** | **4.132** | **0.6781** | 95.57% |

These metrics describe performance on generated data only. MAE is an average absolute prediction error, not a guaranteed error bound. Real-world accuracy will require representative observed passenger counts and independent evaluation.

The newer training pipeline in `ml/train_model.py` has a broader feature schema. Do **not** run it over the existing artifact until the training and serving contracts are aligned.

## Repository structure

```text
crowd-sense/
├── frontend/                    # React/Vite application
│   ├── src/App.jsx               # Planner, Stops & Live, Analytics
│   ├── src/components/           # Journey map and operations UI
│   └── vite.config.js            # Local API proxy
├── crowd-sense/backend/
│   ├── app/main.py               # FastAPI endpoints and ML inference
│   ├── app/journey/              # Routes, transfers, ETA, crowd and ranking
│   ├── app/ops/                  # Operations diagnostics
│   ├── data/                    # GTFS data and SQLite database (Git LFS)
│   ├── ml/                      # Model artifact, metrics and training code
│   ├── tests/                   # Backend regression tests
│   └── requirements.txt
└── start_crowd_sense.bat
```

## Getting started

### Prerequisites

- Git and Git LFS (the transit database is tracked with LFS).
- Python 3.14 (used in local project testing).
- Node.js 22.12+ and npm (compatible with the checked-in Vite version).

### 1. Clone the repository

For the latest model integration and journey-prediction fixes, use the active Phase 1 branch while its pull request is under review.

```powershell
git lfs install
git clone https://github.com/Pranav6352/crowd-sense.git
cd crowd-sense
git switch --track origin/phase1/model-inference-fix
git lfs pull
```

Make sure `crowd-sense/backend/data/hyderabad_transit.db` is downloaded as the actual SQLite database, not a Git LFS pointer.

### 2. Start the backend

From the repository root, in a PowerShell terminal:

```powershell
cd crowd-sense/backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Health check: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)
- Interactive API documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

On the Phase 1 branch, look for `model_loaded: true` and `prediction_mode: "ml"`. A heuristic fallback is explicitly reported if model validation fails.

### 3. Start the frontend

Open a second terminal at the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Vite forwards `/api` requests to the local FastAPI server on port 8000.

Try **Secunderabad → Mehdipatnam**, select a departure time and compare the available journey options.

### 4. Run tests

With the backend environment activated, from `crowd-sense/backend`:

```powershell
python -m pytest -v --basetemp "$env:TEMP\crowd-sense-pytest-$([guid]::NewGuid())"
```

The unique temporary directory also avoids a previously observed Windows pytest cleanup permission issue. Tests cover model loading, feature order and validation, route crowd calculations, transfer feasibility, journey ranking, API responses, database startup and native model migration.

### Native XGBoost model migration (Phase 1 branch)

The repository includes a legacy model serialized with XGBoost 3.3.0. A newer XGBoost runtime can emit a compatibility warning. The branch includes `ml/migrate_legacy_model.py` to create a native `.ubj` model and a manifest **without retraining or replacing the original Joblib artifact**.

Run the migration only in an isolated environment using the original XGBoost version, and only for the trusted, inspected artifact. The script checks artifact identity and compares 210 reference predictions. The backend checks the resulting manifest and prediction parity before preferring the native model. Windows migration verification is still pending.

## API overview

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| GET | `/api/health` | Backend/model readiness and metrics |
| GET | `/api/stops/search?q=Secunderabad` | Search transit stops |
| POST | `/api/journey/plan` | Discover and rank journeys |
| GET | `/api/routes/by-stop/{stop_id}` | Incoming buses and occupancy estimates |
| GET | `/api/routes/{route_id}/forecast` | Route-level crowd forecast |
| GET | `/api/routes/{route_id}/live-buses` | Vehicle map data |
| POST | `/api/feedback` | Submit passenger crowd feedback |
| POST | `/api/telemetry/live` | Submit GPS telemetry |
| POST | `/api/telemetry/gtfs-rt` | Ingest GTFS-Realtime data |
| POST | `/api/telemetry/gtfs-rt/sync` | Sync an external or simulated feed |
| GET | `/api/analytics/heatmap` | Geospatial crowd estimates |
| GET | `/api/analytics/hourly-demand` | Hourly demand estimates |
| GET | `/api/analytics/busiest-stops` | Busiest stops |
| GET | `/api/ops/status` | Operations diagnostics |

For an external GTFS-Realtime feed, the backend accepts `GTFS_RT_URL`; protobuf ingestion may require the optional `gtfs-realtime-bindings` package. A verified TGSRTC live feed is not bundled. See the interactive API documentation for request and response schemas.

## Development roadmap

- [x] Build the three-tab transit dashboard and journey planner.
- [x] Train and evaluate a synthetic-data crowd prediction prototype.
- [x] Implement passenger feedback, GPS ingestion and operator analytics.
- [x] Implement model loading, feature validation and route-specific prediction fixes on the Phase 1 branch.
- [ ] Complete native-model migration validation and merge the [Phase 1 pull request](https://github.com/Pranav6352/crowd-sense/pull/1).
- [ ] Align Planner and Stops & Live inference; improve multi-bay origin selection, travel-time calculations and feedback persistence.
- [ ] Align the newer training and serving pipelines, validate six-tier crowd categories and support verified vehicle-specific capacity.
- [ ] **Smart Insights:** show 3–4 contextual passenger questions with concise answers grounded in retrieved route, occupancy and wait-time data using LLM tool calling; support a rule-based fallback (no free-text chatbot).
- [ ] Validate predictions against authorized observed transit data; improve authentication, privacy, monitoring and deployment readiness.

## Author

**[Pranav Kumar](https://github.com/Pranav6352)** — B.Tech Computer Science and Engineering

Built as a hands-on full-stack and machine learning engineering project focused on feature engineering, API development, transit data, predictive modelling, testing and reliable AI integration.
