# ride-demand-mlops

[![CI](https://github.com/ALikesToCode/ride-demand-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/ALikesToCode/ride-demand-mlops/actions/workflows/ci.yml)

An end-to-end MLOps pipeline that forecasts hourly bike-share rentals, runnable on one
machine with no cloud account. It downloads a public dataset at a pinned checksum,
validates it, builds leak-free time features, trains a tracked model, promotes it only if
it beats the current one, serves it over HTTP and in batch, and watches for drift.

```mermaid
flowchart LR
  download --> validate --> features --> train --> evaluate --> promote
  features --> drift
  promote -- "moves symlink" --> production[("models/production")]
  production --> api["FastAPI service"]
  production --> batch["batch CLI"]
  drift -. "monitor --retrain" .-> train
```

| Piece | Tool |
|---|---|
| Environment and lockfile | uv |
| Data and pipeline versioning | DVC, local remote |
| Schema validation | pandera |
| Model | scikit-learn `HistGradientBoostingRegressor`, Poisson loss |
| Experiment tracking | MLflow, local SQLite store |
| Serving | FastAPI and pydantic, JSON logs |
| Packaging | Docker, docker compose |
| CI | GitHub Actions: ruff, mypy, pytest, sample training run, container smoke test |

## Results

All numbers below come from `uv run dvc repro` followed by `uv run ride-demand summary`
on the full dataset. Training is deterministic (fixed seed, no early stopping), and two
separate runs on the same machine gave identical figures.

**Forecast accuracy on the time-based holdout** (2012-10-01 to 2012-12-31, 2,101 hours,
never seen during training or model selection):

| model | RMSE | MAE |
|---|---|---|
| seasonal naive (same hour last week) | 114.77 | 69.47 |
| gradient boosting | 70.64 | 45.27 |
| improvement vs baseline | 38.5% | 34.8% |

On the validation window used to pick hyperparameters (2012-07-01 to 2012-09-30), the
model scored RMSE 76.76 against the baseline's 97.89 (`reports/train.json`).

**Drift between summer and winter** (reference 2011-06-01 to 2011-08-31, current
2011-12-01 to 2012-02-29; a feature counts as drifted at PSI ≥ 0.2):

| feature | PSI | KS | ref mean | cur mean | status |
|---|---|---|---|---|---|
| temp | 8.707 | 0.985 | 0.720 | 0.305 | drift |
| atemp | 8.685 | 0.985 | 0.672 | 0.307 | drift |
| hum | 0.044 | 0.090 | 0.603 | 0.604 | ok |
| windspeed | 0.041 | 0.075 | 0.180 | 0.196 | ok |
| weathersit | 0.101 | 0.139 | 1.256 | 1.441 | ok |
| hour | 0.001 | 0.008 | 11.505 | 11.602 | ok |
| cnt_lag_24h | 0.224 | 0.193 | 191.896 | 133.868 | drift |
| cnt_lag_168h | 0.250 | 0.209 | 193.299 | 131.104 | drift |
| cnt | 0.236 | 0.198 | 192.483 | 133.123 | drift |

Temperature barely overlaps between the two seasons, so its PSI is very large; demand
drops by about a third. `hour` is a control: it should not drift and does not. Five
features cross the threshold, so the report sets `retrain_triggered`.

`ride-demand monitor --retrain` on this data retrained the model and the gate kept the
existing one: the retrained candidate scored the same RMSE (70.64) as production, short
of the required 2% improvement. With unchanged data and a fixed seed that is the right
outcome. Retraining pays off when new labelled data arrives, and the gate is what stops
a retrain from swapping in a model that is no better.

The committed `reports/` folder holds the JSON behind these tables and the HTML drift
report (`reports/drift.html`, with a histogram per feature).

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), and Docker for the container. Python 3.12
is installed by uv if missing.

```bash
git clone https://github.com/ALikesToCode/ride-demand-mlops.git
cd ride-demand-mlops
uv sync                       # creates .venv from uv.lock
uv run dvc repro              # download, validate, features, train, evaluate, promote, drift
uv run ride-demand summary    # the tables above
uv run dvc push               # optional: store data and models in the local DVC remote
```

`dvc repro` downloads about 280 kB from the UCI repository and finished in under a minute
on the development machine. A second `dvc repro` does nothing until data, code or
parameters change; `uv run dvc metrics show` lists every metric and
`uv run dvc params diff` shows parameter changes against the last commit.

Without DVC, `uv run ride-demand pipeline` runs the same stages in one process.

### Serve the model

```bash
uv run ride-demand serve --port 8000          # local, reads models/production
# or in Docker, with models/ mounted read-only:
docker compose up --build
```

```bash
uv run ride-demand sample-requests --rows 3 --format json --output requests.json
curl -s localhost:8000/ready
curl -s -X POST localhost:8000/v1/predict -H 'content-type: application/json' -d @requests.json
```

```json
{"model_version":"20261208T035821Z-932ebef0","predictions":[{"timestamp":"2012-12-31T21:00:00","predicted_count":57.55}, ...]}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness. 200 whenever the process is up, with or without a model. |
| `GET /ready` | Readiness. 200 with the model version once a model is loaded and warmed up, 503 before. |
| `POST /v1/predict` | Body `{"instances": [...]}`, up to `RIDE_MAX_BATCH_SIZE` hours per call. |
| `GET /v1/model` | Version, training window, hyperparameters, feature list, checksum. |
| `GET /docs` | OpenAPI UI with a request example. |

Every response carries `X-Model-Version` and `X-Request-ID` headers, and prediction
responses also include `model_version` in the body. Each request is logged as one JSON
line with method, path, status, duration and model version.

An instance is one hour: `timestamp` (start of the hour, local time, no offset),
`holiday`, `weathersit` (1–4), `temp`, `atemp`, `hum`, `windspeed` (0–1, scaled as in the
source data), and `cnt_lag_24h` / `cnt_lag_168h` (rentals in the same hour one day and
one week earlier). Unknown fields, out-of-range values and timestamps that are not on the
hour are rejected with 422.

When the gate promotes a new model, the running service picks it up on the next request;
if the new bundle fails to load, it keeps serving the previous one and logs the error.

### Batch scoring

```bash
uv run ride-demand predict-batch --input requests.csv --output predictions.csv
```

The input has the same columns as an API instance; extra columns pass through. Invalid
rows are reported by line number and nothing is written. Each output row gets
`predicted_count` and `model_version`. The same command runs inside the service image
(as your user, so it can write to the mounted folder):

```bash
docker compose run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" api \
  ride-demand predict-batch --input /work/requests.csv --output /work/predictions.csv
```

## How the pipeline works

**Download** (`ride-demand download`). The archive URL and its SHA-256 are pinned in
`params.yaml`. The file is checked before anything is extracted; a mismatch stops the
run and leaves no partial file. Raw data is not in git. DVC tracks it as a stage output
and `dvc push` copies it, with the other outputs, to the local remote in `.dvcstore/`
(swap in S3, GCS or SSH with `dvc remote modify`).

**Validate** (`src/ride_demand/schema.py`). A strict pandera schema checks types and
ranges for every column, and rows against each other: `cnt` equals `casual + registered`,
month and weekday agree with the date, `workingday` follows from weekday and holiday, and
each (date, hour) appears once. All failures are collected and printed; the command exits
with status 2 so `dvc repro` stops.

**Features and split** (`features.py`, `split.py`). The model sees calendar fields, the
weather for the hour, and the counts from 24 and 168 hours earlier. Lags are joined on
timestamps, not row positions, because the source is missing 165 hours; rows whose lagged
hours are absent are dropped so the model and the baseline are always scored on the same
rows. `casual` and `registered` are never features: they add up to the target. The split
is by date: train up to 2012-06-30, validation 2012-07 to 2012-09, holdout 2012-10 to
2012-12. Tests check that:

- each part is strictly later than the one before (`test_split.py`);
- rewriting every count after a cut-off changes no feature before it (`test_features.py`);
- each lag equals the count exactly 24 or 168 hours earlier, and is missing across gaps;
- the serving path rebuilds exactly the stored training features (no training/serving skew);
- the final model's training window ends before the holdout starts (`test_training.py`).

**Train** (`train.py`). A small grid of gradient-boosting settings is scored on the
validation window; the best is refit on train plus validation and saved as a bundle
(`model.joblib` plus `metadata.json` with version, checksum, windows and scores). Each
configuration is a nested MLflow run with its parameters and metrics; the parent run
holds the chosen model, logged with MLflow's sklearn flavour. Browse runs with
`uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`. The store is a local
SQLite file, MLflow's current default; MLflow telemetry is switched off unless you set
`MLFLOW_DISABLE_TELEMETRY` yourself.

**Evaluate** (`evaluate.py`). Candidate and seasonal naive baseline are scored on the
holdout and written to `reports/metrics.json`.

**Promote** (`promote.py`). The gate re-scores the current production model on the same
holdout and promotes the candidate only if its RMSE is at least 10% lower than the
baseline's and at least 2% lower than production's (both in `params.yaml`). Every
decision, either way, is written to `reports/promotion.json`, appended to
`models/promotion_log.jsonl`, and tagged on the candidate's MLflow run. A promoted bundle
is copied to `models/registry/<version>/` and the `models/production` symlink is swapped
atomically, so earlier versions stay available for rollback.
`ride-demand promote --expect rejected` (or `promoted`) exits non-zero on any other
outcome, which is how CI asserts the gate's behaviour.

**Drift** (`drift.py`). For each monitored column, PSI is computed on bins cut at the
reference window's deciles (categories for `weathersit`), and the two-sample
Kolmogorov–Smirnov statistic and p-value come from SciPy. The JSON and HTML reports go to
`reports/`. `--fail-on-drift` exits with status 3 when retraining is triggered, for use
in a scheduled job; `ride-demand monitor --retrain` runs train, evaluate and promote when
it is. Retraining that way writes `models/candidate` outside DVC, so afterwards
`dvc status` reports it as changed; `uv run dvc checkout --force models/candidate`
restores the tracked one.

## Configuration

Pipeline settings live in `params.yaml`; DVC reruns only the stages whose parameters
changed. Runtime settings come from the environment or a `.env` file (copy
`.env.example`):

| Variable | Default | Used by |
|---|---|---|
| `RIDE_MODEL_DIR` | `models/production` | service and batch CLI |
| `RIDE_LOG_LEVEL` | `INFO` | all commands |
| `RIDE_MAX_BATCH_SIZE` | `1000` | service |
| `RIDE_PORT` | `8000` | docker compose host port |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlruns/mlflow.db` | train, evaluate, promote |

The project needs no secrets.

## CI

`.github/workflows/ci.yml` runs three jobs on every push and pull request:

1. `ruff check`, `ruff format --check` and `mypy` (all of `src/` and `tests/`).
2. The test suite on a seeded synthetic dataset, so it needs no network.
3. A sample run (`params.ci.yaml`: January to September 2011, one hyperparameter
   setting): download with checksum, validate, train, evaluate, then assert that the first
   model passes the gate and that re-gating the same model is rejected. It then builds
   the Docker image and runs `scripts/smoke_container.sh`, which checks `/health`,
   `/ready`, one prediction and Docker's own health status. The sample metrics are
   written to the job summary.

## Development

```bash
uv run pytest                 # tests
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

```
src/ride_demand/
  data.py         pinned, checksum-verified download
  schema.py       pandera schema for the raw file
  features.py     lag and calendar features; shared by training and serving
  split.py        time-based split with leakage checks
  train.py        grid search, refit, MLflow logging
  evaluate.py     holdout scores for model and baseline
  promote.py      promotion gate and decision record
  model_store.py  model bundles, local registry, atomic promotion
  drift.py        PSI, KS, JSON and HTML reports
  service/app.py  FastAPI app
  batch.py        CSV scoring
  cli.py          the ride-demand command
dvc.yaml, params.yaml, params.ci.yaml, Dockerfile, docker-compose.yml
```

## Limitations

- The weather for the forecast hour is taken from the data, as if it were known. A real
  service would feed it from a weather forecast, and accuracy would be lower.
- Model bundles are joblib pickles, which can run code when loaded. The loader checks
  each file against the checksum in its metadata, but only load bundles this pipeline
  wrote. The service image pins the same library versions as training through `uv.lock`.
- The registry is a directory on one machine. It shows the promotion flow; it is not a
  shared model registry.
- No Kubernetes manifests are included, and nothing here has been deployed beyond local
  Docker.

## Data

UCI Machine Learning Repository, [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
(DOI [10.24432/C5W894](https://doi.org/10.24432/C5W894)), by Hadi Fanaee-T, licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It holds hourly rental
counts from the Capital Bikeshare system in Washington, D.C. for 2011 and 2012, with
weather and calendar fields. The data was described in: Fanaee-T, H. and Gama, J. (2013),
"Event labeling combining ensemble detectors and background knowledge", *Progress in
Artificial Intelligence*, doi:10.1007/s13748-013-0040-3. The data is downloaded at run
time and not redistributed here.

## Licence

MIT, see [LICENSE](LICENSE).
