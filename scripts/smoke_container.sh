#!/usr/bin/env bash
# Start the service image against a models directory, then check liveness, readiness,
# one prediction and Docker's own health status. Used by CI; runs the same locally.
#
#   scripts/smoke_container.sh [IMAGE] [MODELS_DIR] [REQUEST_JSON]
set -euo pipefail

image="${1:-ride-demand-api:local}"
models="$(realpath "${2:-models}")"
request="${3:-requests.json}"
port="${SMOKE_PORT:-18000}"
name="ride-demand-smoke-$$"
base="http://127.0.0.1:${port}"

docker run -d --rm --name "$name" -p "127.0.0.1:${port}:8000" \
  -v "${models}:/app/models:ro" "$image" >/dev/null
cleanup() {
  echo "--- container log (last 5 lines)"
  docker logs "$name" 2>&1 | tail -5
  docker stop "$name" >/dev/null 2>&1 || true
}
trap cleanup EXIT

for _ in $(seq 1 60); do
  curl -fsS "$base/health" >/dev/null 2>&1 && break
  sleep 1
done

echo "GET /health -> $(curl -fsS "$base/health")"
echo "GET /ready  -> $(curl -fsS "$base/ready")"
echo "POST /v1/predict -> $(curl -fsS -X POST -H 'content-type: application/json' \
  --data @"$request" "$base/v1/predict")"

status=starting
for _ in $(seq 1 60); do
  status="$(docker inspect -f '{{.State.Health.Status}}' "$name")"
  [ "$status" = healthy ] && break
  sleep 1
done
echo "docker health: $status"
[ "$status" = healthy ]
