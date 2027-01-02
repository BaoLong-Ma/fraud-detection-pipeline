#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

docker exec -it fraud-postgres psql -U "${POSTGRES_USER:-mlops}" -d "${POSTGRES_DB:-postgres}" -c "SELECT transaction_id, fraud_proba, is_fraud, timestamp FROM prediction_log ORDER BY timestamp DESC LIMIT 10;"
