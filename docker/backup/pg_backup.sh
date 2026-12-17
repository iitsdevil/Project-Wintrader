#!/bin/sh
# Nightly backup of the model registry: the MLflow database (pg_dump, custom format)
# and the model files. Runs once at start and then every 24 hours; keeps the newest
# $KEEP of each. Environment: PGHOST, PGUSER, PGPASSWORD, KEEP.
set -eu
KEEP="${KEEP:-14}"
OUT=/backups

backup_once() {
    stamp=$(date -u +%Y%m%dT%H%M%SZ)
    pg_dump --format=custom --dbname=mlflow --file="$OUT/mlflow-$stamp.dump.partial"
    mv "$OUT/mlflow-$stamp.dump.partial" "$OUT/mlflow-$stamp.dump"
    tar -czf "$OUT/mlartifacts-$stamp.tar.gz.partial" -C /mlartifacts .
    mv "$OUT/mlartifacts-$stamp.tar.gz.partial" "$OUT/mlartifacts-$stamp.tar.gz"
    for pattern in "mlflow-*.dump" "mlartifacts-*.tar.gz"; do
        # shellcheck disable=SC2012,SC2086
        ls -1t $OUT/$pattern 2>/dev/null | tail -n +"$((KEEP + 1))" | xargs -r rm -f
    done
    echo "$(date -u +%FT%TZ) registry backup written: $stamp"
}

while true; do
    backup_once || echo "$(date -u +%FT%TZ) REGISTRY BACKUP FAILED" >&2
    sleep 86400
done
