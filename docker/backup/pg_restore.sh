#!/bin/sh
# Restore the model registry from a backup made by pg_backup.sh.
#
#   docker compose stop api scheduler dashboard mlflow
#   docker compose run --rm --entrypoint /scripts/pg_restore.sh backup <stamp>
#   docker compose up -d
#
# <stamp> is the timestamp in the file names, e.g. 20261201T023000Z. Without it the
# newest backup is used. The current registry contents are REPLACED.
set -eu
OUT=/backups
stamp="${1:-}"
if [ -z "$stamp" ]; then
    newest=$(ls -1t $OUT/mlflow-*.dump 2>/dev/null | head -n 1)
    [ -n "$newest" ] || { echo "no mlflow-*.dump in $OUT" >&2; exit 1; }
    stamp=$(basename "$newest" .dump | sed 's/^mlflow-//')
fi
dump="$OUT/mlflow-$stamp.dump"
files="$OUT/mlartifacts-$stamp.tar.gz"
[ -f "$dump" ] && [ -f "$files" ] || { echo "backup $stamp is incomplete" >&2; exit 1; }

echo "restoring registry database from $dump"
pg_restore --clean --if-exists --no-owner --dbname=mlflow "$dump"
echo "restoring model files from $files"
find /mlartifacts -mindepth 1 -delete
tar -xzf "$files" -C /mlartifacts
echo "done: $stamp"
