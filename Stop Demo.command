#!/bin/bash
# Stops the web server and the Neo4j / Redis containers. Data (graph, cache, indexes) is kept.
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"
PIDS=$(lsof -ti :8000 2>/dev/null)
[ -n "$PIDS" ] && kill $PIDS && echo "  ✓ web server stopped"
docker compose --env-file .env stop >/dev/null 2>&1 && echo "  ✓ Neo4j + Redis stopped (data kept)"
echo; echo "  Done. Double-click 'Start Demo.command' to start again."
sleep 3
