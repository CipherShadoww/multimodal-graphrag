#!/bin/bash
# ---------------------------------------------------------------------------------------------
#  Multimodal GraphRAG: one-click demo launcher (macOS). Double-click this file in Finder.
#
#  1. starts Docker Desktop if needed, then Neo4j + Redis (docker compose)
#  2. first run only: Python venv + deps, Neo4j users/roles, sample data, ingestion
#  3. starts the API + web UI on http://localhost:8000 and opens it in your browser
#  4. warms the answer cache for the sample questions (no LLM calls if already cached)
#
#  Keep this window open while presenting. Ctrl+C (or close the window) stops the web server.
#  "Stop Demo.command" also stops the Neo4j / Redis containers.
# ---------------------------------------------------------------------------------------------
set -u
cd "$(dirname "$0")" || exit 1
PORT=8000
URL="http://localhost:$PORT"
PY=".venv/bin/python"
export PATH="/opt/homebrew/bin:/usr/local/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"

bold() { printf "\n\033[1m%s\033[0m\n" "$*"; }
ok()   { printf "  \033[32m✓\033[0m %s\n" "$*"; }
info() { printf "  \033[36m…\033[0m %s\n" "$*"; }
warn() { printf "  \033[33m!\033[0m %s\n" "$*"; }
die()  { printf "\n  \033[31m✗ %s\033[0m\n\n" "$*"; read -r -n1 -p "Press any key to close this window…"; exit 1; }

clear
printf "\033[1;35m  Multimodal GraphRAG Assistant: demo launcher\033[0m\n"

# --- 0. already running? just open it -------------------------------------------------------
if curl -sf "$URL/health" >/dev/null 2>&1; then
  ok "server is already running"
  [ -z "${NO_BROWSER:-}" ] && open "$URL"
  sleep 2; exit 0
fi

# --- 1. Docker ------------------------------------------------------------------------------
bold "1/5  Docker"
command -v docker >/dev/null 2>&1 || die "Docker is not installed. Install Docker Desktop first."
if ! docker info >/dev/null 2>&1; then
  info "starting Docker Desktop (can take ~30 s)…"
  open -a Docker
  for _ in $(seq 1 90); do docker info >/dev/null 2>&1 && break; sleep 2; done
  docker info >/dev/null 2>&1 || die "Docker did not start. Open Docker Desktop manually and retry."
fi
ok "Docker is running"

[ -f .env ] || die ".env is missing: copy .env.example to .env and fill in passwords + GEMINI_API_KEY"

# --- 2. Neo4j + Redis -----------------------------------------------------------------------
bold "2/5  Neo4j (knowledge graph) + Redis (cache)"
docker compose --env-file .env up -d >/dev/null 2>&1 || die "docker compose up failed (run it in a terminal to see why)"
info "waiting for Neo4j to become healthy…"
for _ in $(seq 1 90); do
  [ "$(docker inspect -f '{{.State.Health.Status}}' mmrag-neo4j 2>/dev/null)" = "healthy" ] && break
  sleep 2
done
[ "$(docker inspect -f '{{.State.Health.Status}}' mmrag-neo4j 2>/dev/null)" = "healthy" ] || die "Neo4j did not become healthy"
ok "mmrag-neo4j and mmrag-redis are up"

# --- 3. Python environment ------------------------------------------------------------------
bold "3/5  Python environment"
if [ ! -x "$PY" ]; then
  info "first run: creating .venv and installing dependencies (5-10 min)…"
  make setup || die "dependency install failed"
fi
ok "virtualenv ready"

# --- 4. data, users, index, graph -----------------------------------------------------------
bold "4/5  Data + indexes"
# rag_reader / rag_writer users exist? (retry: Bolt can lag the HTTP health check by a few seconds)
if ! "$PY" - <<'EOF' >/dev/null 2>&1
import time
from mmrag.graph.store import GraphStore
for _ in range(20):
    try:
        g = GraphStore(); g.reader.verify_connectivity(); g.writer.verify_connectivity(); break
    except Exception:
        time.sleep(1.5)
else:
    raise SystemExit(1)
EOF
then
  info "creating Neo4j roles/users (rag_reader read-only, rag_writer)…"
  make neo4j-setup >/dev/null || die "Neo4j setup failed"
fi
ok "Neo4j users: rag_reader (read-only) + rag_writer"

if [ ! -f data/samples/townhall.mp4 ]; then
  info "generating the sample corpus (PDFs, images, narrated video)…"
  make data || die "sample data generation failed"
fi
ok "sample corpus present (data/samples)"

if [ ! -f data/index/docs.json ]; then
  info "first run: ingesting the corpus (Whisper, CLIP, embeddings, Gemini graph extraction; ~3 min)…"
  make ingest || die "ingestion failed"
fi
ok "vector + CLIP indexes present (data/index)"

ENTITIES=$("$PY" -c "
from mmrag.graph.store import GraphStore
g = GraphStore()
print(g.reader.execute_query('MATCH (n:Entity) RETURN count(n) AS c', database_=g.db).records[0]['c'])" 2>/dev/null || echo 0)
if [ "${ENTITIES:-0}" = "0" ]; then
  warn "knowledge graph is empty: rebuilding it from the indexed chunks (uses Gemini)…"
  "$PY" -m scripts.ingest --rebuild-graph || warn "graph rebuild failed; the app still works without the graph path"
else
  ok "knowledge graph: $ENTITIES entities"
fi

# --- 5. server + browser --------------------------------------------------------------------
bold "5/5  Web app"
if lsof -ti :"$PORT" >/dev/null 2>&1; then
  die "port $PORT is used by another program (lsof -i :$PORT)"
fi
mkdir -p logs
(
  for _ in $(seq 1 120); do curl -sf "$URL/health" >/dev/null 2>&1 && break; sleep 1; done
  printf "\n  \033[32m✓ ready → %s\033[0m  (opening your browser)\n" "$URL"
  [ -z "${NO_BROWSER:-}" ] && open "$URL"
  printf "  \033[36m…\033[0m warming the answer cache for the sample questions:\n"
  "$PY" -m scripts.warm_cache 2>/dev/null || printf "  \033[33m!\033[0m some answers were not cached (Gemini quota/key?). Cached ones still work.\n"
  printf "\n  \033[1mDemo is live.\033[0m Keep this window open. Ctrl+C here stops the web server.\n\n"
) &
OPENER=$!
trap 'kill $OPENER 2>/dev/null; printf "\n  stopped. (Databases keep running: use Stop Demo.command to stop them)\n"; exit 0' INT TERM
# models are cached locally after the first run: don't depend on huggingface.co (interview Wi-Fi!)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
info "loading models (MiniLM, cross-encoder, CLIP) and starting the server (~15 s)…"
"$PY" -m uvicorn mmrag.api.main:app --port "$PORT" --log-level warning 2>&1 | tee logs/server.log \
  | grep --line-buffered -v -E "Loading weights|Could not reach the Hub|huggingface_hub|sentence_transformers|httpx|HF_TOKEN"
kill $OPENER 2>/dev/null
