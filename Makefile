PY := .venv/bin/python

.PHONY: setup up neo4j-setup data ingest graph api demo warm screenshots guide-pdf test test-fast eval eval-llm down clean

setup:            ## create venv + install deps
	python3.12 -m venv .venv && $(PY) -m pip install -q --upgrade pip && $(PY) -m pip install -q -r requirements.txt

up:               ## start Neo4j Enterprise (eval licence) + Redis
	docker compose --env-file .env up -d

neo4j-setup:      ## roles/users (rag_reader read-only, rag_writer publisher), constraints, testdb
	$(PY) -m scripts.setup_neo4j

data:             ## generate the synthetic sample corpus (PDFs, images, narrated video)
	$(PY) -m scripts.make_sample_data

ingest:           ## wipe + ingest data/samples (vectors, CLIP, Whisper, LLM graph)
	$(PY) -m scripts.ingest --reset --glossary data/samples/glossary.txt data/samples

graph:            ## re-run LLM graph extraction over indexed chunks
	$(PY) -m scripts.ingest --rebuild-graph

api:              ## serve on http://localhost:8000 (docs at /docs)
	$(PY) -m uvicorn mmrag.api.main:app --port 8000

demo:             ## one-click demo (same as double-clicking "Start Demo.command")
	./Start\ Demo.command

warm:             ## cache answers for the UI's sample questions (server must be running)
	$(PY) -m scripts.warm_cache

screenshots:      ## re-capture docs/screenshots with Playwright + local Chrome (server must be running)
	$(PY) -m scripts.capture_screenshots

guide-pdf:        ## DEMO_GUIDE.md -> DEMO_GUIDE.pdf
	$(PY) -m scripts.build_guide_pdf

test:             ## full test-suite (needs `make up neo4j-setup data`)
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -m "not slow"

eval:             ## retrieval ablation, CLIP, guard matrix, extraction (few/no LLM calls)
	$(PY) -m eval.run_eval --retrieval --visual --guard --extraction

eval-llm:         ## red team, graph value, answers, cache (uses the LLM; ~110 calls)
	$(PY) -m eval.run_eval --merge --redteam --graph-value --answers --cache

down:
	docker compose down
