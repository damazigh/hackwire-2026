OLLAMA_EMBED_MODEL ?= bge-m3
OLLAMA_LLM_MODEL   ?= qwen3:4b

.PHONY: setup up down logs models reranker status

## One-time: install Ollama natively and pull the models
setup:
	brew list ollama >/dev/null 2>&1 || brew install ollama
	brew services start ollama
	@sleep 3
	ollama pull $(OLLAMA_EMBED_MODEL)
	ollama pull $(OLLAMA_LLM_MODEL)

## Start docling-serve
up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f docling

models:
	ollama list

## Start the native reranker (Qwen3-Reranker-0.6B, uses the Apple GPU via MPS)
reranker:
	cd reranker && uv run uvicorn app:app --host 0.0.0.0 --port 5002

## Quick health check of all services
status:
	@curl -fsS http://localhost:11434/api/version && echo " <- ollama ok" || echo "ollama DOWN"
	@curl -fsS http://localhost:5001/health && echo " <- docling ok" || echo "docling DOWN"
	@curl -fsS http://localhost:5002/health && echo " <- reranker ok" || echo "reranker DOWN"
