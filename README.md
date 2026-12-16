# Hackwire 2026

Local model stack for the vector document-search hackathon feature.

| Service | Where | Port | Purpose |
|---|---|---|---|
| Ollama | native (Metal GPU) | 11434 | `bge-m3` embeddings, `qwen3:4b` rerank + answer |
| docling-serve | Docker (CPU) | 5001 | PDF -> text/hierarchy -> chunks (OCR included) |
| reranker | native (`uv`, Apple GPU via MPS) | 5002 | `Qwen3-Reranker-0.6B` relevance scores |
| LocalStack (shared) | Docker, owned by the rails stack | 4566 | S3 + SQS, shared with the monolith (not in this compose) |

## Quick start
```shell
make setup   # once: brew install ollama, start it, pull bge-m3 + qwen3:4b
make up      # docling-serve (first run pulls a multi-GB image)
make status  # health check both
```

## Reranker
Small FastAPI app (`reranker/`) serving `Qwen/Qwen3-Reranker-0.6B`, replacing the LLM-prompted
rerank. It runs natively with [`uv`](https://docs.astral.sh/uv/) because Docker on macOS can't use
the Apple GPU. The first run downloads ~1.2 GB from Hugging Face into the default HF cache.

```shell
make reranker   # serves on :5002 (device: mps > cuda > cpu)
curl -s localhost:5002/rerank -H 'content-type: application/json' -d '{
  "query": "What steel grade is required for connection plates?",
  "documents": ["All plate connections will be grade S275 unless noted", "Delivery by 15m reach HIAB"]
}'
# -> {"model":"Qwen/Qwen3-Reranker-0.6B","scores":[0.93,0.01]}   (scores in input order, 0..1)
```
`instruction` (optional) overrides the default judging instruction; `documents` takes 1-100 items.
Env: `RERANKER_MODEL`, `RERANKER_MAX_LENGTH` (2048), `RERANKER_BATCH_SIZE` (8).

## Docling: produce the chunk file for ingestion
UI/Swagger: http://localhost:5001/ui

```shell
curl -X POST http://localhost:5001/v1/chunk/hybrid/file \
  -F "files=@some.pdf" -o chunks.json
aws --endpoint-url http://localhost:4566 s3 cp chunks.json s3://<bucket>/vector/<key>.json
```
Endpoint paths vary by docling-serve version, so check `/docs` if that 404s. The vector
service expects `{"chunks":[{"text","headings","page_numbers"}]}` (or a bare array).

## Ingest
Send an SQS message to the batch queue:
```json
{ "request_id": "demo-1", "behavior": "latest", "action": "ingest_document",
  "project_id": "<uuid>", "folder_id": "<uuid|null>",
  "origin_type": "attachment", "origin_id": "<uuid>",
  "s3_url": "s3://<bucket>/<key>.json" }
```
Config: copy `.env.example` values into `fieldwire_vector/.env.local`.

## Search
Same service, API profile (`make run_api serve` in fieldwire_vector):
```shell
curl -X POST "http://localhost:<api-port>/search/project/<project_id>/documents?role=member&query=what%20are%20the%20fall%20protection%20requirements"
```
Returns `{ "answer": "... [1][2]", "sources": [{ number, heading_path, page_start, page_end, similarity, rerank_score, text, ... }] }`.
Flow: bge-m3 query embedding -> pgvector top 30 (role/folder filtered in SQL) -> qwen3:4b rerank
(one call, JSON scores) -> top 6 expanded to parent sections -> qwen3:4b answer with citations.
