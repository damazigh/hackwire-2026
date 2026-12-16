"""Local reranker: Qwen3-Reranker-0.6B behind a tiny FastAPI app.

Scoring follows the official Qwen3-Reranker recipe: the model is a causal LM and the
relevance score is P("yes") from the last-token logits.
"""

import os
import threading
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.getenv("RERANKER_MODEL", "Qwen/Qwen3-Reranker-0.6B")
MAX_LENGTH = int(os.getenv("RERANKER_MAX_LENGTH", "2048"))
BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "8"))

DEFAULT_INSTRUCTION = (
    "Given a question about a construction project document, "
    "judge whether the passage contains information that answers the question"
)
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

if torch.backends.mps.is_available():
    DEVICE, DTYPE = "mps", torch.float16
elif torch.cuda.is_available():
    DEVICE, DTYPE = "cuda", torch.float16
else:
    DEVICE, DTYPE = "cpu", torch.float32

# Filled in at startup by lifespan().
state = {}
# MPS is not safe for concurrent forward passes.
lock = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=DTYPE).to(DEVICE).eval()
    state.update(
        tokenizer=tokenizer,
        model=model,
        token_true=tokenizer.convert_tokens_to_ids("yes"),
        token_false=tokenizer.convert_tokens_to_ids("no"),
        prefix_ids=tokenizer.encode(PREFIX, add_special_tokens=False),
        suffix_ids=tokenizer.encode(SUFFIX, add_special_tokens=False),
    )
    yield
    state.clear()


app = FastAPI(lifespan=lifespan)


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(min_length=1, max_length=100)
    instruction: str | None = None


class RerankResponse(BaseModel):
    model: str
    scores: list[float]


def score_batch(query: str, documents: list[str], instruction: str) -> list[float]:
    tokenizer, model = state["tokenizer"], state["model"]
    prefix_ids, suffix_ids = state["prefix_ids"], state["suffix_ids"]
    max_pair_len = MAX_LENGTH - len(prefix_ids) - len(suffix_ids)

    texts = [f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}" for doc in documents]
    pair_ids = tokenizer(
        texts, add_special_tokens=False, truncation=True, max_length=max_pair_len
    )["input_ids"]
    inputs = [{"input_ids": prefix_ids + ids + suffix_ids} for ids in pair_ids]
    batch = tokenizer.pad(inputs, padding=True, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        logits = model(**batch).logits[:, -1, :]
    pair_logits = torch.stack([logits[:, state["token_false"]], logits[:, state["token_true"]]], dim=1)
    return torch.softmax(pair_logits.float(), dim=1)[:, 1].tolist()


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    instruction = req.instruction or DEFAULT_INSTRUCTION
    scores: list[float] = []
    with lock:
        for i in range(0, len(req.documents), BATCH_SIZE):
            scores += score_batch(req.query, req.documents[i : i + BATCH_SIZE], instruction)
    return RerankResponse(model=MODEL_NAME, scores=scores)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}
