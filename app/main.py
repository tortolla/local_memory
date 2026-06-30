import os

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app.auth import verify_api_key, verify_ingest_key, verify_result_key
from app.models import (
    ExpandContextRequest,
    ExpandContextResponse,
    AnswerRequest,
    AnswerResponse,
    SearchRequest,
    SearchResponse,
    TextRequest,
    TextResponse,
    MemoryWriteRequest,
    MemoryWriteResponse,
    MemoryDeleteResponse,
    MemoryListResponse,
)
from app.live_memory import LiveMemoryStore
from app.processor import (
    process_answer,
    process_expand_context,
    process_memory_delete,
    process_memory_list,
    process_memory_write,
    process_search,
    process_text,
)

load_dotenv()

app = FastAPI(title="RAG Memory Service", version="0.3.0")


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "rag_memory_service",
        "bundle_id": os.getenv("BUNDLE_ID"),
        "vector_backend": os.getenv("VECTOR_BACKEND", "numpy"),
        "collection": os.getenv("MILVUS_COLLECTION"),
        "live_collection": os.getenv("LIVE_MILVUS_COLLECTION", "live_memory"),
        "llm_configured": bool(os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")),
        "llm_model": os.getenv("LLM_MODEL"),
        "live_memory": LiveMemoryStore().stats(),
    }


# legacy endpoints
@app.post("/ingest", response_model=TextResponse, dependencies=[Depends(verify_ingest_key)])
def ingest_text(payload: TextRequest):
    result = process_text(payload.text)
    return TextResponse(result=result)


@app.post("/result", response_model=TextResponse, dependencies=[Depends(verify_result_key)])
def result_text(payload: TextRequest):
    result = process_text(payload.text)
    return TextResponse(result=result)


# new structured endpoints for Dify tools
@app.post(
    "/search_base_articles",
    response_model=SearchResponse,
    dependencies=[Depends(verify_api_key)],
)
def search_base_articles(payload: SearchRequest):
    return process_search(
        query=payload.query,
        top_k=payload.top_k,
        search_mode=payload.search_mode,
    )


@app.post(
    "/expand_context_chunks",
    response_model=ExpandContextResponse,
    dependencies=[Depends(verify_api_key)],
)
def expand_context_chunks(payload: ExpandContextRequest):
    return process_expand_context(
        doc_id=payload.doc_id,
        chunk_ix=payload.chunk_ix,
        window_before=payload.window_before,
        window_after=payload.window_after,
    )


@app.post(
    "/answer",
    response_model=AnswerResponse,
    dependencies=[Depends(verify_api_key)],
)
def answer(payload: AnswerRequest):
    return process_answer(
        query=payload.query,
        top_k=payload.top_k,
        search_mode=payload.search_mode,
        model=payload.model,
        temperature=payload.temperature,
        max_completion_tokens=payload.max_completion_tokens,
        max_context_chars=payload.max_context_chars,
    )


@app.post(
    "/memory/items",
    response_model=MemoryWriteResponse,
    dependencies=[Depends(verify_ingest_key)],
)
def write_memory(payload: MemoryWriteRequest):
    return process_memory_write(
        text=payload.text,
        source_id=payload.source_id,
        title=payload.title,
        category=payload.category,
        source_group=payload.source_group,
        url=payload.url,
        mode=payload.mode,
    )


@app.get(
    "/memory/items",
    response_model=MemoryListResponse,
    dependencies=[Depends(verify_api_key)],
)
def list_memory(limit: int = 100, offset: int = 0):
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    return process_memory_list(limit=limit, offset=offset)


@app.delete(
    "/memory/items/{source_id:path}",
    response_model=MemoryDeleteResponse,
    dependencies=[Depends(verify_ingest_key)],
)
def delete_memory(source_id: str):
    return process_memory_delete(source_id)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(
        status_code=400,
        content={
            "ok": False,
            "error": "bad_request",
            "detail": str(exc),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "ok": False,
            "error": "internal_server_error",
            "detail": str(exc),
        },
    )
