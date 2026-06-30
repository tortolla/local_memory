from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)


class TextResponse(BaseModel):
    ok: bool = True
    result: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=20000)
    top_k: int = Field(default=20, ge=1, le=60)
    search_mode: Literal["hybrid", "weighted", "rrf"] = "hybrid"


class SearchItem(BaseModel):
    rank: int
    doc_id: str
    title: Optional[str] = None
    category: Optional[str] = None
    chunk_id: str
    chunk_ix: int

    hybrid_score: Optional[float] = None
    bm25_score: Optional[float] = None
    frida_score: Optional[float] = None
    rrf_score: Optional[float] = None

    txt_path: Optional[str] = None
    meta_file: Optional[str] = None
    url: Optional[str] = None
    chunk_text: str
    method: Optional[str] = None

    dense_backend: Optional[str] = None
    collection: Optional[str] = None
    memory_layer: Optional[str] = None


class SearchResponse(BaseModel):
    ok: bool = True
    query: str
    top_k: int
    search_mode: str
    vector_backend: Optional[str] = None
    items: List[SearchItem]


class ExpandContextRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    chunk_ix: int = Field(..., ge=0)
    window_before: int = Field(default=2, ge=0, le=10)
    window_after: int = Field(default=2, ge=0, le=10)


class ContextItem(BaseModel):
    chunk_ix: int
    chunk_id: str
    chunk_text: str


class ExpandContextResponse(BaseModel):
    ok: bool = True
    doc_id: str
    center_chunk_ix: int
    window_before: int
    window_after: int
    items: List[ContextItem]
    merged_text: str


class AnswerRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=20000)
    top_k: int = Field(default=8, ge=1, le=30)
    search_mode: Literal["hybrid", "weighted", "rrf"] = "weighted"
    model: Optional[str] = Field(default=None, max_length=300)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_completion_tokens: int = Field(default=1200, ge=64, le=16000)
    max_context_chars: int = Field(default=30000, ge=1000, le=120000)


class AnswerSource(BaseModel):
    citation: int
    doc_id: str
    chunk_id: str
    chunk_ix: int
    title: Optional[str] = None
    category: Optional[str] = None
    score: Optional[float] = None
    url: Optional[str] = None


class AnswerResponse(BaseModel):
    ok: bool = True
    query: str
    answer: str
    model: str
    response_id: Optional[str] = None
    usage: Optional[dict] = None
    sources: List[AnswerSource]


class MemoryWriteRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5_000_000)
    source_id: Optional[str] = Field(default=None, max_length=300)
    title: Optional[str] = Field(default=None, max_length=1000)
    category: Optional[str] = Field(default=None, max_length=200)
    source_group: Optional[str] = Field(default=None, max_length=200)
    url: Optional[str] = Field(default=None, max_length=4000)
    mode: Literal["append", "upsert"] = "append"


class MemoryWriteResponse(BaseModel):
    ok: bool = True
    mode: str
    source_id: str
    doc_id: str
    chunks_added: int
    chunks_removed: int


class MemoryDeleteResponse(BaseModel):
    ok: bool = True
    source_id: str
    chunks_removed: int


class MemorySourceItem(BaseModel):
    source_id: str
    doc_id: str
    title: str
    category: str
    source_group: str
    url: Optional[str] = None
    created_at: str
    updated_at: str
    chunks: int


class MemoryListResponse(BaseModel):
    ok: bool = True
    items: List[MemorySourceItem]
