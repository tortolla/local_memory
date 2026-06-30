from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymilvus import Collection, connections, utility

from app.live_memory import LiveMemoryStore
from app.live_memory_vectors import search_live_dense
from app.retrieval.config import (
    BM25_PATH,
    CHUNKS_PATH,
    FRIDA_MODEL_PATH,
    MILVUS_COLLECTION,
    MILVUS_HOST,
    MILVUS_PORT,
    DEFAULT_BM25_WEIGHT,
    DEFAULT_FRIDA_WEIGHT,
    DEFAULT_CANDIDATE_K,
)
from app.retrieval.dense_milvus import get_frida_model
from app.retrieval.utils import tokenize_bm25


_CHUNKS_DF: pd.DataFrame | None = None
_BM25_PAYLOAD: dict[str, Any] | None = None
_CONNECTED = False
_COLLECTIONS: dict[str, Collection] = {}


def _load_model():
    return get_frida_model(FRIDA_MODEL_PATH)


def _load_chunks() -> pd.DataFrame:
    global _CHUNKS_DF
    if _CHUNKS_DF is not None:
        return _CHUNKS_DF

    path = Path(CHUNKS_PATH)
    if not path.exists():
        raise FileNotFoundError(f"chunks.parquet not found: {path}")

    df = pd.read_parquet(path)
    df["chunk_id"] = df["chunk_id"].astype(str)
    df["doc_id"] = df["doc_id"].astype(str)

    _CHUNKS_DF = df
    return _CHUNKS_DF


def _load_bm25() -> dict[str, Any]:
    global _BM25_PAYLOAD
    if _BM25_PAYLOAD is not None:
        return _BM25_PAYLOAD

    path = Path(BM25_PATH)
    if not path.exists():
        raise FileNotFoundError(f"bm25.pkl not found: {path}")

    with open(path, "rb") as f:
        payload = pickle.load(f)

    if not isinstance(payload, dict) or "bm25" not in payload:
        raise ValueError("Invalid BM25 payload: expected dict with key 'bm25'")

    _BM25_PAYLOAD = payload
    return _BM25_PAYLOAD


def _encode_query(query: str) -> list[float]:
    model = _load_model()
    emb = model.encode(
        [query],
        prompt_name="search_query",
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    return emb.astype("float32").tolist()


def _connect(host: str, port: str | int) -> None:
    global _CONNECTED
    if _CONNECTED:
        return
    connections.connect(alias="default", host=host, port=str(port))
    _CONNECTED = True


def _get_collection(collection_name: str, host: str, port: str | int) -> Collection:
    _connect(host, port)

    if not utility.has_collection(collection_name):
        raise RuntimeError(f"Milvus collection not found: {collection_name}")

    if collection_name in _COLLECTIONS:
        return _COLLECTIONS[collection_name]

    c = Collection(collection_name)
    c.load()
    _COLLECTIONS[collection_name] = c
    return c


def _minmax(x: np.ndarray) -> np.ndarray:
    x = x.astype("float64", copy=False)
    if len(x) == 0:
        return x
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-12:
        return np.ones_like(x, dtype="float64")
    return (x - mn) / (mx - mn)


def _bm25_candidates(query: str, candidate_k: int) -> pd.DataFrame:
    chunks = _load_chunks()
    payload = _load_bm25()
    bm25 = payload["bm25"]

    tokens = tokenize_bm25(query)
    scores = np.asarray(bm25.get_scores(tokens), dtype="float64")

    if len(scores) != len(chunks):
        raise ValueError(f"BM25 scores length != chunks rows: {len(scores)} != {len(chunks)}")

    k = min(candidate_k, len(scores))
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]

    out = chunks.iloc[idx].copy()
    out["bm25_score_raw"] = scores[idx]
    out["bm25_score"] = _minmax(out["bm25_score_raw"].to_numpy())
    return out


def _milvus_candidates(
    query_vector: list[float],
    candidate_k: int,
    collection_name: str,
    host: str,
    port: str | int,
) -> pd.DataFrame:
    c = _get_collection(collection_name, host, port)

    res = c.search(
        data=[query_vector],
        anns_field="embedding",
        param={"metric_type": "IP", "params": {"ef": max(128, int(candidate_k))}},
        limit=candidate_k,
        output_fields=["chunk_id", "doc_id", "category", "source_group", "title", "chunk_ix"],
    )

    rows = []
    for hit in res[0]:
        e = hit.entity
        rows.append(
            {
                "chunk_id": str(e.get("chunk_id")),
                "doc_id": str(e.get("doc_id")),
                "category": e.get("category"),
                "source_group": e.get("source_group"),
                "title": e.get("title"),
                "chunk_ix": int(e.get("chunk_ix")),
                "frida_score_raw": float(hit.score),
                "dense_backend": "milvus",
                "collection": collection_name,
            }
        )

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df

    df["frida_score"] = _minmax(df["frida_score_raw"].to_numpy())
    return df


def _combined_lexical_candidates(query: str, candidate_k: int) -> pd.DataFrame:
    static_df = _bm25_candidates(query, candidate_k=candidate_k)
    live_df = LiveMemoryStore().lexical_search(query, limit=candidate_k)
    frames = [frame for frame in (static_df, live_df) if not frame.empty]
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.sort_values("bm25_score", ascending=False)
    return combined.drop_duplicates("chunk_id", keep="first").reset_index(drop=True)


def _combined_dense_candidates(
    query: str,
    candidate_k: int,
    collection_name: str,
    host: str,
    port: str | int,
) -> pd.DataFrame:
    query_vector = _encode_query(query)
    static_df = _milvus_candidates(
        query_vector=query_vector,
        candidate_k=candidate_k,
        collection_name=collection_name,
        host=host,
        port=port,
    )
    live_df = search_live_dense(
        query_vector,
        limit=candidate_k,
        host=host,
        port=port,
    )
    frames = [frame for frame in (static_df, live_df) if not frame.empty]
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.sort_values("frida_score_raw", ascending=False)
    combined = combined.drop_duplicates("chunk_id", keep="first").reset_index(drop=True)
    combined["frida_score"] = _minmax(combined["frida_score_raw"].to_numpy())
    return combined


def _candidate_metadata(chunks: pd.DataFrame, chunk_ids: list[str]) -> pd.DataFrame:
    static = chunks[chunks["chunk_id"].astype(str).isin(chunk_ids)].copy()
    live = LiveMemoryStore().chunks_by_ids(chunk_ids)
    frames = [frame for frame in (static, live) if not frame.empty]
    if not frames:
        return pd.DataFrame()
    metadata = pd.concat(frames, ignore_index=True, sort=False)
    metadata["chunk_id"] = metadata["chunk_id"].astype(str)
    return metadata.drop_duplicates("chunk_id", keep="last")


def search_bm25_milvus_weighted(
    query: str,
    top_k: int = 5,
    bm25_weight: float = DEFAULT_BM25_WEIGHT,
    frida_weight: float = DEFAULT_FRIDA_WEIGHT,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    collection_name: str = MILVUS_COLLECTION,
    host: str = MILVUS_HOST,
    port: str | int = MILVUS_PORT,
) -> pd.DataFrame:
    query = query.strip()
    if not query:
        raise ValueError("Empty query")

    chunks = _load_chunks()

    bm25_df = _combined_lexical_candidates(query, candidate_k=candidate_k)
    dense_df = _combined_dense_candidates(
        query=query,
        candidate_k=candidate_k,
        collection_name=collection_name,
        host=host,
        port=port,
    )

    lexical_scores = (
        bm25_df[["chunk_id", "bm25_score", "bm25_score_raw"]].copy()
        if not bm25_df.empty
        else pd.DataFrame(columns=["chunk_id", "bm25_score", "bm25_score_raw"])
    )
    dense_columns = [
        "chunk_id", "frida_score", "frida_score_raw", "dense_backend", "collection"
    ]
    dense_scores = (
        dense_df[dense_columns].copy()
        if not dense_df.empty
        else pd.DataFrame(columns=dense_columns)
    )
    candidate_ids = list(dict.fromkeys(
        lexical_scores["chunk_id"].astype(str).tolist()
        + dense_scores["chunk_id"].astype(str).tolist()
    ))
    merged = pd.DataFrame({"chunk_id": candidate_ids})
    merged = pd.merge(merged, lexical_scores, on="chunk_id", how="left")
    merged = pd.merge(merged, dense_scores, on="chunk_id", how="left")

    merged["bm25_score"] = merged["bm25_score"].fillna(0.0)
    merged["frida_score"] = merged["frida_score"].fillna(0.0)
    merged["bm25_score_raw"] = merged["bm25_score_raw"].fillna(0.0)
    merged["frida_score_raw"] = merged["frida_score_raw"].fillna(0.0)

    merged["hybrid_score"] = (
        float(bm25_weight) * merged["bm25_score"]
        + float(frida_weight) * merged["frida_score"]
    )
    metadata = _candidate_metadata(chunks, candidate_ids)
    if not metadata.empty:
        merged = pd.merge(merged, metadata, on="chunk_id", how="left")
    merged = merged[
        merged.get("chunk_text", pd.Series(index=merged.index, dtype=object)).notna()
    ]
    merged = merged.sort_values("hybrid_score", ascending=False).head(top_k).copy()

    merged["method"] = "bm25_frida_live_weighted"
    merged["dense_backend"] = merged["dense_backend"].fillna("milvus")
    merged["collection"] = merged["collection"].fillna(collection_name)

    return merged.reset_index(drop=True)
