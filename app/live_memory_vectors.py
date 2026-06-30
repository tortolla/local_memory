from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from app.retrieval.config import (
    FRIDA_MODEL_PATH,
    LIVE_MILVUS_COLLECTION,
    MILVUS_HOST,
    MILVUS_PORT,
)
from app.retrieval.dense_milvus import get_frida_model


def _connect(host: str, port: str | int) -> None:
    connections.connect(alias="default", host=host, port=str(port))


def _schema(dim: int) -> CollectionSchema:
    return CollectionSchema(
        fields=[
            FieldSchema(
                name="pk",
                dtype=DataType.INT64,
                is_primary=True,
                auto_id=True,
            ),
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="source_group", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=5000),
            FieldSchema(name="chunk_ix", dtype=DataType.INT64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        ],
        description="Online FRIDA memory chunks",
        enable_dynamic_field=False,
    )


def _get_or_create_collection(
    *,
    dim: int,
    collection_name: str,
    host: str,
    port: str | int,
) -> Collection:
    _connect(host, port)
    if utility.has_collection(collection_name):
        collection = Collection(collection_name)
        existing_dim = next(
            (
                field.params.get("dim")
                for field in collection.schema.fields
                if field.name == "embedding"
            ),
            None,
        )
        if int(existing_dim or 0) != int(dim):
            raise ValueError(
                f"live Milvus dimension mismatch: {existing_dim} != {dim}"
            )
        collection.load()
        return collection

    collection = Collection(name=collection_name, schema=_schema(dim))
    collection.create_index(
        field_name="embedding",
        index_params={
            "index_type": "HNSW",
            "metric_type": "IP",
            "params": {"M": 16, "efConstruction": 200},
        },
    )
    collection.load()
    return collection


def encode_live_chunks(
    chunks: list[dict[str, Any]],
    *,
    model_path: str | Path = FRIDA_MODEL_PATH,
) -> np.ndarray:
    if not chunks:
        return np.empty((0, 0), dtype="float32")
    model = get_frida_model(model_path)
    return model.encode(
        [str(chunk["chunk_text"]) for chunk in chunks],
        prompt_name="search_document",
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32", copy=False)


def delete_live_vectors(
    chunk_ids: list[str],
    *,
    collection_name: str = LIVE_MILVUS_COLLECTION,
    host: str = MILVUS_HOST,
    port: str | int = MILVUS_PORT,
) -> None:
    if not chunk_ids:
        return
    _connect(host, port)
    if not utility.has_collection(collection_name):
        return
    collection = Collection(collection_name)
    for start in range(0, len(chunk_ids), 200):
        batch = chunk_ids[start:start + 200]
        collection.delete(expr=f"chunk_id in {json.dumps(batch, ensure_ascii=False)}")
    collection.flush(timeout=120)


def insert_live_vectors(
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    *,
    collection_name: str = LIVE_MILVUS_COLLECTION,
    host: str = MILVUS_HOST,
    port: str | int = MILVUS_PORT,
) -> None:
    if not chunks:
        return
    if embeddings.ndim != 2 or len(chunks) != embeddings.shape[0]:
        raise ValueError("live chunks/embeddings shape mismatch")

    collection = _get_or_create_collection(
        dim=int(embeddings.shape[1]),
        collection_name=collection_name,
        host=host,
        port=port,
    )
    chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
    delete_live_vectors(
        chunk_ids,
        collection_name=collection_name,
        host=host,
        port=port,
    )
    collection.insert([
        chunk_ids,
        [str(chunk["doc_id"])[:128] for chunk in chunks],
        [str(chunk["category"])[:128] for chunk in chunks],
        [str(chunk["source_group"])[:128] for chunk in chunks],
        [str(chunk["title"])[:5000] for chunk in chunks],
        [int(chunk["chunk_ix"]) for chunk in chunks],
        embeddings.astype("float32", copy=False).tolist(),
    ])
    collection.flush(timeout=120)
    collection.load()


def search_live_dense(
    query_vector: list[float],
    *,
    limit: int,
    collection_name: str = LIVE_MILVUS_COLLECTION,
    host: str = MILVUS_HOST,
    port: str | int = MILVUS_PORT,
) -> pd.DataFrame:
    if limit <= 0:
        return pd.DataFrame()
    _connect(host, port)
    if not utility.has_collection(collection_name):
        return pd.DataFrame()

    collection = Collection(collection_name)
    collection.load()
    results = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param={"metric_type": "IP", "params": {"ef": max(128, int(limit))}},
        limit=limit,
        output_fields=[
            "chunk_id",
            "doc_id",
            "category",
            "source_group",
            "title",
            "chunk_ix",
        ],
    )
    rows = []
    for hit in results[0]:
        entity = hit.entity
        rows.append({
            "chunk_id": str(entity.get("chunk_id")),
            "doc_id": str(entity.get("doc_id")),
            "category": entity.get("category"),
            "source_group": entity.get("source_group"),
            "title": entity.get("title"),
            "chunk_ix": int(entity.get("chunk_ix")),
            "frida_score_raw": float(hit.score),
            "dense_backend": "milvus_live",
            "collection": collection_name,
        })
    return pd.DataFrame(rows)
