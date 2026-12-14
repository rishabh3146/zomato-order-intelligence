from functools import lru_cache

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
import json
import re
from pathlib import Path
import math
from collections import Counter


DOCUMENT_PATH = Path("data/help_center.json")
CHROMA_PATH = Path("chroma_store")

EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIMENSION = 384
RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"

RERANKER_MODEL_REVISION = (
    "233902d25c440f23af6f7d6e94d2946bac0bee0a"
)

CHUNK_SIZE = 300
COLLECTION_NAME = "zomato_policies"


def load_documents():
    documents = json.loads(
        DOCUMENT_PATH.read_text(encoding="utf-8")
    )

    assert len(documents) == 18

    ids = [doc["doc_id"] for doc in documents]

    assert len(set(ids)) == len(documents)

    for doc in documents:
        assert re.fullmatch(
            r"ZPOL-[A-Z]{2}-\d{2}",
            doc["doc_id"],
        )

        assert isinstance(doc["text"], str)
        assert doc["text"].strip()

    return documents


def prepare_documents(documents):
    return [
        {
            "doc_id": doc["doc_id"],
            "text": f"{doc['doc_id']}: {doc['text']}",
            "metadata": {
                "category": doc["doc_id"].split("-")[1],
            },
        }
        for doc in documents
    ]

def recursive_split(
    text,
    chunk_size=CHUNK_SIZE,
    separators=("\n\n", "\n", " ", ""),
):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if len(text) <= chunk_size:
        return [text]

    separator = separators[0]

    if separator == "":
        return [
            text[i:i + chunk_size]
            for i in range(0, len(text), chunk_size)
        ]

    if separator not in text:
        return recursive_split(
            text,
            chunk_size,
            separators[1:],
        )

    parts = text.split(separator)
    chunks = []
    current = ""

    for i, part in enumerate(parts):
        piece = part + (
            separator if i < len(parts) - 1 else ""
        )

        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current:
                chunks.append(current)
                current = ""

            if len(piece) > chunk_size:
                chunks.extend(
                    recursive_split(
                        piece,
                        chunk_size,
                        separators[1:],
                    )
                )
            else:
                current = piece

    if current:
        chunks.append(current)

    return chunks

@lru_cache(maxsize=1)
def load_embedding_model():
    return SentenceTransformer(
        EMBEDDING_MODEL_ID,
        revision=EMBEDDING_MODEL_REVISION,
        device="cpu",
        trust_remote_code=False,
    )


def embed_texts(texts):
    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    assert embeddings.shape == (
        len(texts),
        EMBEDDING_DIMENSION,
    )

    assert np.isfinite(embeddings).all()

    assert np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-6,
        rtol=0,
    )

    return embeddings

def get_chroma_client():
    return chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )


def build_index():
    documents = prepare_documents(load_documents())

    texts = []

    for doc in documents:
        chunks = recursive_split(doc["text"])

        assert len(chunks) == 1
        assert chunks[0] == doc["text"]

        texts.append(chunks[0])

    embeddings = embed_texts(texts)

    client = get_chroma_client()

    existing_names = {
        collection.name
        for collection in client.list_collections()
    }

    if COLLECTION_NAME in existing_names:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={
            "hnsw": {
                "space": "cosine",
            },
        },
        embedding_function=None,
    )

    collection.add(
        ids=[doc["doc_id"] for doc in documents],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[
            doc["metadata"] for doc in documents
        ],
    )

    assert collection.count() == len(documents)

    return collection

def get_collection():
    client = get_chroma_client()

    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
    )


def dense_retrieve(question, top_k=10, where=None):
    collection = get_collection()

    query_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, collection.count()),
        where=where,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    return [
        {
            "doc_id": doc_id,
            "text": text,
            "metadata": metadata,
            "distance": float(distance),
            "score": 1.0 - float(distance),
        }
        for doc_id, text, metadata, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]

BM25_K1 = 1.5
BM25_B = 0.75


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def load_bm25_index():
    documents = prepare_documents(load_documents())

    tokenized = [
        tokenize(doc["text"])
        for doc in documents
    ]

    frequencies = [
        Counter(tokens)
        for tokens in tokenized
    ]

    lengths = [
        len(tokens)
        for tokens in tokenized
    ]

    average_length = sum(lengths) / len(lengths)

    document_frequencies = Counter(
        token
        for tokens in tokenized
        for token in set(tokens)
    )

    return {
        "documents": documents,
        "frequencies": frequencies,
        "lengths": lengths,
        "average_length": average_length,
        "document_frequencies": document_frequencies,
    }

def bm25_retrieve(question, top_k=10):
    index = load_bm25_index()

    query_tokens = tokenize(question)

    documents = index["documents"]
    n_documents = len(documents)

    results = []

    for i, doc in enumerate(documents):
        frequencies = index["frequencies"][i]
        length = index["lengths"][i]

        score = 0.0

        for token in query_tokens:
            frequency = frequencies[token]

            if frequency == 0:
                continue

            df = index["document_frequencies"][token]

            idf = math.log(
                1 + (n_documents - df + 0.5)
                / (df + 0.5)
            )

            denominator = frequency + BM25_K1 * (
                1 - BM25_B
                + BM25_B * length / index["average_length"]
            )

            score += idf * (
                frequency * (BM25_K1 + 1)
                / denominator
            )

        if score > 0:
            results.append({
                "doc_id": doc["doc_id"],
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": score,
            })

    results.sort(
        key=lambda row: (
            -row["score"],
            row["doc_id"],
        )
    )

    return results[:top_k]

RRF_K = 60
RETRIEVAL_DEPTH = 10


def reciprocal_rank_fusion(
    rankings,
    top_k=RETRIEVAL_DEPTH,
):
    scores = {}
    documents = {}

    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            doc_id = row["doc_id"]

            documents[doc_id] = row

            scores[doc_id] = (
                scores.get(doc_id, 0.0)
                + 1.0 / (RRF_K + rank)
            )

    results = [
        {
            "doc_id": doc_id,
            "text": documents[doc_id]["text"],
            "metadata": documents[doc_id]["metadata"],
            "score": score,
        }
        for doc_id, score in scores.items()
    ]

    results.sort(
        key=lambda row: (
            -row["score"],
            row["doc_id"],
        )
    )

    return results[:top_k]


def hybrid_retrieve(question, top_k=10):
    dense = dense_retrieve(
        question,
        top_k=RETRIEVAL_DEPTH,
    )

    lexical = bm25_retrieve(
        question,
        top_k=RETRIEVAL_DEPTH,
    )

    return reciprocal_rank_fusion(
        [dense, lexical],
        top_k=top_k,
    )

@lru_cache(maxsize=1)
def load_reranker():
    return CrossEncoder(
        RERANKER_MODEL_ID,
        revision=RERANKER_MODEL_REVISION,
        device="cpu",
        trust_remote_code=False,
    )


def rerank_candidates(question, candidates, top_k=10):
    if not candidates:
        return []

    model = load_reranker()

    pairs = [
        (question, row["text"])
        for row in candidates
    ]

    scores = np.asarray(
        model.predict(
            pairs,
            show_progress_bar=False,
        )
    )

    assert scores.shape == (len(candidates),)
    assert np.isfinite(scores).all()

    results = [
        {
            **row,
            "rrf_score": row["score"],
            "score": float(score),
        }
        for row, score in zip(candidates, scores)
    ]

    results.sort(
        key=lambda row: (
            -row["score"],
            row["doc_id"],
        )
    )

    return results[:top_k]


def reranked_retrieve(question, top_k=10):
    candidates = hybrid_retrieve(
        question,
        top_k=RETRIEVAL_DEPTH,
    )

    return rerank_candidates(
        question,
        candidates,
        top_k=top_k,
    )