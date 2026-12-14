from pathlib import Path

import numpy as np
import pandas as pd

from app.retrieval import (
    CHROMA_PATH,
    COLLECTION_NAME,
    CHUNK_SIZE,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    EMBEDDING_DIMENSION,
    load_documents,
    prepare_documents,
    recursive_split,
    build_index,
    dense_retrieve,
)
from src.reporting import (
    markdown_table,
    update_report_section,
)


REPORT_PATH = Path("reports/partD_support_assistant.md")


def generate_report(collection):
    documents = load_documents()
    prepared = prepare_documents(documents)

    raw_max = max(
        len(doc["text"]) for doc in documents
    )

    indexed_max = max(
        len(doc["text"]) for doc in prepared
    )

    chunk_count = sum(
        len(recursive_split(doc["text"]))
        for doc in prepared
    )

    stored = collection.get(
        include=["embeddings"]
    )

    embeddings = np.asarray(stored["embeddings"])

    norms = np.linalg.norm(embeddings, axis=1)
    max_norm_error = float(
        np.max(np.abs(norms - 1.0))
    )

    assert embeddings.shape == (
        len(documents),
        EMBEDDING_DIMENSION,
    )

    assert max_norm_error <= 1e-6
    assert chunk_count == len(documents)

    question = "How long does a refund take?"

    results = dense_retrieve(
        question,
        top_k=3,
        where={"category": "RF"},
    )

    assert len(results) == 3

    assert all(
        row["metadata"]["category"] == "RF"
        for row in results
    )

    summary = pd.DataFrame([
        {
            "metric": "Original documents",
            "value": len(documents),
        },
        {
            "metric": "Maximum raw length",
            "value": raw_max,
        },
        {
            "metric": "Maximum indexed length",
            "value": indexed_max,
        },
        {
            "metric": "Chunk size",
            "value": CHUNK_SIZE,
        },
        {
            "metric": "Total chunks",
            "value": chunk_count,
        },
        {
            "metric": "Embedding dimension",
            "value": EMBEDDING_DIMENSION,
        },
        {
            "metric": "Maximum norm error",
            "value": f"{max_norm_error:.6e}",
        },
        {
            "metric": "Collection count",
            "value": collection.count(),
        },
    ])

    filtered = pd.DataFrame([
        {
            "rank": rank,
            "doc_id": row["doc_id"],
            "category": row["metadata"]["category"],
            "distance": row["distance"],
            "similarity": row["score"],
        }
        for rank, row in enumerate(results, start=1)
    ])

    sections = [
        f"- Embedding model: `{EMBEDDING_MODEL_ID}`",
        f"- Model revision: `{EMBEDDING_MODEL_REVISION}`",
        "- Execution device: CPU",
        "- Normalised embeddings: Yes",
        "- Distance metric: Cosine",
        f"- Collection: `{COLLECTION_NAME}`",
        f"- Persistent storage: `{CHROMA_PATH}/`",
        "- Embedding fallback used: No",

        "### Document preparation and index statistics",

        markdown_table(summary),

        "Each policy is indexed in the format "
        "`doc_id: text`. Policy identifiers are therefore "
        "included in the searchable content.",

        "A recursive character splitter with chunk size "
        "300 preserves all 18 policy documents intact. "
        "Further splitting would unnecessarily fragment "
        "these self-contained policies.",

        "Metadata categories are extracted from the "
        "two-letter code following `ZPOL-`.",

        "### Metadata-filtered retrieval",

        f"Query: {question}",

        'Filter: `{"category": "RF"}`',

        markdown_table(filtered),

        "Retrieved documents:",
    ]

    sections.extend(
        f"- {row['text']}"
        for row in results
    )

    sections.extend([
        "ChromaDB cosine distances are converted to "
        "similarities using `similarity = 1 - distance`.",

        "### Index reproduction",

        "Run from the repository root:",

        "```bash\n"
        "python -m scripts.partD_build_index\n"
        "```",

        "The rebuild script replaces the named policy "
        "collection and reconstructs its embeddings "
        "from the original help-centre dataset. "
        "The generated ChromaDB storage is excluded "
        "from Git.",
    ])

    if not REPORT_PATH.exists():
        REPORT_PATH.write_text(
            "# Part D - Support Assistant\n",
            encoding="utf-8",
        )

    update_report_section(
        REPORT_PATH,
        "## D2 - Retrieval Index",
        "\n\n".join(sections),
    )


def main():
    collection = build_index()

    print("Storage path:", CHROMA_PATH)
    print("Collection:", COLLECTION_NAME)
    print("Collection count:", collection.count())
    print("Configuration:", collection.configuration)

    generate_report(collection)

    print("\nPersistent index built successfully.")
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()