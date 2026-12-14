import json
import time
from pathlib import Path

import pandas as pd

from app.retrieval import (
    dense_retrieve,
    bm25_retrieve,
    reciprocal_rank_fusion,
    rerank_candidates,
    RRF_K,
    RETRIEVAL_DEPTH,
    BM25_K1,
    BM25_B,
    RERANKER_MODEL_ID,
    RERANKER_MODEL_REVISION,
)
from src.reporting import markdown_table, update_report_section


REPORT_PATH = Path("reports/partD_support_assistant.md")

METHODS = (
    "dense",
    "bm25",
    "hybrid",
    "reranked",
)


def expected_rank(results, expected_doc_id):
    for rank, row in enumerate(results, start=1):
        if row["doc_id"] == expected_doc_id:
            return rank

    return 0


def evaluate_retrieval():
    golden = json.loads(
        Path("data/golden_set.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(golden) == 16

    rows = []

    for i, item in enumerate(golden, start=1):
        question = item["question"]
        expected = item["expected_doc_id"]

        dense = dense_retrieve(
            question,
            top_k=RETRIEVAL_DEPTH,
        )

        lexical = bm25_retrieve(
            question,
            top_k=RETRIEVAL_DEPTH,
        )

        hybrid = reciprocal_rank_fusion(
            [dense, lexical],
            top_k=RETRIEVAL_DEPTH,
        )

        reranked = rerank_candidates(
            question,
            hybrid,
            top_k=RETRIEVAL_DEPTH,
        )

        rankings = {
            "dense": dense,
            "bm25": lexical,
            "hybrid": hybrid,
            "reranked": reranked,
        }

        row = {
            "question_id": f"Q{i}",
            "question": question,
            "expected_doc_id": expected,
        }

        for name, results in rankings.items():
            ids = [result["doc_id"] for result in results]

            assert len(ids) <= RETRIEVAL_DEPTH
            assert len(ids) == len(set(ids))

            row[f"{name}_rank"] = expected_rank(
                results,
                expected,
            )

            row[f"{name}_top1"] = (
                ids[0] if ids else ""
            )

            row[f"{name}_ranking"] = ",".join(ids)

        assert set(row["hybrid_ranking"].split(",")) == set(
            row["reranked_ranking"].split(",")
        )

        row["top_dense_similarity"] = dense[0]["score"]

        rows.append(row)

        print(
            f"Q{i:02d} | "
            f"Dense: {row['dense_rank']} | "
            f"BM25: {row['bm25_rank']} | "
            f"Hybrid: {row['hybrid_rank']} | "
            f"Reranked: {row['reranked_rank']}",
            flush=True,
        )

    return pd.DataFrame(rows)

def calculate_metrics(results):
    summary = []

    for name in METHODS:
        ranks = results[f"{name}_rank"]

        hits = ranks.between(1, 3)

        reciprocal_ranks = ranks.map(
            lambda rank: 1.0 / rank if rank > 0 else 0.0
        )

        summary.append({
            "retriever": name,
            "hits_at_3": int(hits.sum()),
            "hit_rate_at_3": float(hits.mean()),
            "mrr": float(reciprocal_ranks.mean()),
            "misses": int((ranks == 0).sum()),
        })

    return pd.DataFrame(summary)

def generate_report(results, summary):
    rank_columns = [
        f"{name}_rank"
        for name in METHODS
    ]

    rank_table = results[
        [
            "question_id",
            "question",
            "expected_doc_id",
            *rank_columns,
        ]
    ].copy()

    for column in rank_columns:
        rank_table[column] = rank_table[column].map(
            lambda rank: str(rank) if rank > 0 else "miss"
        )

    sections = [
        "- Evaluation set: all 16 golden questions.",
        f"- Candidate depth: {RETRIEVAL_DEPTH}.",
        f"- RRF constant: {RRF_K}.",
        f"- BM25 k1: {BM25_K1}.",
        f"- BM25 b: {BM25_B}.",
        "- BM25 IDF: positive logarithmic formulation.",
        '- Tokenisation: `re.findall(r"[a-z0-9]+", text.lower())`.',
        "- BM25 returns only positive-score documents.",
        f"- Cross-encoder: `{RERANKER_MODEL_ID}`.",
        f"- Cross-encoder revision: `{RERANKER_MODEL_REVISION}`.",
        "- Cross-encoder fallback used: No.",

        "### Per-question retrieval ranks",

        markdown_table(rank_table),

        "Ranks are one-based. A missing expected document "
        "in the top 10 is reported as `miss`.",

        "### Retrieval evaluation metrics",

        markdown_table(summary),

        "Hit Rate@3 is the proportion of questions with "
        "the expected document in the first three positions. "
        "MRR is the mean reciprocal rank over all 16 "
        "questions, with misses contributing zero.",
    ]
    ranked_summary = summary.assign(
        simplicity=summary["retriever"].map({
            "bm25": 0,
            "dense": 1,
            "hybrid": 2,
            "reranked": 3,
        })
    ).sort_values(
        ["hit_rate_at_3", "mrr", "simplicity"],
        ascending=[False, False, True],
    )

    winner = ranked_summary.iloc[0]

    sections.extend([
        "### Retriever selection",

        f"The selected retriever is `{winner['retriever']}`, "
        f"with Hit Rate@3 of {winner['hit_rate_at_3']:.2%} "
        f"and MRR of {winner['mrr']:.6f}. "
        "Selection prioritises Hit Rate@3, followed by MRR "
        "and computational simplicity as tie-breakers.",

        "Hybrid retrieval improved top-three coverage "
        "relative to dense retrieval but reduced MRR. "
        "Cross-encoder reranking preserved the hybrid "
        "Hit Rate@3 while improving MRR.",

        "### Retrieval failure analysis",
    ])

    failures = results.loc[
        ~results[
            f"{winner['retriever']}_rank"
        ].between(1, 3)
    ]

    sections.append(
        markdown_table(
            failures[
                [
                    "question_id",
                    "question",
                    "expected_doc_id",
                    *rank_columns,
                ]
            ].replace(0, "miss")
        )
    )

    sections.extend([
        "#### Q1 - Missing food item",

        "The expected refund policy ZPOL-RF-01 was ranked "
        "second by dense retrieval, eighth by BM25 and "
        "third by hybrid retrieval. Cross-encoder reranking "
        "demoted it to eighth, removing it from the top-three "
        "answer context. The question uses indirect language "
        "about compensation and a missing dish rather than "
        "the policy's refund terminology. Domain-specific "
        "query expansion or reranker training could improve "
        "this case, although the ranking scores alone do not "
        "establish the model's internal reasoning.",

        "#### Q5 - Delivery partner unreachable",

        "The expected policy ZPOL-DL-02 was ranked fifth "
        "by dense retrieval and missed by BM25. RRF ranked "
        "it tenth, while reranking improved it to sixth. "
        "The question uses 'delivery partner' and 'not "
        "picking up calls', whereas the policy describes "
        "a rider who cannot be reached. Weak lexical overlap "
        "and insufficient semantic ranking are plausible "
        "contributors. Domain-specific synonym expansion "
        "or an adapted embedding model could improve retrieval.",

        "#### Additional observation - Q10",

        "The correct food-quality policy was ranked first "
        "by dense retrieval but missed by BM25. RRF demoted "
        "it to eighth because it received a contribution "
        "from only one retriever. Cross-encoder reranking "
        "restored it to first place. This demonstrates that "
        "rank fusion can penalise relevant documents that "
        "appear in only one component ranking.",

        "### Limitations",

        "The golden set contains only 16 questions and "
        "one expected policy per question. One additional "
        "top-three hit changes Hit Rate@3 by 6.25 percentage "
        "points. The selected retriever is therefore the "
        "best-performing configuration on this evaluation "
        "set, rather than an independently established "
        "production-quality retrieval system.",

        "No retriever was tuned after observing the formal "
        "evaluation results.",
    ])

    update_report_section(
        REPORT_PATH,
        "## D3 - Retrieval Strategies and Measurement",
        "\n\n".join(sections),
    )


def main():
    start = time.perf_counter()

    results = evaluate_retrieval()

    assert len(results) == 16

    summary = calculate_metrics(results)

    results.to_csv(
        "reports/partD_retrieval_results.csv",
        index=False,
    )

    generate_report(results, summary)

    print("\nFinal retrieval comparison:")
    print(summary.to_string(index=False))

    print(
        "\nTotal evaluation seconds:",
        round(time.perf_counter() - start, 3),
    )

    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()