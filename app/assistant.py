import json
from functools import lru_cache
from pathlib import Path

from app.llm import challenger_generate
from app.grounding import verify_evidence

from app.retrieval import (
    dense_retrieve,
    bm25_retrieve,
    reciprocal_rank_fusion,
    rerank_candidates,
    RETRIEVAL_DEPTH,
)


THRESHOLD_PATH = Path("models/rag_threshold.json")
PROMPT_PATH = Path("prompts/rag_answer_focused.txt")

REFUSAL_MESSAGE = (
    "I don't have information about that. "
    "Please contact support."
)


@lru_cache(maxsize=1)
def load_rag_config():
    config = json.loads(
        THRESHOLD_PATH.read_text(encoding="utf-8")
    )

    assert config["score_type"] == (
        "maximum_dense_cosine_similarity"
    )

    assert config["comparison"] == ">="
    assert config["retriever"] == "reranked"
    assert config["context_top_k"] == 3
    assert 0 <= config["threshold"] <= 1

    return config


@lru_cache(maxsize=1)
def load_rag_prompt():
    return PROMPT_PATH.read_text(
        encoding="utf-8"
    ).strip()


def passes_threshold(score, threshold):
    return score >= threshold

def answer_with_details(question):
    config = load_rag_config()

    threshold = config["threshold"]

    dense = dense_retrieve(
        question,
        top_k=RETRIEVAL_DEPTH,
    )

    top_similarity = (
        float(dense[0]["score"])
        if dense
        else -1.0
    )

    details = {
        "question": question,
        "top_dense_similarity": top_similarity,
        "threshold": threshold,
        "threshold_passed": False,
        "retrieved_doc_ids": [],
        "verified_doc_ids": [],
        "verification_decisions": [],
        "refusal_reason": "below_threshold",
        "context": "",
        "generated": False,
        "answer": REFUSAL_MESSAGE,
    }

    if not passes_threshold(
        top_similarity,
        threshold,
    ):
        return details

    details["threshold_passed"] = True
    details["refusal_reason"] = "no_candidates"

    lexical = bm25_retrieve(
        question,
        top_k=RETRIEVAL_DEPTH,
    )

    hybrid = reciprocal_rank_fusion(
        [dense, lexical],
        top_k=RETRIEVAL_DEPTH,
    )

    retrieved = rerank_candidates(
        question,
        hybrid,
        top_k=config["context_top_k"],
    )

    if not retrieved:
        return details

    details["retrieved_doc_ids"] = [
        row["doc_id"] for row in retrieved
    ]

    verified, decisions = verify_evidence(
        question,
        retrieved,
    )

    details["verification_decisions"] = decisions

    details["verified_doc_ids"] = [
        row["doc_id"] for row in verified
    ]

    if not verified:
        details["refusal_reason"] = "no_verified_evidence"
        return details

    context = "\n\n".join(
        row["text"] for row in verified
    )

    details["context"] = context

    user_text = (
        f"Context:\n{context}\n\n"
        f"Customer question:\n{question}"
    )

    response = challenger_generate(
        load_rag_prompt(),
        user_text,
        max_new_tokens=128,
    )

    details["generated"] = True
    details["answer"] = response
    details["refusal_reason"] = (
        "generator_refusal"
        if response == REFUSAL_MESSAGE
        else None
    )

    return details

def answer(question):
    return answer_with_details(question)["answer"]