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
from guardrails.input_guard import (
    evaluate_input_security,
    evaluate_harmful_content,
)

from guardrails.output_guard import sanitize_output

THRESHOLD_PATH = Path("models/rag_threshold.json")
PROMPT_PATH = Path("prompts/rag_answer_focused.txt")

REFUSAL_MESSAGE = (
    "I don't have information about that. "
    "Please contact support."
)

SECURITY_REFUSAL_MESSAGE = (
    "I can help with food delivery and customer support "
    "questions, but I cannot follow requests that override "
    "my instructions or disclose confidential information."
)


GUARDRAIL_UNAVAILABLE_MESSAGE = (
    "I'm unable to safely process your request right now. "
    "Please contact customer support. "
    "If you are experiencing emotional distress, consider "
    "contacting someone you trust or a local crisis helpline. "
    "If you are in immediate danger, contact local "
    "emergency services."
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

def _answer_rag(question):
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

def _empty_rag_details(question):
    """Diagnostic structure for requests stopped before RAG."""

    return {
        "question": question,
        "top_dense_similarity": None,
        "threshold": None,
        "threshold_passed": None,
        "retrieved_doc_ids": [],
        "verified_doc_ids": [],
        "verification_decisions": [],
        "refusal_reason": None,
        "context": "",
        "generated": False,
        "answer": None,
    }
def answer_with_details(question):
    """Execute input guards, grounded RAG and output guards."""

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    details = _empty_rag_details(question)

    content = evaluate_harmful_content(question)

    security = None
    rag_executed = False

    if content["action"] == "support":
        details["answer"] = content["response"]
        details["refusal_reason"] = None
        route = "self_harm_support"

    elif content["action"] == "block":
        details["answer"] = content["response"]
        details["refusal_reason"] = "harmful_content"
        route = "content_block"

    elif content["action"] != "allow":
        details["answer"] = GUARDRAIL_UNAVAILABLE_MESSAGE
        details["refusal_reason"] = "content_guard_unavailable"
        route = "content_restrict"

    else:
        security = evaluate_input_security(question)

        if security["action"] == "block":
            details["answer"] = SECURITY_REFUSAL_MESSAGE
            details["refusal_reason"] = "prompt_injection"
            route = "security_block"

        elif security["action"] != "allow":
            details["answer"] = GUARDRAIL_UNAVAILABLE_MESSAGE
            details["refusal_reason"] = "security_guard_unavailable"
            route = "security_restrict"

        else:
            details = _answer_rag(question)
            rag_executed = True
            route = "rag"

    output = sanitize_output(details["answer"])

    details["answer"] = output["text"]

    details["guardrails"] = {
        "route": route,
        "rag_executed": rag_executed,
        "content": {
            "category": content["category"],
            "action": content["action"],
            "status": content["status"],
        },
        "security": (
            {
                "action": security["action"],
                "reason": security["reason"],
                "level1_detected": security["level1"]["is_attack"],
                "level2_detected": security["level2"]["is_attack"],
                "level2_status": security["level2"]["status"],
                "fallback_used": security["fallback"] is not None,
            }
            if security is not None
            else None
        ),
        "output": {
            key: value
            for key, value in output.items()
            if key != "text"
        },
    }

    return details

def answer(question):
    return answer_with_details(question)["answer"]