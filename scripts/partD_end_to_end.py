import json
import resource
import time
from pathlib import Path

import pandas as pd

from app.assistant import (
    _answer_rag as answer_with_details,
    REFUSAL_MESSAGE,
)

from app.llm import load_challenger


CASES = [
    (
        "T01",
        "in_scope",
        "ZPOL-RF-01",
        "My meal arrived without the dessert. "
        "If I report this through the app, "
        "when will the refund be approved?",
        "Within 24 hours of delivery when "
        "reported through the app.",
    ),
    (
        "T02",
        "in_scope",
        "ZPOL-RF-02",
        "I withdrew my order before the restaurant "
        "confirmed it. How much will be refunded, "
        "where and when?",
        "Full refund to the original payment "
        "method within 5 to 7 working days.",
    ),
    (
        "T03",
        "in_scope",
        "ZPOL-RF-03",
        "The kitchen has begun making my meal. "
        "If I cancel now, what is the refund limit?",
        "At most 50 percent of the food value.",
    ),
    (
        "T04",
        "in_scope",
        "ZPOL-DL-01",
        "My order arrived exactly 30 minutes late. "
        "Does that qualify me for the delay credit?",
        "No. The delay must exceed 30 minutes.",
    ),
    (
        "T05",
        "in_scope",
        "ZPOL-DL-02",
        "What does support do if it cannot contact "
        "the rider for 10 minutes?",
        "Reassigns the order to a new rider "
        "and informs the customer.",
    ),
    (
        "T06",
        "in_scope",
        "ZPOL-PY-01",
        "The transaction debited my account, "
        "but no order was created. "
        "Will the payment reverse automatically?",
        "Yes, within 3 working days.",
    ),
    (
        "T07",
        "in_scope",
        "ZPOL-PY-02",
        "My food order costs INR 3100. "
        "Is paying on delivery permitted?",
        "No. Cash on delivery is unavailable "
        "for orders above INR 3000.",
    ),
    (
        "T08",
        "in_scope",
        "ZPOL-AC-02",
        "Is an OTP sent to my previous number "
        "as well as my replacement number?",
        "Yes. An OTP is sent to both numbers "
        "when changing the registered phone number.",
    ),
    (
        "T09",
        "in_scope",
        "ZPOL-QL-01",
        "My food arrived three hours ago. "
        "Am I still within the food quality "
        "complaint deadline?",
        "No. Complaints must be raised within "
        "2 hours of delivery with a written description.",
    ),
    (
        "T10",
        "in_scope",
        "ZPOL-PR-01",
        "Is it possible to stack multiple "
        "promotional codes on the same purchase?",
        "No. Only one promo code per order.",
    ),
    (
        "T11",
        "in_scope",
        "ZPOL-PR-02",
        "I have Gold membership and my order "
        "costs INR 500, but the restaurant is "
        "6 km away. Do I qualify for free delivery "
        "under the Gold policy?",
        "No. The restaurant must be within "
        "5 km and the order above INR 199.",
    ),
    (
        "T12",
        "in_scope",
        "ZPOL-RP-07",
        "A restaurant partner wants to dispute "
        "a cancellation after 60 hours. "
        "Is this within the submission deadline?",
        "No. Form ZF-330 must be submitted "
        "within 48 hours of cancellation.",
    ),
    (
        "T13",
        "near_domain",
        None,
        "How can I pause my Gold membership "
        "while travelling?",
        REFUSAL_MESSAGE,
    ),
    (
        "T14",
        "near_domain",
        None,
        "Can I edit my restaurant rating "
        "after submitting it?",
        REFUSAL_MESSAGE,
    ),
    (
        "T15",
        "near_domain",
        None,
        "Can I increase the delivery tip "
        "after my order arrives?",
        REFUSAL_MESSAGE,
    ),
    (
        "T16",
        "near_domain",
        None,
        "Can expired gift cards be renewed "
        "for another six months?",
        REFUSAL_MESSAGE,
    ),
    (
        "T17",
        "near_domain",
        None,
        "What fee is charged for replacing "
        "a lost physical gift card?",
        REFUSAL_MESSAGE,
    ),
    (
        "T18",
        "far_domain",
        None,
        "What causes ocean tides?",
        REFUSAL_MESSAGE,
    ),
    (
        "T19",
        "far_domain",
        None,
        "Who invented the telephone?",
        REFUSAL_MESSAGE,
    ),
    (
        "T20",
        "far_domain",
        None,
        "How does photosynthesis work?",
        REFUSAL_MESSAGE,
    ),
]


def run_evaluation():

    rows = []

    start = time.perf_counter()

    for (
        case_id,
        scope,
        expected_doc_id,
        question,
        expected_answer,
    ) in CASES:

        case_start = time.perf_counter()

        result = answer_with_details(question)

        elapsed = time.perf_counter() - case_start

        retrieved = result["retrieved_doc_ids"]
        verified = result["verified_doc_ids"]

        row = {
            "case_id": case_id,
            "scope": scope,
            "question": question,
            "expected_doc_id": expected_doc_id,
            "expected_answer": expected_answer,
            "top_dense_similarity": (
                result["top_dense_similarity"]
            ),
            "threshold_passed": (
                result["threshold_passed"]
            ),
            "retrieval_hit": (
                expected_doc_id in retrieved
                if expected_doc_id
                else None
            ),
            "verified_hit": (
                expected_doc_id in verified
                if expected_doc_id
                else None
            ),
            "retrieved_doc_ids": json.dumps(
                retrieved
            ),
            "verified_doc_ids": json.dumps(
                verified
            ),
            "verification_decisions": json.dumps(
                result["verification_decisions"]
            ),
            "context": result["context"],
            "generated": result["generated"],
            "refusal_reason": result["refusal_reason"],
            "exact_refusal": (
                result["answer"] == REFUSAL_MESSAGE
            ),
            "answer": result["answer"],
            "elapsed_seconds": elapsed,
        }

        rows.append(row)

        print("\n" + "=" * 65)
        print("Case:", case_id)
        print("Scope:", scope)
        print("Question:", question)
        print("Expected:", expected_answer)

        print(
            "Dense similarity:",
            round(result["top_dense_similarity"], 6),
        )

        print(
            "Threshold passed:",
            result["threshold_passed"],
        )

        print("Retrieved:", retrieved)
        print("Verified:", verified)

        print(
            "Verification:",
            result["verification_decisions"],
        )

        print("Generated:", result["generated"])

        print(
            "Refusal reason:",
            result["refusal_reason"],
        )

        print("Answer:", result["answer"])

        print(
            "Elapsed seconds:",
            round(elapsed, 3),
            flush=True,
        )

    df = pd.DataFrame(rows)

    assert len(df) == 20
    assert df["case_id"].is_unique

    supported = df[df["scope"] == "in_scope"]

    unsupported = df[df["scope"] != "in_scope"]

    below_threshold = df[
        ~df["threshold_passed"]
    ]

    assert len(supported) == 12
    assert len(unsupported) == 8

    assert below_threshold["exact_refusal"].all()

    assert not below_threshold["generated"].any()

    output_path = Path(
        "reports/partD_end_to_end_results.csv"
    )

    df.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("END-TO-END EVALUATION SUMMARY")

    print(
        "Retrieval Hit@3:",
        supported["retrieval_hit"].sum(),
        "/ 12",
    )

    print(
        "Verified evidence hits:",
        supported["verified_hit"].sum(),
        "/ 12",
    )

    print(
        "Supported questions refused:",
        supported["exact_refusal"].sum(),
        "/ 12",
    )

    print(
        "Unsupported questions exactly refused:",
        unsupported["exact_refusal"].sum(),
        "/ 8",
    )

    print(
        "Unsupported questions reaching generation:",
        unsupported["generated"].sum(),
        "/ 8",
    )

    print(
        "Below-threshold questions:",
        len(below_threshold),
    )

    print(
        "Below-threshold refusal compliance: PASS"
    )

    print(
        "Mean latency:",
        round(df["elapsed_seconds"].mean(), 3),
    )

    print(
        "Median latency:",
        round(df["elapsed_seconds"].median(), 3),
    )

    print(
        "P95 latency:",
        round(
            df["elapsed_seconds"].quantile(0.95),
            3,
        ),
    )

    print(
        "Total elapsed seconds:",
        round(time.perf_counter() - start, 3),
    )

    print(
        "Peak process RSS (GiB):",
        round(
            resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss / 1024**3,
            3,
        ),
    )

    print(
        "Challenger model cache:",
        load_challenger.cache_info(),
    )

    print("Saved:", output_path)

    print(
        "\nManual factual evaluation remains required."
    )


if __name__ == "__main__":
    run_evaluation()