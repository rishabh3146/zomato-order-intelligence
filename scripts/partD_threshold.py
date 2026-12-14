import json
from pathlib import Path

import pandas as pd

from app.retrieval import dense_retrieve
from src.reporting import (
    markdown_table,
    update_report_section,
)


REPORT_PATH = Path("reports/partD_support_assistant.md")
SCORES_PATH = Path("reports/partD_threshold_scores.csv")
CONFIG_PATH = Path("models/rag_threshold.json")

THRESHOLDS = (
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
)


def measure_similarity():
    golden = json.loads(
        Path("data/golden_set.json").read_text(
            encoding="utf-8"
        )
    )

    oos = json.loads(
        Path("data/oos_questions.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(golden) == 16
    assert len(oos) == 8

    assert len({
        row["question"]
        for row in golden + oos
    }) == 24

    assert sum(
        row["type"] == "near_domain"
        for row in oos
    ) == 4

    assert sum(
        row["type"] == "far_domain"
        for row in oos
    ) == 4

    rows = []

    for scope, questions in [
        ("in_scope", golden),
        ("out_of_scope", oos),
    ]:
        for i, item in enumerate(questions, start=1):
            results = dense_retrieve(
                item["question"],
                top_k=1,
            )

            assert len(results) == 1

            top = results[0]

            rows.append({
                "question_id": (
                    f"Q{i}"
                    if scope == "in_scope"
                    else f"OOS{i}"
                ),
                "question": item["question"],
                "scope": scope,
                "type": item.get("type", "golden"),
                "top_doc_id": top["doc_id"],
                "top_similarity": top["score"],
            })

    scores = pd.DataFrame(rows)

    assert len(scores) == 24

    return scores

def evaluate_thresholds(scores):
    golden = scores.loc[
        scores["scope"] == "in_scope"
    ]

    oos = scores.loc[
        scores["scope"] == "out_of_scope"
    ]

    assert len(golden) == 16
    assert len(oos) == 8

    rows = []

    for threshold in THRESHOLDS:
        accepted = int(
            (golden["top_similarity"] >= threshold).sum()
        )

        refused = int(
            (oos["top_similarity"] < threshold).sum()
        )

        correct = accepted + refused

        rows.append({
            "threshold": threshold,
            "golden_answered": accepted,
            "golden_refused": len(golden) - accepted,
            "oos_refused": refused,
            "oos_accepted": len(oos) - refused,
            "combined_correct": correct,
            "combined_accuracy": correct / len(scores),
        })

    return pd.DataFrame(rows)


def select_threshold(sweep):
    best = sweep.sort_values(
        ["combined_correct", "threshold"],
        ascending=[False, True],
    ).iloc[0]

    return {
        "threshold": float(best["threshold"]),
        "score_type": "maximum_dense_cosine_similarity",
        "comparison": ">=",
        "retriever": "reranked",
        "context_top_k": 3,
        "calibration_questions": 24,
        "golden_accepted": int(best["golden_answered"]),
        "oos_refused": int(best["oos_refused"]),
        "combined_accuracy": float(best["combined_accuracy"]),
        "selection_rule": "maximum_correct_then_lower_threshold",
    }

def generate_report(scores, sweep, config):
    threshold = config["threshold"]

    decisions = scores.copy()

    decisions["decision"] = decisions[
        "top_similarity"
    ].map(
        lambda score: (
            "proceed"
            if score >= threshold
            else "refuse"
        )
    )

    decisions["correct"] = (
        (
            (decisions["scope"] == "in_scope")
            & (decisions["decision"] == "proceed")
        )
        |
        (
            (decisions["scope"] == "out_of_scope")
            & (decisions["decision"] == "refuse")
        )
    )

    errors = decisions.loc[
        ~decisions["correct"]
    ]

    distribution = (
        scores.groupby("type")["top_similarity"]
        .agg(["count", "min", "mean", "max"])
        .reset_index()
    )

    sections = [
        "- Selected retriever: hybrid with cross-encoder reranking.",
        "- Context size: three policy documents.",
        "- Grounded prompt: `prompts/rag_answer.txt`.",
        "- Public answer function: `app.assistant.answer(question)`.",
        "- Gate score: maximum dense cosine similarity.",
        f"- Selected threshold: {threshold:.2f}.",
        "- Comparison rule: similarity >= threshold.",
        "- Language model fallback used: No.",

        "### Calibration dataset",

        "The calibration dataset contains 16 golden "
        "questions and eight out-of-scope questions, "
        "including four near-domain and four far-domain "
        "questions.",

        markdown_table(distribution),

        "### Per-question similarity scores",

        markdown_table(
            decisions[
                [
                    "question_id",
                    "question",
                    "type",
                    "top_doc_id",
                    "top_similarity",
                    "decision",
                ]
            ]
        ),

        "### Threshold sweep",

        markdown_table(sweep),

        "The golden_answered column represents questions "
        "accepted by the similarity gate, not necessarily "
        "correctly answered by the language model.",

        "### Selected threshold",

        f"The selected threshold is {threshold:.2f}, "
        f"with combined calibration accuracy of "
        f"{config['combined_accuracy']:.2%}. "
        "The selection rule maximises the combined correct "
        "decision count and prefers the lower threshold "
        "when multiple candidates tie.",

        "Lower thresholds preserve more genuine support "
        "questions but accept more unsupported questions. "
        "Higher thresholds improve out-of-scope refusal "
        "at the expense of incorrectly rejecting some "
        "answerable questions.",

        "### Threshold classification errors",

        markdown_table(
            errors[
                [
                    "question_id",
                    "question",
                    "type",
                    "top_similarity",
                    "decision",
                ]
            ]
        ),

        "### Refusal verification",

        "Questions below the selected threshold receive "
        "the exact refusal message without invoking the "
        "reranker or language model. This behaviour was "
        "verified using unittest.mock and an actual "
        "below-threshold question.",

        "> I don't have information about that. "
        "Please contact support.",
    ]

    sections.extend([
        "### Grounded generation smoke test",

        "Seven end-to-end smoke tests were executed. "
        "The similarity gate correctly refused the "
        "far-domain question without generation. "
        "The gift-card policy question was answered "
        "correctly. However, the model unnecessarily "
        "refused the payment-reversal and cash-on-delivery "
        "questions despite retrieving the correct policies.",

        "The allergy response reversed the direction "
        "of notification while retaining the cross-contact "
        "caveat. The missing-item question incorrectly "
        "applied a cancellation policy because the expected "
        "document was absent from the retrieved context.",

        "The unsupported address-change question passed "
        "the similarity gate and produced an invented "
        "procedure. This demonstrates that the grounded "
        "prompt does not guarantee factual grounding.",

        "### Controlled prompt comparison",

        "A simplified alternative prompt was compared "
        "with the original prompt using six additional "
        "development questions and identical manually "
        "selected contexts. Four questions were answerable "
        "from the supplied context and two were unsupported.",

        "The alternative improved the cash-on-delivery "
        "answer and showed better abstention on an "
        "unsupported rider-selection question. However, "
        "it introduced unnecessary refusals and incorrectly "
        "claimed that explicitly stated allergy notification "
        "information was absent from the context.",

        "The original prompt was retained because the "
        "alternative did not demonstrate a consistent "
        "overall improvement.",

        "### Limitations",

        "The threshold achieved its measured accuracy "
        "on the calibration set rather than an independent "
        "test set. Near-domain unsupported questions can "
        "have higher similarity scores than genuine "
        "support questions.",

        "The small local language model exhibits "
        "unnecessary refusals, semantic distortions, "
        "numerical errors and unsupported generation. "
        "These limitations will be evaluated systematically "
        "in D6.",

        "Several golden questions were inspected during "
        "development. Consequently, the later golden-set "
        "evaluation should not be interpreted as a fully "
        "independent generalisation test.",

        "Combined peak process RSS during the integrated "
        "three-model smoke test was 2.085 GiB on an "
        "8 GiB Apple Silicon machine. This is process "
        "memory rather than total system memory.",
    ])

    update_report_section(
        REPORT_PATH,
        "## D4 - Grounded Answers and Threshold Guardrail",
        "\n\n".join(sections),
    )

def main():
    scores = measure_similarity()

    sweep = evaluate_thresholds(scores)

    config = select_threshold(sweep)

    scores.to_csv(
        SCORES_PATH,
        index=False,
    )

    CONFIG_PATH.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )

    generate_report(
        scores,
        sweep,
        config,
    )

    print("Calibration questions:", len(scores))

    print("\nThreshold sweep:")
    print(sweep.to_string(index=False))

    print("\nSelected configuration:")
    print(json.dumps(config, indent=2))

    print("\nReport:", REPORT_PATH)


if __name__ == "__main__":
    main()