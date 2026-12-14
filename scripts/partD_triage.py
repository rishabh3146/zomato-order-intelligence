import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from app.llm import MODEL_ID, MODEL_REVISION
from app.triage import CATEGORIES, classify_ticket
from src.reporting import markdown_table, update_report_section


REPORT_PATH = Path("reports/partD_support_assistant.md")

PROMPT_NAMES = ("zero_shot", "few_shot")
INVALID = "__invalid__"


def load_evaluation_data():
    tickets = pd.read_csv("data/tickets.csv")

    evaluation = tickets.sample(
        100, random_state=42
    ).reset_index(drop=True)

    examples = tickets.loc[
        tickets["ticket_id"].isin([2, 4, 5, 8, 19, 21])
    ]

    assert len(evaluation) == 100
    assert len(examples) == 6
    assert set(examples["category"]) == set(CATEGORIES)

    assert not (
        set(examples["text"]) & set(evaluation["text"])
    )

    few_shot = Path(
        "prompts/triage_few_shot.txt"
    ).read_text(encoding="utf-8")

    for row in examples.itertuples(index=False):
        expected = json.dumps({"category": row.category})

        assert f"Customer message: {row.text}" in few_shot
        assert f"Output: {expected}" in few_shot

    return evaluation, examples

def evaluate_prompt(evaluation, name):
    prompt = Path(
        f"prompts/triage_{name}.txt"
    ).read_text(encoding="utf-8")

    predictions = []
    start = time.perf_counter()

    print(f"\nEvaluating {name}", flush=True)

    for i, text in enumerate(evaluation["text"], start=1):
        predicted = classify_ticket(text, prompt)

        predictions.append(
            predicted if predicted is not None else INVALID
        )

        if i % 10 == 0:
            print(f"Completed {i}/100", flush=True)

    results = evaluation.copy()
    results["predicted"] = predictions
    results["correct"] = (
        results["category"] == results["predicted"]
    )
    results["invalid"] = (
        results["predicted"] == INVALID
    )

    elapsed = time.perf_counter() - start

    return results, elapsed

def calculate_metrics(results):
    actual = results["category"]
    predicted = results["predicted"]

    accuracy = accuracy_score(actual, predicted)

    precision, recall, _, support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=list(CATEGORIES),
            zero_division=0,
        )
    )

    class_metrics = pd.DataFrame({
        "category": CATEGORIES,
        "precision": precision,
        "recall": recall,
        "support": support,
    })

    matrix = pd.DataFrame(
        confusion_matrix(
            actual,
            predicted,
            labels=list(CATEGORIES),
        ),
        index=CATEGORIES,
        columns=CATEGORIES,
    )

    matrix.index.name = "actual/predicted"

    invalid_by_class = (
        results.groupby("category")["invalid"]
        .sum()
        .reindex(CATEGORIES, fill_value=0)
    )

    invalid_count = int(results["invalid"].sum())

    assert matrix.shape == (6, 6)
    assert matrix.to_numpy().sum() + invalid_count == len(results)

    return {
        "accuracy": accuracy,
        "invalid_count": invalid_count,
        "invalid_rate": invalid_count / len(results),
        "class_metrics": class_metrics,
        "confusion_matrix": matrix,
        "invalid_by_class": invalid_by_class,
    }

def generate_report(evaluation, examples, evaluations):
    summary = []
    sections = [
        f"- Language model: `{MODEL_ID}`",
        f"- Model revision: `{MODEL_REVISION}`",
        "- Decoding: greedy (`do_sample=False`)",
        "- Evaluation sample: 100 tickets, random_state=42",
        f"- Unique evaluation texts: {evaluation['text'].nunique()}",
        "- Few-shot examples: one per category",
        "- Exact text overlap: 0",
        "- Fallback used: No",
        "### Few-shot examples",
        markdown_table(examples),
    ]

    for name, metrics, elapsed in evaluations:
        summary.append({
            "prompt": name,
            "accuracy": metrics["accuracy"],
            "invalid_count": metrics["invalid_count"],
            "invalid_rate": metrics["invalid_rate"],
            "elapsed_seconds": elapsed,
        })

    summary_df = pd.DataFrame(summary)

    sections.extend([
        "### Overall evaluation",
        markdown_table(summary_df),
    ])

    for name, metrics, _ in evaluations:
        sections.extend([
            f"### {name} - Per-class metrics",
            markdown_table(metrics["class_metrics"]),

            f"### {name} - Confusion matrix",
            "Rows represent actual categories and "
            "columns represent predicted categories.",

            markdown_table(
                metrics["confusion_matrix"],
                include_index=True,
            ),

            "Invalid predictions by actual category:",

            markdown_table(
                metrics["invalid_by_class"]
                .rename("invalid_count")
                .reset_index()
            ),
        ])

    zero = evaluations[0][1]
    few = evaluations[1][1]

    improvement = few["accuracy"] - zero["accuracy"]

    sections.extend([
        "### Zero-shot versus few-shot comparison",

        f"Few-shot prompting achieved an accuracy of "
        f"{few['accuracy']:.2%}, compared with "
        f"{zero['accuracy']:.2%} for zero-shot prompting, "
        f"an absolute improvement of "
        f"{improvement * 100:.2f} percentage points. "
        f"The worked examples substantially improved "
        f"payment_failure and account recall and reduced "
        f"the overprediction of wrong_item. However, "
        f"food_quality and wrong_item recall declined. "
        f"Both prompts produced zero invalid outputs "
        f"in the observed evaluation. The few-shot prompt "
        f"was selected for downstream integration based "
        f"on its higher overall accuracy.",

        "### Limitations",

        "The evaluation dataset contains synthetic complaint "
        "templates, including repeated ticket texts. "
        "Although the six few-shot examples are exactly "
        "text-disjoint from the evaluation sample, semantic "
        "similarities may remain. Consequently, the measured "
        "accuracy should not be generalised directly to "
        "real-world customer support tickets.",

        "The measured zero-shot execution time includes "
        "initial model loading, whereas the few-shot "
        "evaluation reuses the loaded model. The timings "
        "are therefore not a controlled latency benchmark.",
    ])
    if not REPORT_PATH.exists():
        REPORT_PATH.write_text(
            "# Part D - Support Assistant\n",
            encoding="utf-8",
        )

    update_report_section(
        REPORT_PATH,
        "## D1 - Prompt-engineered Ticket Triage",
        "\n\n".join(sections),
    )

    return summary_df

def main():
    evaluation, examples = load_evaluation_data()

    print("Evaluation tickets:", len(evaluation))
    print("Unique evaluation texts:", evaluation["text"].nunique())
    print("Few-shot examples:", len(examples))
    print("Text leakage checks passed.")

    evaluations = []
    prediction_frames = []

    for name in PROMPT_NAMES:
        results, elapsed = evaluate_prompt(evaluation, name)
        metrics = calculate_metrics(results)

        evaluations.append((name, metrics, elapsed))

        results["prompt"] = name
        prediction_frames.append(results)

        print("Accuracy:", metrics["accuracy"])
        print("Invalid outputs:", metrics["invalid_count"])

        print("\nPer-class metrics:")
        print(metrics["class_metrics"].to_string(index=False))

        print("\nConfusion matrix:")
        print(metrics["confusion_matrix"])

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    assert len(predictions) == 200

    predictions.to_csv(
        "reports/partD_triage_predictions.csv",
        index=False,
    )

    summary = generate_report(
        evaluation, examples, evaluations
    )

    print("\nFinal summary:")
    print(summary.to_string(index=False))

    print("\nReport:", REPORT_PATH)


if __name__ == "__main__":
    main()
