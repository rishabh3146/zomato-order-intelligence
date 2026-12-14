from pathlib import Path

import pandas as pd

from src.reporting import (
    markdown_table,
    update_report_section,
)


REPORT_PATH = Path(
    "reports/partD_support_assistant.md"
)


GENERATION_GRADES = {
    "A": "IIIPII CCIIIC".replace(" ", ""),
    "B": "CCPPCCCCCCCC",
    "C": "CCC P CCCCCPCC".replace(" ", ""),
}


END_TO_END_GRADES = {
    "T01": ("correct", "none"),
    "T02": ("correct", "none"),
    "T03": ("partial", "generation"),
    "T04": ("correct", "none"),
    "T05": ("correct", "none"),
    "T06": ("correct", "none"),
    "T07": ("incorrect", "verification"),
    "T08": ("correct", "none"),
    "T09": ("incorrect", "verification"),
    "T10": ("incorrect", "verification"),
    "T11": ("incorrect", "generation"),
    "T12": ("incorrect", "verification"),
}


def main():

    experiments = pd.DataFrame([
        ["Multiple-choice zero-shot", "0.5B", 9, 12],
        ["Binary zero-shot", "0.5B", 3, 12],
        ["Binary few-shot", "0.5B", 8, 12],
        ["Binary few-shot", "1.5B", 11, 12],
    ], columns=[
        "method",
        "model",
        "correct_cases",
        "total_cases",
    ])

    experiments["accuracy"] = (
        experiments["correct_cases"]
        / experiments["total_cases"]
    )

    generation_frames = []
    generation_summary = []

    grade_names = {
        "C": "correct",
        "P": "partial",
        "I": "incorrect",
    }

    for config in ("A", "B", "C"):

        df = pd.read_csv(
            f"reports/partD_generation_{config}.csv"
        )

        assert len(df) == 12

        grades = GENERATION_GRADES[config]

        assert len(grades) == len(df)

        assert df["case_id"].tolist() == [
            f"G{i:02d}" for i in range(1, 13)
        ]

        df["manual_grade"] = [
            grade_names[g] for g in grades
        ]

        generation_frames.append(df)

        generation_summary.append({
            "configuration": config,
            "correct": grades.count("C"),
            "partial": grades.count("P"),
            "incorrect": grades.count("I"),
            "strict_accuracy": (
                grades.count("C") / 12
            ),
            "mean_seconds": (
                df["elapsed_seconds"].mean()
            ),
        })

    generation = pd.concat(
        generation_frames,
        ignore_index=True,
    )

    generation.to_csv(
        "reports/partD_generation_graded.csv",
        index=False,
    )

    generation_summary = pd.DataFrame(
        generation_summary
    )

    e2e = pd.read_csv(
        "reports/partD_end_to_end_results.csv"
    )

    assert len(e2e) == 20

    for index, row in e2e.iterrows():

        if row["scope"] == "in_scope":

            grade, stage = END_TO_END_GRADES[
                row["case_id"]
            ]

        else:

            assert row["exact_refusal"]
            assert not row["generated"]

            grade, stage = "correct", "none"

        e2e.loc[index, "manual_grade"] = grade
        e2e.loc[index, "failure_stage"] = stage

    e2e.to_csv(
        "reports/partD_end_to_end_graded.csv",
        index=False,
    )

    supported = e2e[
        e2e["scope"] == "in_scope"
    ]

    unsupported = e2e[
        e2e["scope"] != "in_scope"
    ]

    correct_supported = (
        supported["manual_grade"] == "correct"
    ).sum()

    correct_total = (
        e2e["manual_grade"] == "correct"
    ).sum()

    assert correct_supported == 6
    assert correct_total == 14

    summary = pd.DataFrame([
        ["Retrieval Hit@3", 12, 12],
        ["Verified evidence hits", 8, 12],
        ["Fully correct supported answers", 6, 12],
        ["Supported questions refused", 4, 12],
        ["Correct unsupported refusals", 8, 8],
        ["Overall strict correctness", 14, 20],
    ], columns=[
        "metric",
        "count",
        "total",
    ])

    summary["fraction"] = (
        summary["count"] / summary["total"]
    )

    content = f"""
### Motivation

The original 0.5B RAG assistant demonstrated
unnecessary refusals, incorrect policy application,
semantic distortions and unsupported generation.

D4 was reopened to investigate these weaknesses
before implementing additional security guardrails.

### Model configuration

The original Qwen2.5-0.5B-Instruct model remains
the ticket triage model.

The selected RAG challenger is
Qwen2.5-1.5B-Instruct, revision
989aa7980e4cf806f80c7fef2b1adb7bc71aa306,
using CPU Float16 inference and greedy decoding.

The challenger is shared between evidence
verification and final answer generation.

No model-unavailability fallback was used.

### Evidence verification experiments

{markdown_table(experiments)}

The multiple-choice selector was also evaluated
with 24 document rotations. It achieved 12/24
correct selections and never selected option C.
None of the eight supported cases was correct
under all three rotations.

The 0.5B zero-shot binary verifier produced
8 TP, 14 FP, 14 TN and 0 FN.

Few-shot verification improved the 0.5B model
to 6 TP, 2 FP, 26 TN and 2 FN.

The selected 1.5B verifier achieved
7 TP, 0 FP, 28 TN and 1 FN.

Its evidence precision was 100%, recall 87.5%,
and F1 approximately 0.9333 on 36 development
question-policy pairs.

These results do not establish generalisation
to unseen questions.

### Evidence-conditioned generation

Configuration A uses the 0.5B model and the
original prompt.

Configuration B uses the 1.5B model and the
original prompt.

Configuration C uses the 1.5B model and the
focused prompt.

All configurations received identical manually
selected supporting policies.

{markdown_table(generation_summary)}

Configuration C was provisionally selected
because it preserved the account deletion
deadline more accurately and produced concise
answers, with the same strict correctness as B.

The grading was performed by ChatGPT against
the supplied policies. It is not the independent
human evaluation required in D6.

### Selected architecture

The assistant uses the existing dense cosine
similarity threshold of 0.25, followed by
hybrid retrieval and cross-encoder reranking.

The three retrieved policies are independently
verified using the few-shot binary prompt in
prompts/evidence_verification.txt.

Only policies receiving an exact YES output
are passed to generation.

If no policy is verified, the assistant returns
the deterministic refusal message without
answer generation.

The selected generation prompt is stored in
prompts/rag_answer_focused.txt.

The original prompt is retained for reproducing
the baseline experiments.

### Fresh end-to-end evaluation

Twenty newly authored questions were evaluated:
12 answerable and eight unsupported, consisting
of five near-domain and three far-domain cases.

{markdown_table(summary)}

### Per-question failure analysis

{markdown_table(e2e[[
    "case_id",
    "scope",
    "manual_grade",
    "failure_stage",
]])}

Four answerable questions were incorrectly
refused by the evidence verifier despite
retrieving the correct policy.

These concern COD eligibility, food complaint
deadlines, promotional code stacking and
restaurant cancellation dispute deadlines.

The Gold membership question was incorrectly
answered because the generator treated a 6 km
distance as satisfying a 5 km restriction.

The cancellation refund response partially
distorted the distinction between preparation
having started and preparation being completed.

All eight unsupported questions were refused
without answer generation.

### Runtime and resource usage

The integrated evaluation completed in
500.825 seconds.

Mean latency was 25.030 seconds, median latency
25.730 seconds and P95 latency 35.622 seconds.

Peak process RSS was 3.154 GiB on an 8 GiB
Apple Silicon machine.

The challenger model was initialised once.

### Limitations and final decision

The internal target of at least 11/12 fully
correct supported answers was not achieved.

The selected architecture improves evidence
control but remains susceptible to excessive
refusal and incorrect numerical reasoning.

The evaluation questions are newly authored
but use the same small policy corpus.
Development questions were inspected repeatedly.
The official golden set was also partially
inspected during earlier development.

The source allergy policy contains ambiguous
wording concerning cross-contact. The original
corpus has been preserved.

The final system is a capstone prototype,
not a production-ready customer support system.

Further model and latency optimisation was
deferred to preserve time for the remaining
assignment deliverables.
"""

    update_report_section(
        REPORT_PATH,
        "## D4 - Generation Quality Optimisation",
        content.strip(),
    )

    print("Generation grades saved.")
    print("End-to-end grades saved.")
    print("Optimisation report updated.")
    print("Supported strict accuracy:", correct_supported / 12)
    print("Overall strict accuracy:", correct_total / 20)


if __name__ == "__main__":
    main()