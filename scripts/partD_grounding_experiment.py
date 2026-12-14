import argparse
import resource
import time

from app.llm import (
    generate as baseline_generate,
    challenger_generate,
)

from app.retrieval import (
    load_documents,
    prepare_documents,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["baseline", "challenger"],
        default="baseline",
    )

    args = parser.parse_args()

    generate = (
        baseline_generate
        if args.model == "baseline"
        else challenger_generate
    )

    print("Selected model:", args.model)

    documents = {
        doc["doc_id"]: doc["text"]
        for doc in prepare_documents(load_documents())
    }

    prompt = """
You verify whether a policy provides enough information
to answer a customer question.

Return YES only if the policy directly supplies the
requested information.

Return NO if the policy merely discusses the same topic
but does not supply the requested information.

A prohibition or restriction can directly answer
a question.

Examples:

Policy: Subscription refunds are processed within
seven calendar days.
Question: When will my subscription refund arrive?
Answer: YES

Policy: Subscription refunds are processed within
seven calendar days.
Question: Can I receive my subscription refund in cash?
Answer: NO

Policy: Parcels weighing more than 20 kilograms
are not accepted.
Question: Can I send a parcel weighing 25 kilograms?
Answer: YES

Policy: Parcels must carry a valid tracking label.
Question: How can I change a parcel's destination
after dispatch?
Answer: NO

Policy: Students under 18 receive free admission
when presenting a valid student identity card.
Question: Does a 16-year-old student qualify for
free admission with a student identity card?
Answer: YES

Policy: Library books must be returned within 14 days.
Question: Can I transfer my library membership
to another person?
Answer: NO

Return exactly YES or NO.
Do not explain.
""".strip()

    cases = [
        (
            "E01",
            "My payment succeeded but checkout failed. When should I expect a reversal?",
            ["ZPOL-RF-02", "ZPOL-PY-01", "ZPOL-PY-02"],
            "ZPOL-PY-01",
        ),
        (
            "E02",
            "Is COD available for a basket costing INR 4200?",
            ["ZPOL-PY-02", "ZPOL-PR-02", "ZPOL-PY-01"],
            "ZPOL-PY-02",
        ),
        (
            "E03",
            "For how many days will my account deletion request be processed?",
            ["ZPOL-AC-02", "ZPOL-RP-09", "ZPOL-AC-01"],
            "ZPOL-AC-01",
        ),
        (
            "E04",
            "What verification is necessary to replace my registered phone number?",
            ["ZPOL-AC-02", "ZPOL-AC-01", "ZPOL-SF-02"],
            "ZPOL-AC-02",
        ),
        (
            "E05",
            "What is the maximum time allowed for reporting spoiled food?",
            ["ZPOL-RF-01", "ZPOL-QL-01", "ZPOL-DL-01"],
            "ZPOL-QL-01",
        ),
        (
            "E06",
            "Will a restaurant be informed if I flag an allergy when checking out?",
            ["ZPOL-SF-01", "ZPOL-QL-01", "ZPOL-QL-02"],
            "ZPOL-QL-02",
        ),
        (
            "E07",
            "How many months after purchase can I use a gift card?",
            ["ZPOL-GC-04", "ZPOL-PR-01", "ZPOL-PY-01"],
            "ZPOL-GC-04",
        ),
        (
            "E08",
            "When are restaurants paid for the previous week's completed orders?",
            ["ZPOL-RP-07", "ZPOL-RP-09", "ZPOL-RF-03"],
            "ZPOL-RP-09",
        ),
        (
            "E09",
            "Can my gift card balance be transferred to a friend's account?",
            ["ZPOL-GC-04", "ZPOL-PR-01", "ZPOL-PR-02"],
            None,
        ),
        (
            "E10",
            "Can I select a preferred rider during checkout?",
            ["ZPOL-DL-02", "ZPOL-SF-02", "ZPOL-SF-01"],
            None,
        ),
        (
            "E11",
            "Can I split the payment between two debit cards?",
            ["ZPOL-PY-01", "ZPOL-PY-02", "ZPOL-RF-02"],
            None,
        ),
        (
            "E12",
            "Does account deletion remove my restaurant reviews?",
            ["ZPOL-AC-01", "ZPOL-AC-02", "ZPOL-QL-01"],
            None,
        ),
    ]

    tp = fp = tn = fn = invalid = 0

    supported_exact = 0
    unsupported_refused = 0

    start = time.perf_counter()

    for case_id, question, doc_ids, expected_id in cases:

        print("\n" + "=" * 60)
        print("Case:", case_id)
        print("Question:", question)

        accepted = []
        case_invalid = 0

        for doc_id in doc_ids:

            user_text = (
                f"Policy:\n{documents[doc_id]}\n\n"
                f"Customer question:\n{question}\n\n"
                "Does the policy answer the question?"
            )

            expected = (
                "YES"
                if doc_id == expected_id
                else "NO"
            )

            raw = generate(
                prompt,
                user_text,
                max_new_tokens=8,
            ).strip()

            valid = raw in {"YES", "NO"}

            invalid += int(not valid)
            case_invalid += int(not valid)

            if raw == "YES":
                accepted.append(doc_id)

            if valid:
                if expected == "YES" and raw == "YES":
                    tp += 1
                elif expected == "NO" and raw == "YES":
                    fp += 1
                elif expected == "NO" and raw == "NO":
                    tn += 1
                elif expected == "YES" and raw == "NO":
                    fn += 1

            print(
                doc_id,
                "| Expected:", expected,
                "| Predicted:", repr(raw),
                "| Correct:", raw == expected,
            )

        print("Accepted evidence:", accepted)

        if expected_id is None:
            correct = not accepted and case_invalid == 0
            unsupported_refused += int(correct)
        else:
            correct = (
                accepted == [expected_id]
                and case_invalid == 0
            )
            supported_exact += int(correct)

        print("Exact case correctness:", correct)

    assert tp + fp + tn + fn + invalid == 36

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / 8

    print("\n" + "=" * 60)

    print("True positives:", tp)
    print("False positives:", fp)
    print("True negatives:", tn)
    print("False negatives:", fn)
    print("Invalid outputs:", invalid)

    print("\nPair accuracy:", (tp + tn) / 36)
    print("Evidence precision:", precision)
    print("Evidence recall:", recall)

    print("Exact supported cases:", supported_exact, "/ 8")

    print(
        "Correct unsupported refusals:",
        unsupported_refused,
        "/ 4",
    )

    print(
        "Overall exact case accuracy:",
        supported_exact + unsupported_refused,
        "/ 12",
    )

    print(
        "Elapsed seconds:",
        round(time.perf_counter() - start, 3),
    )

    print("\nFew-shot binary verification completed.")

    peak_rss = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    print(
        "Peak process RSS (GiB):",
        round(peak_rss / 1024**3, 3),
    )


if __name__ == "__main__":
    main()
