import os
import re
from functools import lru_cache
from pathlib import Path

from app.llm import challenger_generate


PROMPT_PATH = Path(
    "prompts/evidence_verification.txt"
)

SHORT_VERIFICATION_PROMPT = """
You select evidence for customer support.

Decide whether the policy contains enough information
to answer the customer's question.

An answer can be positive or negative.
A restriction, prohibition, price limit, distance limit
or expired deadline can provide sufficient evidence.

Judge whether an answer is possible, not whether
the customer qualifies.

Related information alone is insufficient.
Do not assume facts absent from the policy.

Return exactly YES if answerable.
Otherwise return NO.
""".strip()


JOINT_VERIFICATION_PROMPT = """
You select evidence for customer support.

Identify the single policy that most directly
contains sufficient information to answer
the customer's question.

A negative answer is still an answer.
Restrictions, prohibitions and expired deadlines
can provide sufficient evidence.

Judge answerability, not customer eligibility.

Reject merely related policies that do not answer
the specific question.

Evaluate all policies regardless of their order.

Return only the number of the best sufficient
policy, or NONE if no policy is sufficient.

Do not explain.
""".strip()

@lru_cache(maxsize=1)
def load_verification_prompt():

    return PROMPT_PATH.read_text(
        encoding="utf-8"
    ).strip()


def verify_policy(
    question,
    policy_text,
    system_prompt=None,
):

    user_text = (
        f"Policy:\n{policy_text}\n\n"
        f"Customer question:\n{question}\n\n"
        "Does the policy answer the question?"
    )

    raw = challenger_generate(
        (
            load_verification_prompt()
            if system_prompt is None
            else system_prompt
        ),
        user_text,
        max_new_tokens=8,
    ).strip()

    return {
        "raw_output": raw,
        "valid": raw in {"YES", "NO"},
        "accepted": raw == "YES",
    }


def verify_independent(
    question,
    candidates,
    system_prompt=None,
):

    verified = []
    decisions = []

    for candidate in candidates:

        decision = verify_policy(
            question,
            candidate["text"],
            system_prompt=system_prompt,
        )

        decisions.append({
            "doc_id": candidate["doc_id"],
            **decision,
        })

        if decision["accepted"]:
            verified.append(candidate)

    return verified, decisions

def parse_joint_selection(raw, candidate_count):

    raw = raw.strip()

    if raw == "NONE":
        return None, True

    match = re.fullmatch(
        r"(?:Policy )?([1-9]\d*)",
        raw,
    )

    if not match:
        return None, False

    index = int(match.group(1))

    if not 1 <= index <= candidate_count:
        return None, False

    return index - 1, True

def verify_joint(question, candidates):

    if not candidates:
        return [], []

    context = "\n\n".join(
        f"Policy {i}:\n{candidate['text']}"
        for i, candidate in enumerate(
            candidates,
            start=1,
        )
    )

    user_text = (
        f"{context}\n\n"
        f"Customer question:\n{question}\n\n"
        "Which policies contain sufficient evidence?"
    )

    raw = challenger_generate(
        JOINT_VERIFICATION_PROMPT,
        user_text,
        max_new_tokens=8,
    ).strip()

    selected_index, valid = parse_joint_selection(
        raw,
        len(candidates),
    )

    verified = []
    decisions = []

    for index, candidate in enumerate(candidates):

        accepted = (
            valid and index == selected_index
        )

        decisions.append({
            "doc_id": candidate["doc_id"],
            "raw_output": raw,
            "valid": valid,
            "accepted": accepted,
            "method": "joint",
        })

        if accepted:
            verified.append(candidate)

    return verified, decisions

def verify_hybrid(question, candidates):

    if not candidates:
        return [], []

    verified, joint_decisions = verify_joint(
        question,
        candidates,
    )

    if verified:
        return verified, joint_decisions

    verified, decisions = verify_independent(
        question,
        candidates,
        system_prompt=SHORT_VERIFICATION_PROMPT,
    )

    all_valid = all(
        decision["valid"]
        for decision in decisions
    )

    if not all_valid:
        verified = []

    for decision, joint in zip(
        decisions,
        joint_decisions,
    ):

        decision["method"] = "independent_fallback"
        decision["joint_raw_output"] = joint["raw_output"]
        decision["joint_valid"] = joint["valid"]
        decision["fallback_valid"] = all_valid

        if not all_valid:
            decision["accepted"] = False

    return verified, decisions

def verify_evidence(question, candidates):

    mode = os.environ.get(
        "ZOMATO_VERIFIER",
        "hybrid",
    ).strip().lower()

    if mode == "original":
        return verify_independent(
            question,
            candidates,
        )

    if mode == "hybrid":
        return verify_hybrid(
            question,
            candidates,
        )

    raise ValueError(
        f"Unsupported verifier: {mode!r}. "
        "Expected original or hybrid."
    )