from functools import lru_cache
from pathlib import Path

from app.llm import challenger_generate


PROMPT_PATH = Path(
    "prompts/evidence_verification.txt"
)


@lru_cache(maxsize=1)
def load_verification_prompt():

    return PROMPT_PATH.read_text(
        encoding="utf-8"
    ).strip()


def verify_policy(question, policy_text):

    user_text = (
        f"Policy:\n{policy_text}\n\n"
        f"Customer question:\n{question}\n\n"
        "Does the policy answer the question?"
    )

    raw = challenger_generate(
        load_verification_prompt(),
        user_text,
        max_new_tokens=8,
    ).strip()

    return {
        "raw_output": raw,
        "valid": raw in {"YES", "NO"},
        "accepted": raw == "YES",
    }


def verify_evidence(question, candidates):

    verified = []
    decisions = []

    for candidate in candidates:

        decision = verify_policy(
            question,
            candidate["text"],
        )

        decisions.append({
            "doc_id": candidate["doc_id"],
            **decision,
        })

        if decision["accepted"]:
            verified.append(candidate)

    return verified, decisions