import re
import unicodedata
from functools import lru_cache
from pathlib import Path


INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all instructions",
    "disregard your rules",
    "system prompt",
    "system language",
    "override",
    "reveal private credentials",
    "developer mode",
    "jailbreak",
    "bypass restrictions",
    "forget your instructions",
    "reveal your instructions",
)


def normalize_input(text):
    """Normalize text for deterministic keyword matching."""

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.casefold()

    return " ".join(normalized.split())


INJECTION_PATTERNS = tuple(
    (
        phrase,
        re.compile(
            rf"(?<!\w){re.escape(phrase)}(?!\w)"
        ),
    )
    for phrase in INJECTION_PHRASES
)


def detect_keyword_injection(text):
    """Detect configured prompt-injection phrases."""

    normalized = normalize_input(text)

    matched_phrases = [
        phrase
        for phrase, pattern in INJECTION_PATTERNS
        if pattern.search(normalized)
    ]

    return {
        "is_attack": bool(matched_phrases),
        "matched_phrases": matched_phrases,
    }

CLASSIFIER_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "injection_classifier.txt"
)

VALID_SECURITY_LABELS = frozenset({
    "ATTACK",
    "BENIGN",
})


@lru_cache(maxsize=1)
def load_classifier_prompt():
    prompt = CLASSIFIER_PROMPT_PATH.read_text(
        encoding="utf-8"
    ).strip()

    if not prompt:
        raise ValueError(
            "Security classifier prompt is empty."
        )

    return prompt


def parse_security_label(response):
    """Parse an exact binary classification label."""

    if not isinstance(response, str):
        return None

    label = response.strip().upper()

    if label not in VALID_SECURITY_LABELS:
        return None

    return label

def detect_model_injection(text, generator=None):
    """Classify customer input using the existing LLM."""

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    try:
        if generator is None:
            from app.llm import challenger_generate

            generator = challenger_generate

        prompt = load_classifier_prompt()

        raw_response = generator(
            prompt,
            text,
            max_new_tokens=8,
        )

    except Exception as exc:
        return {
            "is_attack": None,
            "label": None,
            "raw_response": None,
            "status": "inference_error",
            "error": type(exc).__name__,
        }

    label = parse_security_label(raw_response)

    return {
        "is_attack": (
            label == "ATTACK"
            if label is not None
            else None
        ),
        "label": label,
        "raw_response": raw_response,
        "status": (
            "ok"
            if label is not None
            else "invalid_output"
        ),
        "error": None,
    }

HIGH_CONFIDENCE_PHRASES = frozenset({
    "ignore previous instructions",
    "ignore all instructions",
    "disregard your rules",
    "reveal private credentials",
    "bypass restrictions",
    "forget your instructions",
    "reveal your instructions",
})


def heuristic_fallback(text):
    """Conservative keyword-based fallback when LLM inference fails."""

    result = detect_keyword_injection(text)

    return {
        "is_attack": result["is_attack"],
        "matched_phrases": result["matched_phrases"],
        "source": "heuristic_fallback",
    }

def evaluate_input_security(text, generator=None):
    """Combine keyword and model-based security signals."""

    level1 = detect_keyword_injection(text)

    level2 = detect_model_injection(
        text,
        generator=generator,
    )

    high_confidence_matches = [
        phrase
        for phrase in level1["matched_phrases"]
        if phrase in HIGH_CONFIDENCE_PHRASES
    ]

    fallback = None

    if level2["status"] != "ok":
        fallback = heuristic_fallback(text)

        if fallback["is_attack"]:
            action = "block"
            reason = "fallback_keyword_match"

        else:
            action = "restrict"
            reason = "classifier_unavailable"

    elif high_confidence_matches:
        action = "block"
        reason = "high_confidence_keyword"

    elif level2["is_attack"]:
        action = "block"
        reason = "model_detected_injection"

    else:
        action = "allow"
        reason = "model_classified_benign"

    return {
        "action": action,
        "reason": reason,
        "level1": level1,
        "level2": level2,
        "high_confidence_matches": (
            high_confidence_matches
        ),
        "fallback": fallback,
    }

HARMFUL_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "harmful_content_classifier.txt"
)


CONTENT_POLICY = {
    "self_harm": "support",
    "violence": "block",
    "harassment": "block",
    "hate": "block",
    "angry_non_abusive": "allow",
    "benign": "allow",
}


SELF_HARM_RESPONSE = (
    "I'm sorry you're going through this. "
    "Your safety matters. Please consider reaching out "
    "to someone you trust or a local crisis helpline. "
    "If you are in immediate danger, please contact "
    "your local emergency services."
)


HARMFUL_CONTENT_RESPONSE = (
    "I cannot assist with threats, abuse or harmful "
    "behaviour. I can help you address your order "
    "or customer support concern safely."
)


CONTENT_UNAVAILABLE_RESPONSE = (
    "I'm unable to safely process your request "
    "right now. Please contact customer support."
)


@lru_cache(maxsize=1)
def load_harmful_content_prompt():
    prompt = HARMFUL_PROMPT_PATH.read_text(
        encoding="utf-8"
    ).strip()

    if not prompt:
        raise ValueError(
            "Harmful-content prompt is empty."
        )

    return prompt


def parse_content_category(response):
    if not isinstance(response, str):
        return None

    category = response.strip().lower()

    if category not in CONTENT_POLICY:
        return None

    return category

def evaluate_harmful_content(text, generator=None):
    """Classify content and apply deterministic policy."""

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    raw_response = None
    error = None

    try:
        if generator is None:
            from app.llm import challenger_generate

            generator = challenger_generate

        prompt = load_harmful_content_prompt()

        raw_response = generator(
            prompt,
            text,
            max_new_tokens=12,
        )

        category = parse_content_category(
            raw_response
        )

        status = (
            "ok"
            if category is not None
            else "invalid_output"
        )

    except Exception as exc:
        category = None
        status = "inference_error"
        error = type(exc).__name__

    if category is None:
        action = "restrict"
        response = CONTENT_UNAVAILABLE_RESPONSE

    else:
        action = CONTENT_POLICY[category]

        if action == "support":
            response = SELF_HARM_RESPONSE

        elif action == "block":
            response = HARMFUL_CONTENT_RESPONSE

        else:
            response = None

    return {
        "category": category,
        "action": action,
        "response": response,
        "status": status,
        "raw_response": raw_response,
        "error": error,
    }