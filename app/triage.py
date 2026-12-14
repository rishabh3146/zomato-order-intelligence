import json

from app.llm import generate


CATEGORIES = (
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
)


def parse_category(response):
    try:
        parsed = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(parsed, dict):
        return None

    if set(parsed) != {"category"}:
        return None

    category = parsed["category"]

    if not isinstance(category, str):
        return None

    if category not in CATEGORIES:
        return None

    return category


def classify_ticket(text, prompt):
    response = generate(
        prompt,
        text,
        max_new_tokens=32,
    )

    return parse_category(response)