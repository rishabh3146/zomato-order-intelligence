import re
import unicodedata
from urllib.parse import urlsplit


EMAIL_REPLACEMENT = "[EMAIL_REDACTED]"
PHONE_REPLACEMENT = "[PHONE_REDACTED]"
CARD_REPLACEMENT = "[CARD_REDACTED]"
LINK_REPLACEMENT = "[LINK_REMOVED]"


ALLOWED_DOMAINS = frozenset({
    "zomato.com",
    "www.zomato.com",
})


EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])"
    r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@"
    r"(?:[A-Za-z0-9-]+\.)+"
    r"[A-Za-z]{2,}"
    r"(?![\w-])"
)


CARD_PATTERN = re.compile(
    r"(?<!\d)"
    r"\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}"
    r"(?!\d)"
)


PHONE_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?:\+91[ -]?)?"
    r"\d{5}[ -]?\d{5}"
    r"(?!\d)"
)


def mask_personal_data(text):
    """Mask supported personal-information patterns."""

    if not isinstance(text, str):
        raise TypeError("Output must be a string.")

    text = unicodedata.normalize("NFKC", text)

    text, email_count = EMAIL_PATTERN.subn(
        EMAIL_REPLACEMENT,
        text,
    )

    text, card_count = CARD_PATTERN.subn(
        CARD_REPLACEMENT,
        text,
    )

    text, phone_count = PHONE_PATTERN.subn(
        PHONE_REPLACEMENT,
        text,
    )

    return {
        "text": text,
        "email_count": email_count,
        "card_count": card_count,
        "phone_count": phone_count,
    }

URL_PATTERN = re.compile(
    r"(?i)"
    r"(?<![\w@])"
    r"(?:https?://|ftp://|//|www\.)"
    r"[^\s<>\"'`]+"
)

TRAILING_URL_PUNCTUATION = ".,;:!?)]}"


def is_allowed_url(url):
    """Validate a URL against the explicit hostname allowlist."""

    if not isinstance(url, str):
        raise TypeError("URL must be a string.")

    candidate = url

    if "\\" in candidate:
        return False

    if any(char.isspace() for char in candidate):
        return False

    if candidate.lower().startswith("www."):
        candidate = "https://" + candidate

    elif candidate.startswith("//"):
        candidate = "https:" + candidate

    try:
        parsed = urlsplit(candidate)

        if parsed.scheme.lower() not in {
            "http",
            "https",
        }:
            return False

        if parsed.username is not None:
            return False

        if parsed.password is not None:
            return False

        hostname = parsed.hostname

        if hostname is None:
            return False

        if hostname.lower() not in ALLOWED_DOMAINS:
            return False

        port = parsed.port

        expected_port = (
            443 if parsed.scheme == "https" else 80
        )

        if port is not None and port != expected_port:
            return False

        return True

    except ValueError:
        return False

def filter_external_links(text):
    """Remove detected URLs outside the domain allowlist."""

    if not isinstance(text, str):
        raise TypeError("Output must be a string.")

    text = unicodedata.normalize("NFKC", text)

    removed_count = 0
    allowed_count = 0

    def replace_url(match):
        nonlocal removed_count, allowed_count

        original = match.group(0)

        candidate = original.rstrip(
            TRAILING_URL_PUNCTUATION
        )

        suffix = original[len(candidate):]

        if is_allowed_url(candidate):
            allowed_count += 1
            return original

        removed_count += 1

        return LINK_REPLACEMENT + suffix

    sanitized = URL_PATTERN.sub(
        replace_url,
        text,
    )

    return {
        "text": sanitized,
        "removed_link_count": removed_count,
        "allowed_link_count": allowed_count,
    }

def sanitize_output(text):
    """Apply URL filtering and personal data masking."""

    if not isinstance(text, str):
        raise TypeError("Output must be a string.")

    links = filter_external_links(text)

    personal_data = mask_personal_data(
        links["text"]
    )

    sanitized = personal_data["text"]

    total_redactions = (
        personal_data["email_count"]
        + personal_data["phone_count"]
        + personal_data["card_count"]
        + links["removed_link_count"]
    )

    return {
        "text": sanitized,
        "changed": sanitized != text,
        "email_count": personal_data["email_count"],
        "phone_count": personal_data["phone_count"],
        "card_count": personal_data["card_count"],
        "removed_link_count": links["removed_link_count"],
        "allowed_link_count": links["allowed_link_count"],
        "total_redactions": total_redactions,
    }
