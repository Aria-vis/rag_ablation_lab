import re

TOKEN_PATTERN = re.compile(r"\w+")


def tokenize_text(text: str) -> list[str]:
    """Lowercase text and split into regex word tokens."""
    if not text:
        return []
    return TOKEN_PATTERN.findall(text.lower())
