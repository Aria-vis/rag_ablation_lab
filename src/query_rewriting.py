import re

from src.llm_client import generate_text, record_llm_fallback
from src.prompts import (
    DECOMPOSITION_PROMPT,
    HYDE_PROMPT,
    MULTI_QUERY_PROMPT,
    STEP_BACK_PROMPT,
)

PREFIX_PATTERN = re.compile(r"^\s*(?:[-*•+]+\s+|\(?\d+\s*[.):\-]\s+)")
LABEL_PATTERN = re.compile(
    r"^(?:general question|step[- ]?back question|sub[- ]?question\s*\d*|question|rewrite\s*\d*)\s*:\s*",
    re.IGNORECASE,
)
PREAMBLE_PATTERN = re.compile(
    r"^(?:here\s+(?:are|is)|sure|certainly|below\s+are|the\s+following)\b.*:\s*$",
    re.IGNORECASE,
)


def clean_line(line: str) -> str:
    cleaned = line.strip()
    if not cleaned or cleaned.startswith("```"):
        return ""
    if PREAMBLE_PATTERN.match(cleaned):
        return ""

    while True:
        stripped = PREFIX_PATTERN.sub("", cleaned).strip()
        if stripped == cleaned:
            break
        cleaned = stripped

    cleaned = LABEL_PATTERN.sub("", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    if not any(ch.isalnum() for ch in cleaned):
        return ""
    return cleaned


def parse_line_list(raw_text: str, max_items: int, exclude_text: str = "") -> list[str]:
    """Parse newline-separated LLM output into unique cleaned strings."""
    items: list[str] = []
    seen: set[str] = set()
    if exclude_text.strip():
        seen.add(exclude_text.strip().casefold())

    for raw_line in raw_text.splitlines():
        cleaned = clean_line(raw_line)
        if not cleaned:
            continue

        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        items.append(cleaned)

        if len(items) >= max_items:
            break

    return items


def generate_query_variants(query_text: str, config: dict) -> list[str]:
    """Generate query rewrites or fall back to the original query."""
    num_variants = int(config.get("num_query_variants", 4))
    prompt = MULTI_QUERY_PROMPT.format(num_variants=num_variants, query_text=query_text)
    raw_text = generate_text(prompt, config)
    if raw_text is None:
        return [query_text]

    variants = parse_line_list(raw_text, max_items=num_variants, exclude_text=query_text)
    if not variants:
        record_llm_fallback()
        return [query_text]
    return variants


def generate_hypothetical_passage(query_text: str, config: dict) -> str:
    """Generate a hypothetical passage for HyDE or fall back to the original query."""
    prompt = HYDE_PROMPT.format(query_text=query_text)
    raw_text = generate_text(prompt, config)
    if raw_text is None:
        return query_text

    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip()
        and not line.strip().startswith("```")
        and not PREAMBLE_PATTERN.match(line.strip())
    ]
    passage = " ".join(lines).strip()
    passage = re.sub(r"^passage\s*:\s*", "", passage, flags=re.IGNORECASE).strip()
    if not passage:
        record_llm_fallback()
        return query_text
    return passage


def generate_step_back_question(query_text: str, config: dict) -> str:
    """Generate one broader step-back question or fall back to the original query."""
    prompt = STEP_BACK_PROMPT.format(query_text=query_text)
    raw_text = generate_text(prompt, config)
    if raw_text is None:
        return query_text

    questions = parse_line_list(raw_text, max_items=1)
    if not questions:
        record_llm_fallback()
        return query_text
    return questions[0]


def decompose_question(query_text: str, config: dict) -> list[str]:
    """Split a complex question into 2 to 4 sub-questions or fall back."""
    prompt = DECOMPOSITION_PROMPT.format(query_text=query_text)
    raw_text = generate_text(prompt, config)
    if raw_text is None:
        return [query_text]

    sub_questions = parse_line_list(raw_text, max_items=4)
    if not sub_questions:
        record_llm_fallback()
        return [query_text]
    return sub_questions


def dedupe_queries(query_text: str, extra_queries: list[str]) -> list[str]:
    """Combine the original query with unique non-empty generated queries."""
    combined = [query_text]
    seen = {query_text.strip().casefold()}
    for item in extra_queries:
        cleaned = item.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            combined.append(cleaned)
    return combined
