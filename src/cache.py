import hashlib
import json
import sqlite3
import time
from pathlib import Path

INITIALIZED_CACHE_PATHS: set[Path] = set()


def make_cache_key(model_name: str, prompt: str, settings: dict) -> str:
    """Build a deterministic SHA-256 key from model, prompt, and settings."""
    payload = {
        "model_name": model_name,
        "prompt": prompt,
        "settings": settings,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def ensure_cache_table(cache_path: Path) -> Path:
    """Create the sqlite cache file and table if not initialized yet."""
    resolved = cache_path.resolve()
    if resolved in INITIALIZED_CACHE_PATHS and resolved.exists():
        return resolved

    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved, timeout=30.0)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                prompt TEXT NOT NULL,
                settings_json TEXT NOT NULL,
                response_text TEXT NOT NULL,
                generation_seconds REAL NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    INITIALIZED_CACHE_PATHS.add(resolved)
    return resolved


def get_cached_response(cache_path: Path, cache_key: str) -> dict | None:
    """Fetch a cached LLM entry by key, or return None if missing."""
    resolved = ensure_cache_table(cache_path)
    conn = sqlite3.connect(resolved, timeout=30.0)
    try:
        cursor = conn.execute(
            """
            SELECT response_text, generation_seconds, prompt_tokens, completion_tokens
            FROM llm_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        )
        row = cursor.fetchone()
    finally:
        conn.close()

    if row is None:
        return None

    return {
        "response_text": row[0],
        "generation_seconds": float(row[1]),
        "prompt_tokens": int(row[2]),
        "completion_tokens": int(row[3]),
    }


def save_cached_response(
    cache_path: Path,
    cache_key: str,
    model_name: str,
    prompt: str,
    settings: dict,
    response_text: str,
    generation_seconds: float,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    """Store an LLM response and its timing/token metadata in SQLite."""
    resolved = ensure_cache_table(cache_path)
    conn = sqlite3.connect(resolved, timeout=30.0)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO llm_cache (
                cache_key,
                model_name,
                prompt,
                settings_json,
                response_text,
                generation_seconds,
                prompt_tokens,
                completion_tokens,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                model_name,
                prompt,
                json.dumps(settings, sort_keys=True, ensure_ascii=False),
                response_text,
                float(generation_seconds),
                int(prompt_tokens),
                int(completion_tokens),
                time.time(),
            ),
        )
        conn.commit()
    finally:
        conn.close()
