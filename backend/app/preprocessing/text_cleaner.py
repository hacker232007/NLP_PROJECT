"""
Text Preprocessing and Quality Inspection Module for TruthLens AI.

Handles:
- Configurable whitespace, HTML entity, URL, and control-character normalization
- Missing-value & empty-text detection without silent data loss
- Tokenizer-compatible input preparation preserving original text for explainability
- Dataset-level text length and linguistic signal statistics
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from typing import Any

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class TextPreprocessingConfig:
    unescape_html: bool = True
    normalize_whitespace: bool = True
    replace_urls: bool = True
    url_token: str = "[URL]"
    lowercase: bool = False
    max_tokens_estimate: int = 512
    min_char_length: int = 5


def handle_missing_text(raw_value: Any) -> tuple[str, bool]:
    """Detect missing / null / NaN text values explicitly rather than casting silently."""
    if raw_value is None:
        return "", True
    text = str(raw_value)
    if text.strip().lower() in ("", "nan", "null", "none", "n/a", "na"):
        return "", True
    return text, False


def clean_text(raw_text: str, config: TextPreprocessingConfig | None = None) -> str:
    """Normalize HTML entities, control characters, URLs, and whitespace while keeping original meaning."""
    cfg = config or TextPreprocessingConfig()
    text = raw_text or ""
    if cfg.unescape_html:
        text = html.unescape(text)
    text = CONTROL_CHARS_RE.sub(" ", text)
    text = text.replace("\u200b", " ").replace("\ufeff", " ")
    if cfg.replace_urls:
        text = URL_RE.sub(f" {cfg.url_token} ", text)
    if cfg.normalize_whitespace:
        text = WHITESPACE_RE.sub(" ", text).strip()
    if cfg.lowercase:
        text = text.lower()
    return text


def prepare_tokenizer_input(
    raw_text: Any,
    config: TextPreprocessingConfig | None = None,
) -> dict[str, Any]:
    """
    Prepare tokenizer-compatible input while preserving exact original_text for explainability.
    Can be reused directly by training pipelines (BERT, RoBERTa, DistilBERT, DeBERTa-v3, TF-IDF).
    """
    cfg = config or TextPreprocessingConfig()
    original, is_missing = handle_missing_text(raw_text)
    if is_missing:
        return {
            "valid": False,
            "is_missing": True,
            "is_empty": True,
            "original_text": "",
            "cleaned_text": "",
            "char_length": 0,
            "word_count": 0,
            "token_estimate": 0,
            "truncated": False,
        }

    cleaned = clean_text(original, cfg)
    words = [w for w in cleaned.split(" ") if w]
    # Subword tokenizers typically average ~1.3 tokens per whitespace word
    token_estimate = int(round(len(words) * 1.3))
    truncated = token_estimate > cfg.max_tokens_estimate

    return {
        "valid": len(cleaned) >= cfg.min_char_length and len(words) >= 1,
        "is_missing": False,
        "is_empty": len(cleaned) < cfg.min_char_length,
        "original_text": original.strip(),
        "cleaned_text": cleaned,
        "char_length": len(cleaned),
        "word_count": len(words),
        "token_estimate": min(token_estimate, cfg.max_tokens_estimate),
        "truncated": truncated,
    }


def compute_text_length_stats(texts: list[str]) -> dict[str, Any]:
    """Compute character and word length summary statistics over a corpus."""
    if not texts:
        return {
            "count": 0,
            "min_chars": 0,
            "max_chars": 0,
            "avg_chars": 0.0,
            "min_words": 0,
            "max_words": 0,
            "avg_words": 0.0,
        }
    char_lens = [len(t) for t in texts]
    word_lens = [len(t.split()) for t in texts]
    n = len(texts)
    return {
        "count": n,
        "min_chars": min(char_lens),
        "max_chars": max(char_lens),
        "avg_chars": round(sum(char_lens) / n, 1),
        "min_words": min(word_lens),
        "max_words": max(word_lens),
        "avg_words": round(sum(word_lens) / n, 1),
    }


def inspect_text_quality(raw_text: str) -> dict[str, Any]:
    """Validate text input and compute surface-level linguistic signals."""
    stripped = (raw_text or "").strip()
    cleaned = clean_text(stripped)
    words = [w for w in cleaned.split(" ") if w]
    char_count = len(stripped)
    word_count = len(words)
    url_count = len(URL_RE.findall(stripped))
    alpha_chars = [c for c in stripped if c.isalpha()]
    uppercase_ratio = (
        sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
        if alpha_chars
        else 0.0
    )
    exclamation_count = stripped.count("!")
    question_count = stripped.count("?")

    warnings: list[str] = []
    if word_count < 5:
        warnings.append("Very short input (< 5 words); semantic context is limited.")
    if uppercase_ratio > 0.35 and word_count >= 4:
        warnings.append("High uppercase ratio (> 35%).")
    if exclamation_count >= 3:
        warnings.append("Elevated exclamation density.")

    return {
        "valid": char_count >= 3 and word_count >= 1,
        "char_count": char_count,
        "word_count": word_count,
        "url_count": url_count,
        "uppercase_ratio": round(uppercase_ratio, 4),
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "cleaned_text": cleaned,
        "warnings": warnings,
    }
