"""Punjabi (Gurmukhi) headline preprocessing, normalization, tokenization & stopwords.

Designed for UCS551 Phase 2 (Task 2) with anti-source-bias safeguards:
  - Unicode NFC normalization (unifies composed vs. decomposed Gurmukhi nukta forms).
  - Strips zero-width characters, BOM, URLs, emails, HTML tags/entities.
  - Strips Jagbani social-share suffixes ('Facebook Tumblr Linkedin Twitter').
  - Removes pipe-delimited video metadata / publisher segments (e.g., '| Abp Sanjha')
    whenever a Gurmukhi headline segment exists, reducing video-title format bias.
  - Strips explicit publisher names (ABP Sanjha, TV9, Punjabi Tribune, etc.).
  - Strips generic section-label prefixes (e.g., 'Sports News:', 'Farming News:').
  - Removes Gurmukhi danda (।, ॥), punctuation, and standalone digits.
  - Tokenizes Gurmukhi (+ optional code-mixed ASCII) and removes curated stopwords.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import List, Tuple

GURMUKHI_CHAR_RE = re.compile(r"[\u0A00-\u0A7F]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
ZWSP_RE = re.compile(r"[\u200b]")
ZW_JOIN_RE = re.compile(r"[\u200c\u200d\ufeff\u00ad]")

# Jagbani social share links occasionally appended inside <a> text
SOCIAL_SHARE_RE = re.compile(
    r"(?:\.{2,}|…)?\s*Facebook\s+Tumblr\s+Linkedin\s+Twitter.*$", re.I
)

# Publisher branding mentions (English & Gurmukhi)
PUBLISHER_RE = re.compile(
    r"\b(?:abp\s*sanjha|abp\s*live|abp|sanjha|tv\s*9(?:\s*(?:punjabi|ਭਾਰਤਵਰਸ਼))?|"
    r"punjabi\s*tribune|jagbani|ptc\s*news|punjabi\s*jagran|news\s*18)\b"
    r"|ਟੀਵੀ\s*9(?:\s*ਭਾਰਤਵਰਸ਼)?|ਭਾਰਤਵਰਸ਼|ਪੰਜਾਬੀ\s*ਟ੍ਰਿਬਿਊਨ|ਜਗਬਾਣੀ|ਪੰਜਾਬੀ\s*ਜਾਗਰਣ|ਪੀਟੀਸੀ\s*ਨਿਊਜ਼|ਏਬੀਪੀ\s*ਸਾਂਝਾ",
    re.I,
)

# Explicit generic section prefixes that trivially leak labels
SECTION_PREFIX_RE = re.compile(
    r"^\s*(?:big\s+breaking\s+news|breaking\s+news|latest\s+news|"
    r"sports\s+news|agriculture\s+news|farming\s+news|business\s+news|"
    r"education\s+news|entertainment\s+news|politics\s+news|"
    r"kheti\s+kisani\s+samachar|good\s+news|live\s+updates?)\s*[:\-–—]\s*",
    re.I,
)

# Characters replaced by spaces: punctuation, danda, symbols, curly quotes, ellipses
PUNCT_AND_SYMBOLS_RE = re.compile(
    r"[।॥,;:!?\.\-\–—_\"'`‘’“”\(\)\[\]\{\}/\\|@#\$%\^&\*\+=<>~…•·]+"
)
DIGIT_TOKEN_RE = re.compile(r"^[0-9\u0A66-\u0A6F]+$")
WHITESPACE_RE = re.compile(r"\s+")

# Tokenizer keeps Gurmukhi words (with vowel signs/matras/nukta/bindi/tippi/addak) and ASCII words
TOKEN_RE = re.compile(r"[\u0A00-\u0A7F]+|[a-zA-Z]+")
GURMUKHI_TOKEN_RE = re.compile(r"[\u0A00-\u0A7F]+")

# Curated Punjabi (Gurmukhi) stopword list (deduplicated: 206 unique words)
PUNJABI_STOPWORDS = frozenset(
    {
        "ਹੈ", "ਹਨ", "ਸੀ", "ਸਨ", "ਹੋ", "ਹੋਇਆ", "ਹੋਈ", "ਹੋਏ", "ਹੋਣ", "ਹੋਵੇ", "ਹੁੰਦਾ",
        "ਹੁੰਦੀ", "ਹੁੰਦੇ", "ਹੋਵੇਗਾ", "ਹੋਵੇਗੀ", "ਹੋਣਗੇ", "ਗਿਆ", "ਗਈ", "ਗਏ", "ਜਾ", "ਜਾਂਦਾ",
        "ਜਾਂਦੀ", "ਜਾਂਦੇ", "ਜਾਵੇ", "ਜਾਵੇਗਾ", "ਜਾਵੇਗੀ", "ਜਾਣਗੇ", "ਕੀਤਾ", "ਕੀਤੀ", "ਕੀਤੇ",
        "ਕਰ", "ਕਰਨ", "ਕਰਨਾ", "ਕਰਦਾ", "ਕਰਦੀ", "ਕਰਦੇ", "ਕਰੇਗਾ", "ਕਰੇਗੀ", "ਕਰਨਗੇ", "ਕਰੇ",
        "ਰਿਹਾ", "ਰਹੀ", "ਰਹੇ", "ਰਹਿ", "ਰਹਿੰਦਾ", "ਰਹਿੰਦੀ", "ਰਹਿੰਦੇ", "ਸਕਦਾ", "ਸਕਦੀ", "ਸਕਦੇ",
        "ਸਕੇ", "ਦਿੱਤਾ", "ਦਿੱਤੀ", "ਦਿੱਤੇ", "ਲਿਆ", "ਲਈ", "ਲਏ", "ਲੈ", "ਦੇ", "ਦਾ", "ਦੀ",
        "ਦੀਆਂ", "ਦਿਆਂ", "ਨੂੰ", "ਨੇ", "ਵਿੱਚ", "ਵਿਚ", "ਚ", "ਤੇ", "ਅਤੇ", "ਤੋਂ", "ਤੋ",
        "ਨਾਲ", "ਪਰ", "ਵੀ", "ਜਾਂ", "ਕਿ", "ਜੇ", "ਤਾਂ", "ਤਾ", "ਤੱਕ", "ਤਕ", "ਕੋਲ",
        "ਉੱਤੇ", "ਉਤੇ", "ਹੇਠ", "ਪਿੱਛੇ", "ਅੱਗੇ", "ਬਾਹਰ", "ਅੰਦਰ", "ਵਾਲਾ", "ਵਾਲੀ", "ਵਾਲੇ",
        "ਵਾਲਿਆਂ", "ਵੱਲੋਂ", "ਵਲੋਂ", "ਵੱਲ", "ਰਾਹੀਂ", "ਬਾਰੇ", "ਕਾਰਨ", "ਬਾਅਦ", "ਪਹਿਲਾਂ", "ਹੁਣ",
        "ਅੱਜ", "ਕੱਲ੍ਹ", "ਇਹ", "ਉਹ", "ਇਸ", "ਉਸ", "ਇਨ੍ਹਾਂ", "ਉਨ੍ਹਾਂ", "ਇੰਝ", "ਇੱਥੇ", "ਉੱਥੇ",
        "ਕੁਝ", "ਕੋਈ", "ਸਭ", "ਸਾਰੇ", "ਹਰ", "ਬਹੁਤ", "ਹੋਰ", "ਹੀ", "ਨਹੀਂ", "ਨਾ", "ਮੈਂ",
        "ਤੁਸੀਂ", "ਅਸੀਂ", "ਆਪਣੇ", "ਆਪਣੀ", "ਆਪਣਾ", "ਆਪ", "ਉਹਨਾਂ", "ਇਹਨਾਂ", "ਜਿਵੇਂ", "ਜਿਸ",
        "ਜਿਨ੍ਹਾਂ", "ਜੋ", "ਕਿਵੇਂ", "ਕੀ", "ਕੌਣ", "ਕਿਉਂ", "ਕਦੋਂ", "ਕਿੱਥੇ", "ਕਿੰਨਾ", "ਕਿੰਨੀ",
        "ਇੱਕ", "ਇਕ", "ਦੋ", "ਤਿੰਨ", "ਸਮੇਤ", "ਸਣੇ", "ਵੱਡਾ", "ਵੱਡੀ", "ਵੱਡੇ",
        "ਜਾਣੋ", "ਦੇਖੋ", "ਵੇਖੋ", "ਖ਼ਬਰ", "ਖਬਰ", "ਮਾਮਲਾ", "ਲੈਕੇ", "ਵੱਧ",
        "ਦੌਰਾਨ", "ਵਿਚਾਲੇ", "ਖਿਲਾਫ", "ਖ਼ਿਲਾਫ਼", "ਵਿਰੁੱਧ",
        "ਆਏ", "ਆਈ", "ਆਇਆ", "ਬਣ", "ਬਣਿਆ", "ਬਣੀ", "ਬਣੇ", "ਕਿਹਾ", "ਬੋਲੇ", "ਬੋਲਿਆ",
        "ਦੱਸਿਆ", "ਦੱਸੀ", "ਲੱਗਾ", "ਲੱਗੀ", "ਲੱਗੇ", "ਮਿਲਿਆ", "ਮਿਲੀ", "ਮਿਲੇ", "ਮਿਲਣ",
        "ਕੇ", "ਕਰੋ", "ਰਹਿਣਗੇ", "ਰਹੇਗਾ", "ਰਹੇਗੀ", "ਜਾਰੀ", "ਵੱਲੋ", "ਨਾਲੇ",
        "ਤੁਹਾਡੇ", "ਤੁਹਾਡਾ", "ਤੁਹਾਡੀ", "ਮੇਰੇ", "ਮੇਰਾ", "ਮੇਰੀ", "ਸਾਡੇ", "ਸਾਡਾ", "ਸਾਡੀ",
        "ਵੀਂ", "ਵਾਂ", "ਵੇਂ",
    }
)

# Common English function words kept minimal for code-mixed headlines
ENGLISH_STOPWORDS = frozenset(
    {
        "the", "of", "in", "to", "for", "on", "at", "is", "are", "was", "were",
        "and", "or", "vs", "with", "by", "from", "a", "an", "as", "be", "that",
        "this", "it", "how", "why", "what", "who", "when", "where", "new", "news",
        "check", "know", "details", "inside", "full", "list", "today", "update",
        "here", "will", "can", "not", "all", "into", "over", "after", "about",
    }
)

ALL_STOPWORDS = PUNJABI_STOPWORDS | ENGLISH_STOPWORDS


def strip_pipe_metadata(text: str) -> str:
    """Keep Gurmukhi content segments when headlines contain pipe '|' video tags."""
    if "|" not in text:
        return text
    segments = [seg.strip() for seg in text.split("|") if seg.strip()]
    if not segments:
        return ""
    gurmukhi_segs = [
        seg
        for seg in segments
        if len(GURMUKHI_CHAR_RE.findall(seg)) >= 4 and not PUBLISHER_RE.fullmatch(seg.strip())
    ]
    if gurmukhi_segs:
        # Remove any publisher mention still embedded inside kept segments
        cleaned = " ".join(PUBLISHER_RE.sub(" ", seg) for seg in gurmukhi_segs)
        return cleaned
    # Fallback: keep all non-publisher segments
    non_pub = [seg for seg in segments if not PUBLISHER_RE.fullmatch(seg.strip())]
    return " ".join(non_pub)


def normalize_text(text: str) -> str:
    """Apply Unicode NFC normalization and strip noise, social share & publisher tags."""
    if not isinstance(text, str):
        return ""
    s = html.unescape(text)
    s = unicodedata.normalize("NFC", s)
    s = ZWSP_RE.sub(" ", s)
    s = ZW_JOIN_RE.sub("", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = EMAIL_RE.sub(" ", s)
    s = SOCIAL_SHARE_RE.sub(" ", s)
    s = strip_pipe_metadata(s)
    s = PUBLISHER_RE.sub(" ", s)
    s = SECTION_PREFIX_RE.sub("", s)
    s = PUNCT_AND_SYMBOLS_RE.sub(" ", s)
    s = WHITESPACE_RE.sub(" ", s).strip().lower()
    return s


def tokenize(text: str, remove_stopwords: bool = True, gurmukhi_only: bool = False) -> List[str]:
    """Tokenize normalized text into Gurmukhi (+ optional English) words."""
    pattern = GURMUKHI_TOKEN_RE if gurmukhi_only else TOKEN_RE
    tokens = pattern.findall(text)
    cleaned: List[str] = []
    for tok in tokens:
        if len(tok) <= 1:
            continue
        if DIGIT_TOKEN_RE.match(tok):
            continue
        if remove_stopwords and tok in ALL_STOPWORDS:
            continue
        cleaned.append(tok)
    return cleaned


def preprocess_headline(raw_text: str) -> Tuple[str, str, str]:
    """Return (normalized_text, model_text_with_en, model_text_gurmukhi_only)."""
    norm = normalize_text(raw_text)
    toks_all = tokenize(norm, remove_stopwords=True, gurmukhi_only=False)
    toks_gur = tokenize(norm, remove_stopwords=True, gurmukhi_only=True)
    return norm, " ".join(toks_all), " ".join(toks_gur)
