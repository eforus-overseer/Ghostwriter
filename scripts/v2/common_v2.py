"""Shared constants and leak-free text normalization for Ghostwriter v2."""
import hashlib, re, unicodedata

V2_CLASSES = ["human", "openai", "anthropic", "google", "open_models"]
V2_LABELS = {
    "human": "Human",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "open_models": "Open models",
}
NTL_CLASSES = ["openai", "anthropic", "google", "open_models"]

_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": " - ", "\u2026": "...",
    "\u00a0": " ", "\u2011": "-", "\u2010": "-",
    "``": '"', "''": '"',
}

def normalize_v2(t: str) -> str:
    """Identical normalization for human and AI text: unicode, quotes, PTB detok, and markdown stripping."""
    if not isinstance(t, str):
        return ""
    t = unicodedata.normalize("NFKC", t)
    for a, b in _MAP.items():
        t = t.replace(a, b)
    # Strip CoAI truncation artifact "hrase." at start of string
    t = re.sub(r"^hrase\.\s*", "", t)
    # Strip markdown formatting identically across all sources so classifiers cannot cheat on ** or #
    t = re.sub(r"(?m)^#{1,6}\s+", "", t)                 # headings
    t = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", " ", t)        # horizontal rules
    t = re.sub(r"(?m)^\s*[-*+]\s+", "", t)              # unordered bullets
    t = re.sub(r"(?m)^\s*>\s*", "", t)                  # blockquotes
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)           # **bold**
    t = re.sub(r"__(.+?)__", r"\1", t)                   # __bold__
    t = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", t)  # *italic*
    t = re.sub(r"`([^`]+)`", r"\1", t)                # `code`
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)  # [link](url)
    # PTB-style detokenisation
    t = re.sub(r" ([.,!?;:%)]}])", r"\1", t)
    t = re.sub(r"([([{$]) ", r"\1", t)
    t = re.sub(r" (n't|'s|'re|'ve|'m|'ll|'d)\b", r"\1", t)
    t = re.sub(r'" (.*?) "', r'"\1"', t)
    # Missing space after sentence end
    t = re.sub(r"([a-z][.!?])([A-Z][a-z])", r"\1 \2", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def truncate_words(t: str, n: int = 250) -> str:
    w = t.split()
    return t if len(w) <= n else " ".join(w[:n])

def text_hash(t: str) -> str:
    canon = re.sub(r"[^a-z0-9]+", "", t.lower())
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:20]
