"""Shared helpers: text normalisation applied identically to every sample (human and AI)."""
import re, unicodedata

GEN_MODELS = ["qwen2.5-0.5b", "llama3.2-1b", "gemma3-1b", "smollm2-360m", "olmo2-1b", "tinyllama-1.1b"]
HELDOUT_MODEL = "olmo2-1b"
HELDOUT_DOMAIN = "qa"
SEEN_MODELS = [m for m in GEN_MODELS if m != HELDOUT_MODEL]
CLASSES = ["human"] + SEEN_MODELS

_MAP = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": " - ", "\u2026": "...",
        "\u00a0": " ", "\x60\x60": '"', "''": '"'}

def normalize(t: str) -> str:
    """Remove formatting cues that come from how a corpus was stored rather than who wrote it."""
    t = unicodedata.normalize("NFKC", t)
    for a, b in _MAP.items():
        t = t.replace(a, b)
    # PTB-style detokenisation (WritingPrompts, some forum text): " ." -> "."  " n't" -> "n't"
    t = re.sub(r" ([.,!?;:%)\]}])", r"\1", t)
    t = re.sub(r"([(\[{$]) ", r"\1", t)
    t = re.sub(r" (n't|'s|'re|'ve|'m|'ll|'d)\b", r"\1", t)
    t = re.sub(r'" (.*?) "', r'"\1"', t)
    # missing space after sentence end (Amazon reviews): "word.Next" -> "word. Next"
    t = re.sub(r"([a-z][.!?])([A-Z][a-z])", r"\1 \2", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def truncate_words(t: str, n: int = 190) -> str:
    w = t.split()
    return t if len(w) <= n else " ".join(w[:n])
