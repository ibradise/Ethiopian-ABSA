"""Shared text normalization and language-ID helpers.

Used by both the Stage 2 review build (``t004_build_processed.py``) and the
external data fetch (``t005_fetch_external.py``) so both corpora are normalized
identically.

The rules here are documented in ``docs/research/normalization_report.md``.
"""

import re

ETHIOPIC_PUNCT = {
    "\u1362": ".", "\u1363": ",", "\u1364": ";", "\u1365": ":",
    "\u1366": ":", "\u1367": "?", "\u1368": "...", "\u1360": "",
}
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u2060"), None)
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")
LATIN_RE = re.compile(r"[A-Za-z]")
ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")
LATIN_WORD_RE = re.compile(r"[a-z']+")

HOMOPHONE_SERIES = [
    ("ሀሁሂሃሄህሆ", ["ሐሑሒሓሔሕሖ", "ኀኁኂኃኄኅኆ", "ኸኹኺኻኼኽኾ"]),
    ("ሰሱሲሳሴስሶ", ["ሠሡሢሣሤሥሦ"]),
    ("ጸጹጺጻጼጽጾ", ["ፀፁፂፃፄፅፆ"]),
    ("አኡኢኣኤእኦ", ["ዐዑዒዓዔዕዖ"]),
    ("ገጉጊጋጌግጎ", ["ጐ጑ጒጓጔጕ጖"]),
]

_HOMOPHONE_MAP = {}
for canonical, variants in HOMOPHONE_SERIES:
    for variant in variants:
        for src, dst in zip(variant, canonical):
            _HOMOPHONE_MAP[src] = dst

APOSTROPHES = dict.fromkeys(map(ord, "\u2018\u2019\u02bc\u0060\u00b4"), "'")
QUOTES = dict.fromkeys(map(ord, "\u201c\u201d"), '"')


def normalize_text(text):
    if not text:
        return ""
    out = text.translate(ZERO_WIDTH)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    out = URL_RE.sub(" ", out)
    out = MENTION_RE.sub(" ", out)
    out = "".join(ETHIOPIC_PUNCT.get(ch, ch) for ch in out)
    out = out.translate(APOSTROPHES)
    out = out.translate(QUOTES)
    # homophone normalization (vowel order preserved)
    out = "".join(_HOMOPHONE_MAP.get(ch, ch) for ch in out)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n{2,}", "\n", out)
    out = SPACE_RE.sub(" ", out).strip()
    return out


def normalize_qubee(text):
    """Latin-script (Qubee/transliteration) normalization."""
    out = text.lower()
    out = out.replace("#", " ")
    out = re.sub(r"([a-z])\1{2,}", r"\1\1", out)  # 3+ repeats -> 2
    out = re.sub(r"[ ]+", " ", out)
    return out.strip()


def letter_counts(text):
    return len(ETHIOPIC_RE.findall(text)), len(LATIN_RE.findall(text))


def detect_language(text, cfg):
    """Return one of am, om, en, mixed, unknown."""
    lang_cfg = cfg["language_id"]
    weights = lang_cfg["weights"]
    eth, lat = letter_counts(text)
    total = eth + lat
    if total == 0:
        return "unknown"
    eth_ratio = eth / total
    if eth and eth_ratio >= lang_cfg["ethiopic_am_ratio"]:
        return "am"
    if eth and eth_ratio >= lang_cfg["ethiopic_mixed_min"]:
        return "mixed"
    if eth >= lang_cfg["mixed_min_ethiopic"] and lat > eth:
        return "mixed"

    words = LATIN_WORD_RE.findall(text.lower())
    if not words:
        return "unknown"
    word_set = set(words)
    om_set = set(lang_cfg["markers_om"])
    am_set = set(lang_cfg["markers_am_translit"])
    en_set = set(lang_cfg["markers_en"])
    om_hits = sum(1 for w in word_set if w in om_set)
    am_hits = sum(1 for w in word_set if w in am_set)
    en_hits = sum(1 for w in word_set if w in en_set)
    om_suffix = sum(
        1 for w in word_set
        if len(w) > 4 and any(w.endswith(s) for s in cfg["language_id"]["om_suffixes"])
    )
    scores = {
        "om": om_hits * weights["om"] + om_suffix,
        "am": am_hits * weights["am_translit"],
        "en": en_hits * weights["en"],
    }
    best = max(scores, key=scores.get)
    if scores[best] < cfg["min_latin_score"]:
        return "unknown"
    others = [s for k, s in scores.items() if k != best]
    if others and scores[best] <= 1.25 * max(others) and max(others) >= cfg["min_latin_score"]:
        return "mixed"
    return best


def is_noise(text, min_chars):
    if not text or len(text) < min_chars:
        return "empty_after_clean"
    if not ETHIOPIC_RE.search(text) and not LATIN_RE.search(text):
        return "no_letters"
    return None
