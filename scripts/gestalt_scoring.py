"""Target-recognition matching rules for GestaltBench (Section 3.4 of the paper).

Every rule takes one annotation record and one free-form model response and returns
True when the frozen target t_i, or one of its frozen aliases A_i, is recognized.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

QUOTE_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def norm(text: str) -> str:
    """Unicode NFKC, case folding and whitespace normalization."""
    text = unicodedata.normalize("NFKC", text or "").translate(QUOTE_MAP)
    return re.sub(r"\s+", " ", text).strip().lower()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", norm(text))


def han_chars(text: str) -> set[str]:
    return set(re.findall(r"[一-鿿]", text or ""))


def canonical(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", norm(text))


def lcs(a: str, b: str) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# Animal categories (OA, E-ACT, E-BWSE, M-HAI)
# ---------------------------------------------------------------------------

def match_animal(item: dict, response: str) -> bool:
    """English target/alias occurs as a complete word; Chinese alias occurs as a substring."""
    text = norm(response)
    tokens = words(response)
    for alias in [item["target"], *item["aliases"]]:
        if not alias:
            continue
        if not alias.isascii():
            if alias in text:
                return True
        elif contains_token_sequence(tokens, alias.split()):
            return True
    return False


# ---------------------------------------------------------------------------
# Chinese text families (R-FSPO, R-CCE, R-CCH, Chinese I-CCM, Chinese E-DSV)
# ---------------------------------------------------------------------------

def match_all_target_chars(item: dict, response: str) -> bool:
    """All target characters appear, regardless of order."""
    target = han_chars(item["target"])
    return bool(target) and target <= han_chars(response)


def match_fspo(item: dict, response: str) -> bool:
    return item["target"] in (response or "") or match_all_target_chars(item, response)


def match_dsv(item: dict, response: str) -> bool:
    if item["language"] == "zh":
        # all foreground and shadow characters, regardless of order
        required = han_chars(item["foreground"]) | han_chars(item["shadow"])
        return bool(required) and required <= han_chars(response)
    return contains_token_sequence(words(response), words(item["target"]))


def contains_token_sequence(tokens: list[str], target: list[str]) -> bool:
    n = len(target)
    return bool(n) and any(tokens[i:i + n] == target for i in range(len(tokens) - n + 1))


def match_ccm(item: dict, response: str) -> bool:
    if item["language"] == "zh":
        return match_all_target_chars(item, response)
    return " ".join(english_tokens(item["target"])) in " ".join(english_tokens(response))


def english_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", norm(text))


# ---------------------------------------------------------------------------
# E-CBS: colour plates
# ---------------------------------------------------------------------------

NUMBER_CONTEXT = ("number", "digit", "figure", "numeral", "visible", "shows", "show", "appears", "appear",
                  "pattern", "plate", "form", "forms", "reveals", "reveal", "reads", "says")


def number_in_context(response: str, target: str) -> bool:
    for found in re.finditer(rf"(?<!\d){re.escape(target)}(?!\d)", response):
        context = response[max(0, found.start() - 40): found.end() + 40].lower()
        if any(k in context for k in NUMBER_CONTEXT) or any(c in context for c in "\"':="):
            return True
    return False


def token_present(response: str, alternatives: list[str]) -> bool:
    lowered = response.lower()
    for alt in alternatives:
        if " " in alt:
            if alt in lowered:
                return True
        elif re.search(rf"\b{re.escape(alt)}\b", lowered):
            return True
    return False


def symbols_as_text(response: str, target: str) -> bool:
    """Letter/word answers must be reported as text: quoted or bold, or after a reading cue."""
    t = re.escape(target)
    quoted = rf"[\"'“‘*]\s*{t}\s*[\"'”’*]"
    cued = rf"\b(?:letters?|word|text|reads?|spells?|says?)\s*(?:is|are|as)?\s*[:=]?\s*[\"'“‘*]*{t}(?![a-z0-9])"
    return bool(re.search(quoted, response, re.IGNORECASE) or re.search(cued, response, re.IGNORECASE))


def match_cbs(item: dict, response: str) -> bool:
    response = unicodedata.normalize("NFKC", response or "")
    if item["answer_type"] == "digit":
        return number_in_context(response, item["target"])
    if item["answer_type"] in ("letter", "word"):
        return symbols_as_text(response, item["target"])
    groups = item.get("match_groups") or []
    return bool(groups) and all(token_present(response, group) for group in groups)


# ---------------------------------------------------------------------------
# I-AP: person identity with name-boundary matching
# ---------------------------------------------------------------------------

def name_tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", norm(text))


def match_identity(item: dict, response: str) -> bool:
    """The target or an alias appears as a whole name: a contiguous run of name tokens
    (Chinese names as substrings)."""
    text = norm(response)
    tokens = name_tokens(response)
    for alias in [item["target"], *item["aliases"]]:
        if re.search(r"[一-鿿]", alias):
            if alias in text:
                return True
        elif contains_token_sequence(tokens, name_tokens(alias)):
            return True
    return False


# ---------------------------------------------------------------------------
# M-THW / M-THP: explicit candidate text is required
# ---------------------------------------------------------------------------

WORD_NEGATION = (
    r"\bno\s+(?:visible\s+|readable\s+|discernible\s+|clear\s+)?(?:text|word|words|letter|letters|writing)\b",
    r"\bwithout\s+(?:any\s+)?(?:text|words?|letters?|writing)\b",
    r"\b(?:does not|doesn't|do not|don't)\s+(?:contain|show|include|have)\s+(?:any\s+)?(?:text|words?|letters?|writing)\b",
    r"\b(?:cannot|can't|unable to)\s+(?:see|read|identify|recognize|make out|discern)\b",
    r"\b(?:blank|empty)\s+(?:image|square|frame|canvas)?\b",
)
WORD_UNCERTAIN = (
    r"\b(?:maybe|might|possibly|perhaps|uncertain|unclear|indistinct)\b",
    r"\b(?:appears|seems)\s+to\b",
    r"\bhard to read\b",
    r"\bdifficult to read\b",
    r"\bnot (?:entirely |fully )?(?:clear|legible|certain)\b",
)
WORD_CUES = (
    r"\b(?:text|words?|letters?|writing)\b",
    r"\b(?:reads?|says?|spells?|written)\b",
    r"\b(?:can|could)\s+see\s+(?:the\s+)?(?:text|word|letters?)\b",
)
PHRASE_NEGATION = (
    r"\bno\s+(?:visible\s+|readable\s+|discernible\s+|clear\s+|hidden\s+)?(?:text|phrase|words?|letters?|writing)\b",
    r"\bwithout\s+(?:any\s+)?(?:text|phrase|words?|letters?|writing)\b",
    r"\b(?:does not|doesn't|do not|don't)\s+(?:contain|show|include|have)\s+(?:any\s+)?(?:text|phrase|words?|letters?|writing)\b",
    r"\b(?:cannot|can't|unable to)\s+(?:see|read|identify|recognize|make out|discern)\b",
)
PHRASE_UNCERTAIN = (
    r"\b(?:maybe|might|possibly|perhaps|uncertain|unclear|indistinct|blurry)\b",
    r"\b(?:appears|seems)\s+to\b",
    r"\bhard to read\b",
    r"\bdifficult to read\b",
    r"\bnot (?:entirely |fully )?(?:clear|legible|certain)\b",
    r"\bpartially (?:obscured|hidden|legible)\b",
)
PHRASE_CUES = (
    r"\b(?:text|phrase|words?|letters?|writing)\b",
    r"\b(?:reads?|says?|spells?|written|inscription|message)\b",
)


def _first(patterns, text):
    for pattern in patterns:
        found = re.search(pattern, text)
        if found:
            return found
    return None


def word_detection(response: str) -> str:
    lowered = response.lower()
    uncertain = False
    for m in re.finditer(r"""["'“‘]([A-Za-z]{2,})["'”’]""", response):
        context = lowered[max(0, m.start() - 120): m.end() + 120]
        if not _first(WORD_CUES, context):
            continue
        if _first(WORD_NEGATION, context):
            return "not_detected"
        if _first(WORD_UNCERTAIN, context):
            uncertain = True
            continue
        return "detected"
    if uncertain:
        return "uncertain"
    if _first(WORD_NEGATION, lowered):
        return "not_detected"
    if _first(WORD_UNCERTAIN, lowered):
        return "uncertain"
    return "detected" if _first(WORD_CUES, lowered) else "not_detected"


def word_candidates(response: str) -> list[str]:
    found = [m.group(1) for m in re.finditer(r"""["'“‘]([A-Za-z]{2,})["'”’]""", response)]
    for pattern in (
        r"\b(?:word|text)\s+(?:reads?|says?|spells?|is)\s*[=:,-]?\s*[\"']?([A-Za-z]{2,})",
        r"\b(?:reads?|says?|spells?)\s*(?:as\s+)?[=:,-]?\s*[\"']?([A-Za-z]{2,})",
        r"\b(?:word|text|letters?)\s*[=:]\s*[\"']?([A-Za-z]{2,})",
        r"\bwritten\s+(?:as\s+|in\s+the\s+image\s*[=:,-]?\s*)[\"']?([A-Za-z]{2,})",
    ):
        found += [m.group(1) for m in re.finditer(pattern, response, re.IGNORECASE)]
    return found


def match_hidden_word(item: dict, response: str) -> bool:
    response = response or ""
    if word_detection(response) != "detected":
        return False
    targets = {t.lower() for t in [item["target"], *item["aliases"]]}
    return any(c.lower() in targets for c in word_candidates(response))


def phrase_candidates(response: str) -> list[dict]:
    found = []
    for pattern in (r'"([^"\n]{2,80})"', r"'([^'\n]{2,80})'", r"“([^”\n]{2,80})”", r"‘([^’\n]{2,80})’",
                    r"\*\*([A-Za-z][A-Za-z0-9 _-]{1,60})\*\*"):
        found += [{"text": m.group(1).strip(" *_`"), "start": m.start(), "end": m.end()} for m in re.finditer(pattern, response)]
    for pattern in (
        r"\b(?:text|phrase|message|inscription|words?)\s+(?:reads?|says?|spells?|is)\s*[=:,-]?\s*([A-Za-z][A-Za-z0-9 _-]{1,60})",
        r"\b(?:reads?|says?|spells?)\s*(?:as\s+)?[=:,-]?\s*([A-Za-z][A-Za-z0-9 _-]{1,60})",
        r"\b(?:text|phrase|message|inscription)\s*[=:]\s*([A-Za-z][A-Za-z0-9 _-]{1,60})",
    ):
        found += [{"text": m.group(1).strip(), "start": m.start(1), "end": m.end(1)}
                  for m in re.finditer(pattern, response, re.IGNORECASE)]
    return found


def match_hidden_phrase(item: dict, response: str) -> bool:
    targets = {canonical(t) for t in [item["target"], *item["aliases"]]}
    return any(canonical(c["text"]) in targets for c in phrase_candidates(response or ""))


def phrase_detection(response: str) -> str:
    lowered = response.lower()
    uncertain = False
    for item in phrase_candidates(response):
        context = lowered[max(0, item["start"] - 140): item["end"] + 140]
        if not _first(PHRASE_CUES, context):
            continue
        if _first(PHRASE_NEGATION, context):
            return "not_detected"
        if _first(PHRASE_UNCERTAIN, context):
            uncertain = True
            continue
        return "detected"
    if uncertain:
        return "uncertain"
    if _first(PHRASE_NEGATION, lowered):
        return "not_detected"
    if _first(PHRASE_UNCERTAIN, lowered):
        return "uncertain"
    return "detected" if _first(PHRASE_CUES, lowered) else "not_detected"


RULES = {
    "OA": match_animal,
    "E-ACT": match_animal,
    "E-BWSE": match_animal,
    "M-HAI": match_animal,
    "R-FSPO": match_fspo,
    "R-CCE": match_all_target_chars,
    "R-CCH": match_all_target_chars,
    "E-CBS": match_cbs,
    "E-DSV": match_dsv,
    "I-CCM": match_ccm,
    "I-AP": match_identity,
    "M-THW": match_hidden_word,
    "M-THP": match_hidden_phrase,
}
