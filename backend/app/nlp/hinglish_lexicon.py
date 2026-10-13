"""Roman-script Hindi ("Hinglish") lexicon.

THIS IS A HEURISTIC, NOT A CLASSIFIER. It is a small hand-picked list (~55 words) of very
common Hindi function words / question words / exam-notice vocabulary as people type them in
Roman script. A query is called Hinglish when enough of its tokens appear here. It will miss
Hinglish that uses none of these words and can misfire on an English sentence that happens to
contain one (words that are also common English - "me", "do", "to", "par", "main", "so" - were
deliberately left out).

Each value is the word in ITRANS with explicit vowels, because casual Roman Hindi drops
vowel length and schwas ("kya" is "kyA"), which a generic transliterator cannot recover.
indic-transliteration converts the ITRANS value to Devanagari (see `to_devanagari`).
Words that are NOT in the lexicon (form, fee, date, semester ...) are mostly English loanwords
and are left in Latin script on purpose.
"""
from __future__ import annotations

import re
from functools import lru_cache

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

LEXICON: dict[str, str] = {
    # question words
    "kya": "kyA", "kab": "kaba", "kaise": "kaise", "kaun": "kauna", "kahan": "kahAM",
    "kyun": "kyoM", "kitna": "kitanA", "kitni": "kitanI", "kitne": "kitane",
    # copulas / auxiliaries
    "hai": "hai", "hain": "haiM", "hoga": "hogA", "tha": "thA",
    # postpositions / particles / conjunctions
    "ka": "kA", "ki": "kI", "ke": "ke", "ko": "ko", "se": "se", "mein": "meM",
    "tak": "taka", "liye": "lie", "aur": "aura", "ya": "yA", "bhi": "bhI", "sirf": "sirpha",
    # pronouns / determiners
    "yeh": "yaha", "ye": "ye", "woh": "vaha", "mujhe": "mujhe", "mera": "merA",
    "meri": "merI", "aap": "Apa", "hum": "hama", "kuch": "kuchha", "sab": "saba",
    "nahi": "nahIM", "nahin": "nahIM",
    # verbs common in form/notice questions
    "karna": "karanA", "kare": "kare", "karein": "kareM", "kiya": "kiyA", "bharna": "bharanA",
    "bhare": "bhare", "jama": "jamA", "dena": "denA", "lena": "lenA", "batao": "batAo",
    "bataiye": "batAiye", "chahiye": "chAhie", "lagega": "lagegA", "milega": "milegA",
    "sakta": "sakatA",
    # exam-notice vocabulary
    "shulk": "shulka", "pariksha": "parIkShA", "tithi": "tithi", "antim": "aMtima",
    "tarikh": "tArIkha", "vilamb": "vilaMba", "rupaye": "rupaye",
}

_WORD = re.compile(r"[A-Za-z]+")


def tokenize_latin(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def hindi_hits(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t in LEXICON]


def looks_like_hinglish(text: str) -> bool:
    """>=2 lexicon hits, or 1 hit making up >= 34% of the Latin tokens."""
    tokens = tokenize_latin(text)
    hits = len(hindi_hits(tokens))
    return hits >= 2 or (hits >= 1 and hits / len(tokens) >= 0.34)


@lru_cache(maxsize=None)
def to_devanagari(word: str) -> str:
    """Lexicon word (Roman, any case) -> Devanagari; unknown words are returned unchanged."""
    itrans = LEXICON.get(word.lower())
    if itrans is None:
        return word
    return transliterate(itrans, sanscript.ITRANS, sanscript.DEVANAGARI)
