"""Romanized-Hindi detection and transliteration backed by published models instead of a fixed word list (Phase 14).

Why: the curated list in hinglish_lexicon.py knows ~55 words. A colloquial question such as "mujhe kbse jana h" has one hit, so it was
classified as English and never transliterated; every list misses the next word somebody types.

Three public resources, each doing the part it is good at (measured in Phase 14, see eval/results/SUMMARY.md):

  IndicLID-FTR  AI4Bharat's fastText language identifier for ROMANIZED Indic text (Madhani et al., ACL 2023; 357 MB,
                github.com/AI4Bharat/IndicLID). Reliable for "English or not": every English question scores eng_Latn >= 0.99.
                Not reliable for WHICH Indic language (Hindi comes out as Maithili, Kashmiri, ...; published romanized F1 0.63), and it
                often calls code-mixed Hinglish English. It is used only as P(English) for the whole sentence.
  IndicXlit     AI4Bharat's romanized -> Devanagari transliteration model (Madhani et al. 2022, trained on Aksharantar), in the MIT
                CTranslate2 port Singla0009/all-indic-transliteration (45 MB, CPU, no fairseq). Its 8 best hypotheses are re-ranked by
                Hindi word frequency, as the original IndicXlit does with its dictionary; without that step short words come out as
                spelled-out letters (kbse -> "केबीएसई", din -> "आईडीआईएन").
  wordfreq      Speer et al.'s multi-corpus word frequencies (pip wordfreq): English frequency keeps English loanwords (fee, date, exam,
                hostel, internship: zipf >= 3.4) in Latin script; Hindi frequency re-ranks the transliterations.

The curated list stays as a high-precision backstop: its ITRANS spellings are exact for the ~55 commonest function words.
Known limit: vowel-dropped SMS contractions ("kbse" = kab se, "h" = hai, "kon" = kaun) are abbreviations, not transliterations; no
hypothesis is right for them, so they are left in Latin rather than turned into garbage.
"""
from __future__ import annotations

import logging
import re
import threading
from functools import lru_cache
from pathlib import Path

from ..config import get_settings
from .hinglish_lexicon import LEXICON, hindi_hits, looks_like_hinglish, to_devanagari, tokenize_latin

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_lid = None
_xlit = None

ENGLISH_WORD_ZIPF = 3.0       # wordfreq zipf in English at or above which a token is treated as English (loanwords score >= 3.4)
HINDI_WORD_ZIPF = 2.5         # a transliteration must be at least this frequent in Hindi to be used
HINDI_STRONG_ZIPF = 3.5       # ... and this frequent to count as evidence that the sentence is Hindi
P_ENGLISH_HINDI = 0.5         # IndicLID P(eng_Latn) below this: the sentence is romanized Indic (Hindi is the only one in scope)
P_ENGLISH_GUARD = 0.9         # word-level evidence only counts when IndicLID is not confident the sentence is English
_WORD = re.compile(r"[A-Za-z]+")


def _models_dir() -> Path:
    return Path(get_settings().models_dir)


def _load():
    global _lid, _xlit
    if _lid is None:
        with _lock:
            if _lid is None:
                import ctranslate2
                import fasttext

                d = _models_dir()
                _lid = fasttext.load_model(str(d / "indiclid" / "indiclid-ftr" / "model_baseline_roman.bin"))
                _xlit = ctranslate2.Translator(str(d / "indicxlit" / "indicxlit_ct2_fp32"), device="cpu")
                logger.info("romanized-Hindi models loaded (IndicLID-FTR, IndicXlit)")
    return _lid, _xlit


def available() -> bool:
    d = _models_dir()
    return (d / "indiclid" / "indiclid-ftr" / "model_baseline_roman.bin").exists() and (d / "indicxlit" / "indicxlit_ct2_fp32" / "model.bin").exists()


def p_english(text: str) -> float:
    """IndicLID-FTR probability that the (romanized) sentence is English."""
    lid, _ = _load()
    clean = " ".join(tokenize_latin(text))
    if not clean:
        return 1.0
    for p, label in lid.f.predict(clean, 30, 0.0, "strict"):   # the fasttext wrapper's predict() breaks on NumPy 2
        if label == "__label__eng_Latn":
            return float(p)
    return 0.0


@lru_cache(maxsize=20000)
def english_zipf(word: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(word, "en")


@lru_cache(maxsize=20000)
def transliterate(word: str) -> tuple[str, float]:
    """-> (best Devanagari form, its Hindi zipf frequency); IndicXlit 8-best re-ranked by Hindi word frequency."""
    from wordfreq import zipf_frequency

    _, xlit = _load()
    res = xlit.translate_batch([["__hi__"] + list(word.lower())], beam_size=8, num_hypotheses=8)
    hyps = ["".join(h) for h in res[0].hypotheses]
    best = max(hyps, key=lambda h: zipf_frequency(h, "hi"))
    return best, zipf_frequency(best, "hi")


def word_to_devanagari(word: str) -> str:
    """Curated list first (exact), English words stay Latin, otherwise the model's transliteration if it is a real Hindi word."""
    w = word.lower()
    if w in LEXICON:
        return to_devanagari(word)
    if len(w) < 2 or english_zipf(w) >= ENGLISH_WORD_ZIPF:
        return word
    if word.isupper():                   # an acronym (UG, CTC, OS) is not romanized Hindi ("UG" would become "युग", "era")
        return word
    dev, freq = transliterate(w)
    return dev if freq >= HINDI_WORD_ZIPF else word


def hindi_evidence(tokens: list[str]) -> int:
    """Tokens that are not English words and transliterate to a common Hindi word."""
    n = 0
    for t in tokens:
        if t in LEXICON:
            n += 1
        elif len(t) >= 2 and english_zipf(t) < ENGLISH_WORD_ZIPF and transliterate(t)[1] >= HINDI_STRONG_ZIPF:
            n += 1
    return n


def classify(text: str) -> dict:
    """-> {is_romanized_hindi, p_english, lexicon_hits, hindi_evidence, reason}"""
    tokens = tokenize_latin(text)
    pe = p_english(text)
    lex = looks_like_hinglish(text)
    ev = hindi_evidence(tokens)
    if pe < P_ENGLISH_HINDI and ev >= 1:
        # IndicLID alone is not enough: on short English keyword queries it is unreliable ("Ask me about the marksheet fee": P(English)
        # 0.007; "hostel curfew timing": 0.062), so at least one word must actually read as Hindi
        reason = "IndicLID: romanized Indic"
    elif lex:
        reason = "curated list"
    elif ev >= 2 and pe < P_ENGLISH_GUARD:
        reason = "word evidence (IndicXlit + wordfreq)"
    else:
        reason = None
    return {"is_romanized_hindi": reason is not None, "p_english": round(pe, 3), "lexicon_hits": len(hindi_hits(tokens)),
            "hindi_evidence": ev, "reason": reason}


def to_devanagari_text(text: str) -> str:
    return _WORD.sub(lambda m: word_to_devanagari(m.group()), text)


def download_models() -> None:
    """One-time setup: fetch both models into MODELS_DIR (about 270 MB of downloads)."""
    import io
    import urllib.request
    import zipfile

    from huggingface_hub import snapshot_download

    d = _models_dir()
    lid_dir = d / "indiclid"
    if not (lid_dir / "indiclid-ftr" / "model_baseline_roman.bin").exists():
        lid_dir.mkdir(parents=True, exist_ok=True)
        url = "https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-ftr.zip"
        with urllib.request.urlopen(url) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(lid_dir)
    snapshot_download(repo_id="Singla0009/all-indic-transliteration", allow_patterns="indicxlit_ct2_fp32/*", local_dir=str(d / "indicxlit"))


if __name__ == "__main__":
    download_models()
    print("models ready in", _models_dir())
