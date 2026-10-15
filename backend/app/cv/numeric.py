"""Second-opinion reading of numbers (Phase 8).

Measured failure (eval/results/SUMMARY.md, Phase 8): the hi+en recognizer has no rupee sign in its 187-character output
set, so it substitutes the nearest glyph (र, or the digits २ / ३, or "="). Latin digits inside Devanagari context come
back as Devanagari digits, and thousands/lakh commas come back as a space, a semicolon or nothing ("8,40,000" ->
"8 ४०;०००"). Re-reading a zoomed crop with the same model does not help: the glyph is simply not in the model.

The English-only recognizer reads the same line with Latin digits and keeps the commas, and it usually renders the
rupee sign as "<". So a digit-bearing line is read a second time by that recognizer and its NUMBERS (never its words,
which are garbage on Devanagari text) are adopted for a number the primary reading also saw, where the two readings
differ only by a known confusion. Everything else is left exactly as the primary recognizer produced it.
"""
from __future__ import annotations

import re

_DEVA = str.maketrans("०१२३४५६७८९O", "01234567890")   # capital O inside a number is a zero (35O0)
DIGIT = "0-9०-९"
# primary reading: optional rupee-ish glyph, then digit groups (a capital O counts as 0) joined by one , ; : . or space
_HI = re.compile(rf"(?:(?<![ऀ-ॿA-Za-z])(?P<pre>[<₹=रू]\s?))?(?P<num>[{DIGIT}](?:[,;:. ]?[{DIGIT}O])*)")
# English-only reading: Latin digits, "," or "." or ":" inside, optionally a glued "<" (its rupee sign)
_EN = re.compile(r"(?P<pre><|₹)?(?P<num>\d(?:[,:.]?\d)*)")
_RUPEE_AS_DIGIT = "23"      # the primary recognizer's substitutes for the rupee sign that are digits (२ ३)


def digits_of(s: str) -> str:
    return "".join(ch for ch in s.translate(_DEVA) if ch.isdigit())


def _format(hi_num: str, en_num: str) -> str:
    """The English reading's digits and commas; but where the primary reading saw ':' keep it (the English model
    renders a clock-time colon as '.')."""
    if ":" in hi_num and ":" not in en_num and "," not in en_num:
        return en_num.replace(".", ":")
    return en_num


def reconcile(primary: str, secondary: str) -> tuple[str, int]:
    """Return (text, n_changed). Each number the primary reading contains is matched, in order, to a number in the
    secondary reading; it is replaced when the pair is explained by a known confusion (same digits, or one extra
    leading २/३ in the primary reading that the secondary reading shows to be a rupee sign)."""
    en = [(m.group("num"), bool(m.group("pre"))) for m in _EN.finditer(secondary)]
    out, last, j, changed = [], 0, 0, 0
    for h in _HI.finditer(primary):
        hd = digits_of(h.group("num"))
        for k in range(j, len(en)):
            e_num, e_rupee = en[k]
            ed = digits_of(e_num)
            exact = hd == ed
            rupee_digit = len(hd) == len(ed) + 1 and hd[0] in _RUPEE_AS_DIGIT and hd[1:] == ed and e_rupee
            if not (exact or rupee_digit):
                continue
            rupee = rupee_digit or bool(h.group("pre")) or e_rupee
            new = ("₹" if rupee else "") + _format(h.group("num"), e_num)
            out.append(primary[last:h.start()])
            out.append(new)
            changed += new != primary[h.start():h.end()]
            last, j = h.end(), k + 1
            break
    out.append(primary[last:])
    return "".join(out), changed
