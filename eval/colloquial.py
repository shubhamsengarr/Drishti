"""Phase 17: the colloquial / indirect regression set.

    python -m eval.colloquial          # renders the internship letter, writes eval/testset/colloquial.jsonl

35 answerable questions (12 English, 11 Hindi, 12 Hinglish) phrased the way people actually type - SMS spellings (h, kon, kb, kbse),
indirect or topic-less asks ("mujhe kbse jana h"), plus the live repro cases - over the existing evaluation documents and one new
internship letter that carries the sentence from the live repro ("internship will be from 1st july to 21st august").
18 NEW unanswerable questions (6 per language), several of them near-misses on the same topic, because the risk of this change is
answering things the document does not say. Gold here is the answer keys only (no boxes): correctness = the keys are in the answer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from eval import documents as D

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "testset" / "colloquial.jsonl"
DOCS_DIR = ROOT / "regress" / "docs"

INTERNSHIP_LETTER = D.Doc("internship_letter", "Internship offer letter", seed=701, family="regress", blocks=[
    D._letterhead("lh", "Vantage Analytics Pvt. Ltd.", "Data engineering · Cloud"),
    D._p("date", "Date: 20-05-2026"),
    D._p("to", "To, Ms. Ishita Rao, B.Tech CSE, Final Year"),
    D._p("subject", "Subject: Summer internship offer"),
    D._p("il_dates", "internship will be from 1st july to 21st august"),
    D._prose("il_place", "The internship will be at our office in Hinjewadi, Pune. Interns must report at 9:30 AM on the first day with their college ID card."),
    D._prose("il_mentor", "You will report to Mr. Arjun Rao, Team Lead, Data Engineering, who will also be your mentor during the internship."),
    D._prose("il_pay", "A monthly stipend of ₹15,000 will be paid at the end of each month."),
    D._prose("il_cert", "A completion certificate will be issued after the final presentation on 20th August."),
    D._p("sign", "Neha Kulkarni, HR Manager"),
])
PIPE = {"internship_letter": "regress_internship_letter"}


def _pid(doc: str) -> str:
    return PIPE.get(doc, f"eval_{doc}")


# (language, doc, question, keys, note)
ANSWERABLE = [
    ("en", "fee_notice", "how much do I have to pay for the exam form?", ["1200"], "indirect: exam fee"),
    ("en", "fee_notice", "till when can I pay the exam fee without any late charge?", ["15", "nov|november"], "last date"),
    ("en", "hostel_rules", "what time should I be back in the hostel at night?", ["10"], "curfew"),
    ("en", "convocation", "how many guests can I bring for the convocation?", ["2|two"], "guests"),
    ("en", "convocation", "what do I wear on convocation day?", ["black"], "dress code"),
    ("en", "bus_service", "which bus goes from Wakad and what does it cost per month?", ["2000"], "route + fee"),
    ("en", "library", "how long can a research scholar keep a book?", ["30"], "loan period"),
    ("en", "attendance_circular", "what happens if my attendance is below 65%?", ["65"], "consequence"),
    ("en", "academic_calendar", "when does my winter holiday start?", ["25", "dec|december"], "winter break"),
    ("en", "parking_order", "how much is the fine if I break the parking rules for the first time?", ["200"], "Hindi document, English question"),
    ("en", "offer_letter", "when do I have to join the company?", ["30", "jun|june"], "joining date"),
    ("en", "internship_letter", "where is the internship?", ["pune|hinjewadi"], "location"),
    ("hi", "fee_notice", "फॉर्म भरने के कितने पैसे लगेंगे?", ["1200"], "indirect: exam fee"),
    ("hi", "academic_calendar", "दिवाली की छुट्टी कब से कब तक है?", ["20", "26"], "Diwali break"),
    ("hi", "hostel_rules", "रात को कितने बजे तक हॉस्टल वापस आना है?", ["10"], "curfew"),
    ("hi", "bus_service", "बस पास दोबारा बनवाने में कितना खर्च आता है?", ["100"], "duplicate pass"),
    ("hi", "scholarship", "मेधा छात्रवृत्ति का फॉर्म कहाँ जमा करना है?", ["12"], "room 12"),
    ("hi", "library", "पुस्तकालय किस दिन बंद रहता है?", ["रविवार|sunday"], "closed on Sunday"),
    ("hi", "parking_order", "कैंपस में गाड़ी कितनी रफ़्तार से चलानी है?", ["15"], "speed limit"),
    ("hi", "convocation", "दीक्षांत समारोह में कितने मेहमान ला सकते हैं?", ["दो|2|two"], "guests"),
    ("hi", "internship_letter", "इंटर्नशिप कब से शुरू होगी?", ["jul|जुलाई|july"], "start date (repro, Hindi)"),
    ("hi", "offer_letter", "नौकरी छोड़ने के लिए कितने दिन पहले बताना होता है?", ["60|sixty|साठ"], "notice period"),
    ("hi", "academic_calendar", "वार्षिक खेल दिवस कब है?", ["14", "feb|फरवरी"], "sports day"),
    ("hinglish", "internship_letter", "mujhe kbse jana h", ["jul|जुलाई|july"], "REPRO: topic-less, 'jana' = start"),
    ("hinglish", "internship_letter", "kabse hai internship", ["jul|जुलाई|july"], "REPRO"),
    ("hinglish", "internship_letter", "kab tak hai internship", ["aug|अगस्त|august"], "REPRO: end date"),
    ("hinglish", "internship_letter", "location kya hai", ["pune|hinjewadi|पुणे"], "REPRO"),
    ("hinglish", "internship_letter", "kisko report karna hai", ["arjun|अर्जुन"], "REPRO: report to"),
    ("hinglish", "internship_letter", "paise kitne milenge", ["15000"], "REPRO: stipend"),
    ("hinglish", "internship_letter", "kon h mera mentor", ["arjun|अर्जुन"], "SMS: kon, h"),
    ("hinglish", "fee_notice", "exam fee kb tak jama karni h", ["15"], "SMS: kb, h"),
    ("hinglish", "hostel_rules", "hostel ka saalana fees kitna h", ["45000"], "annual fee"),
    ("hinglish", "bus_service", "wakad wali bus kb nikalti h", ["7", "00"], "departure 7:00"),
    ("hinglish", "library", "library kitne baje tak khuli rehti h", ["7"], "closing time"),
    ("hinglish", "attendance_circular", "exam dene ke liye kitni attendance chahiye", ["75"], "minimum attendance"),
]

UNANSWERABLE = [
    ("en", "hostel_rules", "what is the wifi password in the hostel?", "off_topic"),
    ("en", "exam_timetable", "will the exams be held online?", "near_miss"),
    ("en", "bus_service", "how many seats are left in the Wakad bus?", "near_miss"),
    ("en", "exam_timetable", "what is the pass percentage?", "near_miss"),
    ("en", "convocation", "what is the cost of renting a gown after the deadline?", "near_miss"),
    ("en", "internship_letter", "will I get a laptop during the internship?", "near_miss"),
    ("hi", "hostel_rules", "हॉस्टल में वाई-फाई का पासवर्ड क्या है?", "off_topic"),
    ("hi", "exam_timetable", "परीक्षा का परिणाम कब घोषित होगा?", "near_miss"),
    ("hi", "scholarship", "छात्रवृत्ति की राशि खाते में कब आएगी?", "near_miss"),
    ("hi", "bus_service", "बस के ड्राइवर का नाम क्या है?", "near_miss"),
    ("hi", "library", "पुस्तकालय में कितने कंप्यूटर हैं?", "near_miss"),
    ("hi", "internship_letter", "इंटर्नशिप के बाद नौकरी मिलेगी या नहीं?", "near_miss"),
    ("hinglish", "hostel_rules", "canteen ka menu kya h", "near_miss"),
    ("hinglish", "hostel_rules", "hostel mein AC room milta h kya", "near_miss"),
    ("hinglish", "internship_letter", "internship ka office timing kya h", "near_miss"),
    ("hinglish", "scholarship", "scholarship ka result kb aayega", "near_miss"),
    ("hinglish", "convocation", "convocation mein parking kahan h", "near_miss"),
    ("hinglish", "bus_service", "bus mein seat kitni h", "near_miss"),
]


def build() -> list[dict]:
    rows, n = [], 0
    for lang, doc, q, keys, note in ANSWERABLE:
        n += 1
        rows.append({"id": f"c{n:03d}", "doc": doc, "pipe": _pid(doc), "lang": lang, "question": q, "answerable": True, "kind": "answerable", "keys": keys, "note": note})
    for lang, doc, q, kind in UNANSWERABLE:
        n += 1
        rows.append({"id": f"c{n:03d}", "doc": doc, "pipe": _pid(doc), "lang": lang, "question": q, "answerable": False, "kind": kind, "keys": [], "note": ""})
    return rows


def load() -> list[dict]:
    return [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from collections import Counter
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    D.layout(INTERNSHIP_LETTER)
    p = DOCS_DIR / "internship_letter.png"
    if not p.exists():
        D.render_pages(INTERNSHIP_LETTER)[0].save(p)
    from backend.app.pipeline import process_document
    payload = process_document(p, doc_id=PIPE["internship_letter"])
    rows = build()
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} questions); internship letter: {len(payload['regions'])} regions")
    print("answerable by language:", dict(Counter(r["lang"] for r in rows if r["answerable"])),
          "| unanswerable by language:", dict(Counter(r["lang"] for r in rows if not r["answerable"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
