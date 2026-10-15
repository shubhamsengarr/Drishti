"""Synthetic evaluation documents + their labeled questions.

Eight varied Indian-college notices (bilingual, Hindi-only, tables, paragraphs), rendered with
PyMuPDF's HarfBuzz-shaped HTML engine (PIL here has no complex-text shaping, which breaks Devanagari)
and degraded to look scanned, exactly like backend/tests/make_samples.py.

Because WE lay the pages out, we know the exact rectangle every fact is rendered in. That rectangle
(normalized 0-1) is the gold "cited passage" for each question - independent of how the OCR / layout
step later segments the page, and independent of the retrieval code under test.

Everything here is data + rendering. build_testset.py turns it into files; run_eval.py consumes them.
"""
from __future__ import annotations

import html as _html
import io
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

PAGE_W, PAGE_H = 595, 842
X0, X1 = 50, 545
FONT_DIR = Path("C:/Windows/Fonts")
ROW_H, ROW_GAP = 22, 2

CSS = """
body { font-family: nirmala; font-size: 11pt; color: #111; line-height: 1.35; }
p { margin: 0; }
b { font-weight: bold; }
"""


# ------------------------------------------------------------------ block model
@dataclass
class Block:
    id: str
    kind: str                       # h1 | h1hi | h2 | p | prose | letterhead | hdr | row | pagebreak
    text: str = ""                  # for non-table blocks
    cells: tuple[str, ...] = ()     # for table blocks (letterhead: the tagline)
    rect: tuple[float, float, float, float] = (0, 0, 0, 0)   # filled in by layout (pt)
    page: int = 1                   # filled in by layout


@dataclass
class Doc:
    id: str
    title: str
    blocks: list[Block]
    cols: list[tuple[float, float]] = field(default_factory=list)   # x-ranges of table columns (pt)
    seed: int = 0
    family: str = "notice"          # notice (short structured blocks) | prose (dense paragraphs)

    @property
    def n_pages(self) -> int:
        return max(b.page for b in self.blocks)


def _p(i, text):  return Block(i, "p", text=text)
def _prose(i, text): return Block(i, "prose", text=text)
def _letterhead(i, name, tagline): return Block(i, "letterhead", text=name, cells=(tagline,))
def _pagebreak(): return Block("pagebreak", "pagebreak")
def _stamp(i, text): return Block(i, "stamp", text=text)    # a tilted circular office stamp (noise for OCR/layout)
def _h1(i, text): return Block(i, "h1", text=text)
def _h1hi(i, t):  return Block(i, "h1hi", text=t)
def _h2(i, text): return Block(i, "h2", text=text)
def _h3(i, text): return Block(i, "h3", text=text)   # left-aligned section heading
def _hdr(i, *cells): return Block(i, "hdr", cells=cells)
def _row(i, *cells): return Block(i, "row", cells=cells)


PROSE_GAP = 8        # tight paragraph spacing, like a real letter
_scratch: dict = {}


def _measure_prose(text: str) -> float:
    """Real rendered height (pt) of a dense paragraph, measured with the same HTML engine that draws it.
    (The notice-style "p" blocks keep their padded estimate so the original eight documents are unchanged.)"""
    import fitz

    if "page" not in _scratch:
        doc = fitz.open()
        _scratch.update(doc=doc, page=doc.new_page(width=PAGE_W, height=4000), arch=fitz.Archive(str(FONT_DIR)),
                        css="@font-face { font-family: nirmala; src: url(Nirmala.ttc); }\n" + CSS, cache={})
    if text not in _scratch["cache"]:
        spare, _ = _scratch["page"].insert_htmlbox(fitz.Rect(0, 0, X1 - X0, 3900), f'<div>{_html.escape(text)}</div>',
                                                   css=_scratch["css"], archive=_scratch["arch"])
        _scratch["cache"][text] = 3900 - spare + 3
    return _scratch["cache"][text]


def _height(b: Block) -> float:
    if b.kind in ("h1", "h1hi"):
        return 26
    if b.kind == "h2":
        return 24
    if b.kind == "h3":
        return 20
    if b.kind in ("hdr", "row"):
        return ROW_H
    if b.kind == "letterhead":
        return 52
    if b.kind == "stamp":
        return 72
    if b.kind == "prose":
        return _measure_prose(b.text)
    lines = max(1, math.ceil(len(b.text) / 74))     # ~74 chars per 495pt line at 11pt (Hindi is the tighter case)
    return 15.5 * lines + 6


def layout(doc: Doc) -> None:
    """Stack blocks top to bottom (page by page) and record each block's rectangle (pt) and page."""
    y = 48.0
    page = 1
    prev_kind = None
    for b in doc.blocks:
        if b.kind == "pagebreak":
            page += 1
            y, prev_kind = 48.0, None
            b.page, b.rect = page, (0, 0, 0, 0)
            continue
        gap = ROW_GAP if (b.kind in ("hdr", "row") and prev_kind in ("hdr", "row")) else 9
        if b.kind == "h2":
            gap = 14
        if b.kind == "h3":
            gap = 12
        if b.kind == "prose" and prev_kind == "prose":
            gap = PROSE_GAP
        if prev_kind is None:
            gap = 0
        y += gap
        h = _height(b)
        b.page = page
        b.rect = (X0, y, X1, y + h)
        y += h
        prev_kind = b.kind
        assert y < PAGE_H - 36, f"{doc.id}: page {page} overflows ({y:.0f}pt)"


# ------------------------------------------------------------------ the eight documents
DOCS: list[Doc] = [
    Doc("fee_notice", "Fee notice", seed=11, cols=[(50, 290), (300, 380), (390, 545)], blocks=[
        _h1("title", "GOVERNMENT COLLEGE OF SCIENCE, PUNE"),
        _h1hi("title_hi", "राजकीय विज्ञान महाविद्यालय, पुणे"),
        _h2("notice", "NOTICE / सूचना"),
        _p("p_en", "All students of B.Sc. Semester III are informed that the examination form for the winter session "
                   "must be submitted to the examination section before the due date. Late submissions will not be accepted."),
        _p("p_hi", "बी.एससी. तृतीय सेमेस्टर के सभी विद्यार्थियों को सूचित किया जाता है कि शीतकालीन सत्र का परीक्षा फॉर्म "
                   "निर्धारित तिथि से पहले परीक्षा विभाग में जमा करना अनिवार्य है। विलंब से प्राप्त फॉर्म स्वीकार नहीं किए जाएँगे।"),
        _hdr("fee_hdr", "Fee Type / शुल्क", "Amount / राशि", "Last Date / अंतिम तिथि"),
        _row("fee_exam", "Exam Fee / परीक्षा शुल्क", "₹1200", "15 November 2025"),
        _row("fee_late", "Late Fee / विलंब शुल्क", "₹500", "25 November 2025"),
        _row("fee_marksheet", "Marksheet Fee / अंकपत्र शुल्क", "₹300", "30 November 2025"),
        _row("fee_reeval", "Re-evaluation Fee / पुनर्मूल्यांकन शुल्क", "₹800", "5 December 2025"),
        _row("fee_migration", "Migration Certificate / प्रवासन प्रमाणपत्र", "₹250", "10 December 2025"),
        _row("fee_provisional", "Provisional Certificate / अनंतिम प्रमाणपत्र", "₹400", "12 December 2025"),
        _p("contact", "For any queries, contact the Examination Section between 10:00 AM and 4:00 PM. "
                      "किसी भी प्रश्न के लिए परीक्षा विभाग से सुबह 10 बजे से शाम 4 बजे के बीच संपर्क करें।"),
    ]),
    Doc("exam_timetable", "Exam timetable", seed=23, cols=[(50, 130), (140, 440), (450, 495), (505, 545)], blocks=[
        _h1("title", "END SEMESTER EXAMINATIONS — NOVEMBER 2025"),
        _h1hi("title_hi", "सत्रांत परीक्षा समय सारणी"),
        _h2("sub", "B.Sc. Computer Science · Semester 7 / बी.एससी. कंप्यूटर विज्ञान · सातवाँ सेमेस्टर"),
        _p("rules_en", "Students must carry their ID card and admit card to every paper. Mobile phones are not allowed in the "
                       "examination hall. Candidates must report 30 minutes before the start time."),
        _p("rules_hi", "विद्यार्थियों को प्रत्येक पेपर में पहचान पत्र और प्रवेश पत्र साथ लाना अनिवार्य है। परीक्षा कक्ष में "
                       "मोबाइल फोन ले जाना मना है। परीक्षार्थी प्रारंभ समय से 30 मिनट पहले पहुँचें।"),
        _hdr("tt_hdr", "DATE / तिथि", "SUBJECT / विषय", "TIME / समय", "ROOM / कक्ष"),
        _row("ex_math", "17 Nov", "Mathematics III / गणित III", "10:00", "101"),
        _row("ex_os", "19 Nov", "Operating Systems / ऑपरेटिंग सिस्टम", "10:00", "204"),
        _row("ex_dbms", "21 Nov", "Database Management Systems / डेटाबेस प्रबंधन प्रणाली", "14:00", "305"),
        _row("ex_cn", "24 Nov", "Computer Networks / कंप्यूटर नेटवर्क", "10:00", "101"),
        _row("ex_se", "26 Nov", "Software Engineering / सॉफ्टवेयर इंजीनियरिंग", "14:00", "204"),
        _row("ex_ds", "28 Nov", "Discrete Structures / असतत संरचनाएँ", "10:00", "305"),
        _row("ex_evs", "1 Dec", "Environmental Studies / पर्यावरण अध्ययन", "14:00", "102"),
        _row("ex_tw", "3 Dec", "Technical Writing / तकनीकी लेखन", "10:00", "204"),
        _p("tt_note", "Hall tickets will be issued from 12 November. Contact the examination cell for any clash in the time table. "
                      "हॉल टिकट 12 नवंबर से जारी किए जाएँगे। समय सारणी में टकराव होने पर परीक्षा प्रकोष्ठ से संपर्क करें।"),
    ]),
    Doc("scholarship", "Scholarship circular (Hindi only)", seed=37, cols=[(50, 330), (340, 545)], blocks=[
        _h1hi("title", "छात्र कल्याण विभाग · परिपत्र"),
        _h1hi("title2", "मेधा छात्रवृत्ति 2025–26"),
        _p("intro", "विश्वविद्यालय द्वारा सत्र 2025–26 के लिए मेधा छात्रवृत्ति हेतु आवेदन आमंत्रित किए जाते हैं।"),
        _p("elig", "पात्रता: वे सभी छात्र आवेदन कर सकते हैं जिन्होंने पिछले सेमेस्टर में कम से कम 75% अंक प्राप्त किए हैं "
                   "तथा जिनकी पारिवारिक वार्षिक आय ₹2.5 लाख से कम है।"),
        _p("docs", "आवश्यक दस्तावेज़: आय प्रमाणपत्र, पिछले सेमेस्टर की अंकतालिका, आधार कार्ड की प्रति तथा दो पासपोर्ट आकार के फोटो।"),
        _p("submit", "आवेदन छात्र कल्याण कार्यालय, कक्ष संख्या 12 में जमा करें।"),
        _p("lastdate", "आवेदन की अंतिम तिथि: 5 दिसंबर 2025"),
        _hdr("sc_hdr", "श्रेणी", "वार्षिक छात्रवृत्ति राशि"),
        _row("sc_general", "सामान्य वर्ग", "₹12,000"),
        _row("sc_obc", "अन्य पिछड़ा वर्ग", "₹13,000"),
        _row("sc_women", "महिला छात्राएँ", "₹14,000"),
        _row("sc_scst", "अनुसूचित जाति / जनजाति", "₹15,000"),
        _row("sc_pwd", "दिव्यांग छात्र", "₹18,000"),
        _p("sc_note", "अपूर्ण आवेदन स्वीकार नहीं किए जाएँगे। चयनित छात्रों की सूची नोटिस बोर्ड पर लगाई जाएगी।"),
    ]),
    Doc("hostel_rules", "Hostel rules", seed=41, cols=[(50, 330), (340, 545)], blocks=[
        _h1("title", "HOSTEL RULES AND REGULATIONS 2025-26"),
        _h1hi("title_hi", "छात्रावास नियम एवं विनियम"),
        _p("curfew_en", "Residents must return to the hostel by 10:00 PM. Late entry requires prior written permission from the warden."),
        _p("curfew_hi", "छात्रावासियों को रात 10:00 बजे तक वापस आना अनिवार्य है। देर से प्रवेश के लिए वार्डन की लिखित अनुमति आवश्यक है।"),
        _p("visit_en", "Visitors are allowed only between 4:00 PM and 6:00 PM in the visitors' room. Visitors are not permitted in rooms."),
        _p("visit_hi", "आगंतुकों को केवल शाम 4:00 से 6:00 बजे के बीच अतिथि कक्ष में मिलने की अनुमति है।"),
        _h2("mess_h", "Mess Timings / मेस समय"),
        _hdr("mess_hdr", "Meal / भोजन", "Time / समय"),
        _row("mess_bf", "Breakfast / नाश्ता", "7:30 AM – 9:00 AM"),
        _row("mess_lunch", "Lunch / दोपहर का भोजन", "12:30 PM – 2:00 PM"),
        _row("mess_snack", "Snacks / अल्पाहार", "5:00 PM – 5:30 PM"),
        _row("mess_dinner", "Dinner / रात का खाना", "8:00 PM – 9:30 PM"),
        _h2("fee_h", "Fees / शुल्क"),
        _row("hf_annual", "Annual hostel fee / वार्षिक छात्रावास शुल्क", "₹45,000"),
        _row("hf_caution", "Caution deposit (refundable) / जमानत राशि (वापसी योग्य)", "₹5,000"),
        _row("hf_mess", "Mess charges per month / मेस शुल्क प्रति माह", "₹3,200"),
        _p("prohib", "Electrical heaters, cooking appliances and pets are prohibited in rooms. "
                     "कमरों में हीटर, खाना पकाने के उपकरण और पालतू जानवर रखना मना है।"),
    ]),
    Doc("library", "Library rules", seed=53, cols=[(50, 230), (240, 320), (330, 430), (440, 545)], blocks=[
        _h1("title", "CENTRAL LIBRARY — MEMBERSHIP AND BORROWING RULES"),
        _h1hi("title_hi", "केंद्रीय पुस्तकालय — सदस्यता एवं पुस्तक निर्गमन नियम"),
        _hdr("lib_hdr", "Member / सदस्य", "Books / पुस्तकें", "Loan period / अवधि", "Fine per day / विलंब शुल्क"),
        _row("lib_ug", "Undergraduate / स्नातक", "4", "14 days", "₹2"),
        _row("lib_pg", "Postgraduate / स्नातकोत्तर", "6", "21 days", "₹2"),
        _row("lib_research", "Research scholar / शोधार्थी", "8", "30 days", "₹2"),
        _row("lib_faculty", "Faculty / शिक्षक", "10", "60 days", "No fine"),
        _p("hours_en", "Library hours: Monday to Saturday, 9:00 AM to 7:00 PM. The library remains closed on Sundays and public holidays."),
        _p("hours_hi", "पुस्तकालय समय: सोमवार से शनिवार, प्रातः 9:00 बजे से सायं 7:00 बजे तक। रविवार और सार्वजनिक अवकाश पर पुस्तकालय बंद रहेगा।"),
        _p("renew_en", "Books may be renewed twice online if no other member has reserved them."),
        _p("renew_hi", "यदि किसी अन्य सदस्य ने पुस्तक आरक्षित नहीं की है तो उसे ऑनलाइन दो बार नवीनीकृत किया जा सकता है।"),
        _p("lost", "A lost book must be replaced or its current price paid along with a processing charge of ₹100. "
                   "पुस्तक खो जाने पर उसे बदलना या वर्तमान मूल्य के साथ ₹100 प्रसंस्करण शुल्क देना होगा।"),
    ]),
    Doc("convocation", "Convocation notice", seed=61, cols=[(50, 150), (160, 545)], blocks=[
        _h1("title", "NOTICE: 12th ANNUAL CONVOCATION"),
        _h1hi("title_hi", "सूचना: 12वाँ वार्षिक दीक्षांत समारोह"),
        _p("date_en", "The 12th Annual Convocation will be held on 20 December 2025 at the Main Auditorium. Graduates must report at 9:00 AM."),
        _p("date_hi", "12वाँ वार्षिक दीक्षांत समारोह 20 दिसंबर 2025 को मुख्य सभागार में आयोजित किया जाएगा। स्नातकों को प्रातः 9:00 बजे उपस्थित होना है।"),
        _p("reg_en", "Graduates must register online and pay the gown fee of ₹500 on or before 30 November 2025."),
        _p("reg_hi", "स्नातकों को 30 नवंबर 2025 तक ऑनलाइन पंजीकरण करना और ₹500 गाउन शुल्क जमा करना होगा।"),
        _p("guest_en", "Each graduate may bring two guests. Guest passes will be issued at the rehearsal."),
        _p("guest_hi", "प्रत्येक स्नातक दो अतिथि ला सकता है। अतिथि पास पूर्वाभ्यास के समय जारी किए जाएँगे।"),
        _p("rehearsal", "Rehearsal: 18 December 2025, 3:00 PM. पूर्वाभ्यास: 18 दिसंबर 2025, अपराह्न 3:00 बजे।"),
        _p("dress", "Dress code: black gown and cap with a white formal shirt. पहनावा: काला गाउन और टोपी, सफेद औपचारिक कमीज़।"),
        _hdr("cv_hdr", "Time / समय", "Programme / कार्यक्रम"),
        _row("cv_report", "9:00 AM", "Reporting of graduates / स्नातकों की उपस्थिति"),
        _row("cv_proc", "10:00 AM", "Academic procession / शैक्षणिक शोभायात्रा"),
        _row("cv_degree", "10:30 AM", "Degree distribution / उपाधि वितरण"),
        _row("cv_lunch", "1:00 PM", "Lunch for graduates and guests / स्नातकों और अतिथियों के लिए भोजन"),
    ]),
    Doc("bus_service", "College bus service", seed=71, cols=[(50, 110), (120, 330), (340, 440), (450, 545)], blocks=[
        _h1("title", "COLLEGE BUS SERVICE 2025-26"),
        _h1hi("title_hi", "कॉलेज बस सेवा 2025-26"),
        _hdr("bus_hdr", "Route / मार्ग", "Pickup point / स्थान", "Departure / प्रस्थान", "Monthly fee / मासिक शुल्क"),
        _row("bus_kothrud", "1", "Kothrud / कोथरूड", "7:30 AM", "₹1,500"),
        _row("bus_hadapsar", "2", "Hadapsar / हडपसर", "7:15 AM", "₹1,800"),
        _row("bus_wakad", "3", "Wakad / वाकड", "7:00 AM", "₹2,000"),
        _row("bus_katraj", "4", "Katraj / कात्रज", "7:20 AM", "₹1,600"),
        _row("bus_pimpri", "5", "Pimpri / पिंपरी", "6:50 AM", "₹2,200"),
        _row("bus_viman", "6", "Viman Nagar / विमान नगर", "7:10 AM", "₹1,900"),
        _p("pass_en", "The bus pass must be renewed on or before the 5th of every month. A duplicate pass costs ₹100."),
        _p("pass_hi", "बस पास का नवीनीकरण प्रत्येक माह की 5 तारीख तक कराना अनिवार्य है। डुप्लीकेट पास का शुल्क ₹100 है।"),
        _p("return", "Return buses leave the campus at 4:30 PM and 6:00 PM. वापसी की बसें परिसर से शाम 4:30 और 6:00 बजे छूटती हैं।"),
    ]),
    Doc("academic_calendar", "Academic calendar", seed=83, cols=[(50, 330), (340, 545)], blocks=[
        _h1("title", "ACADEMIC CALENDAR AND HOLIDAYS 2025-26"),
        _h1hi("title_hi", "शैक्षणिक कैलेंडर एवं अवकाश सूची 2025-26"),
        _hdr("cal_hdr", "Event / कार्यक्रम", "Date / तिथि"),
        _row("cal_diwali", "Diwali break / दिवाली अवकाश", "20 Oct – 26 Oct 2025"),
        _row("cal_sem7", "Semester 7 examinations begin / सातवें सेमेस्टर की परीक्षाएँ", "17 Nov 2025"),
        _row("cal_winter", "Winter break / शीतकालीन अवकाश", "25 Dec 2025 – 1 Jan 2026"),
        _row("cal_sem8", "Semester 8 classes begin / आठवें सेमेस्टर की कक्षाएँ", "5 Jan 2026"),
        _row("cal_republic", "Republic Day / गणतंत्र दिवस", "26 Jan 2026"),
        _row("cal_midterm", "Mid-term tests / मध्यावधि परीक्षा", "9 Feb 2026"),
        _row("cal_sports", "Annual sports day / वार्षिक खेल दिवस", "14 Feb 2026"),
        _row("cal_holi", "Holi / होली", "3 Mar 2026"),
        _row("cal_fest", "Annual cultural fest / वार्षिक सांस्कृतिक उत्सव", "20 Mar 2026"),
        _p("cal_note", "Dates are subject to change; please check the notice board. "
                       "तिथियों में परिवर्तन संभव है; कृपया सूचना पट्ट देखें।"),
    ]),
]
from eval.documents_prose import PROSE_DOCS  # noqa: E402  (dense-paragraph documents + their questions)

DOCS = DOCS + PROSE_DOCS
for _d in DOCS:
    layout(_d)
DOC_BY_ID = {d.id: d for d in DOCS}


# ------------------------------------------------------------------ labeled questions
# keys: every group must appear in a correct answer; a group is "alt1|alt2" (any one of them).
# Numbers are matched as whole tokens (so "5" does not match "2025").
def F(fid, doc, block, expected, keys, en, hi, hing):
    """`block` is one block id or "a+b": every block that states the fact is a valid gold region. The bilingual
    notices state each fact twice (an English and a Hindi paragraph); retrieving either one is correct."""
    return dict(fact=fid, doc=doc, blocks=block.split("+"), expected=expected, keys=keys,
                q={"en": en, "hi": hi, "hinglish": hing})


FACTS = [
    F("fee_exam_amount", "fee_notice", "fee_exam", "The exam fee is ₹1200.", ["1200"],
      "What is the exam fee?", "परीक्षा शुल्क कितना है?", "exam fee kitni hai?"),
    F("fee_reeval_date", "fee_notice", "fee_reeval", "The last date for the re-evaluation fee is 5 December 2025.", ["5", "dec|दिसंबर"],
      "What is the last date to pay the re-evaluation fee?", "पुनर्मूल्यांकन शुल्क की अंतिम तिथि क्या है?",
      "re-evaluation fee ki last date kab hai?"),
    F("fee_contact_hours", "fee_notice", "contact", "Contact the Examination Section between 10:00 AM and 4:00 PM.", ["10", "4"],
      "At what time can I contact the Examination Section?", "परीक्षा विभाग से किस समय संपर्क कर सकते हैं?",
      "examination section se kab contact kar sakte hain?"),
    F("tt_dbms", "exam_timetable", "ex_dbms", "The Database Management Systems exam is on 21 Nov at 14:00.", ["21"],
      "When is the Database Management Systems exam?", "डेटाबेस प्रबंधन प्रणाली की परीक्षा कब है?",
      "database management systems ka exam kab hai?"),
    F("tt_cn_room", "exam_timetable", "ex_cn", "The Computer Networks exam is in room 101.", ["101"],
      "Which room is the Computer Networks exam in?", "कंप्यूटर नेटवर्क की परीक्षा किस कक्ष में है?",
      "computer networks ka exam kis room mein hai?"),
    F("tt_phones", "exam_timetable", "rules_en+rules_hi", "Mobile phones are not allowed in the examination hall.", ["not|नहीं|मना"],
      "Are mobile phones allowed in the examination hall?", "क्या परीक्षा कक्ष में मोबाइल फोन ले जा सकते हैं?",
      "kya exam hall mein mobile phone allowed hai?"),
    F("sch_elig", "scholarship", "elig", "Students with at least 75% marks and family income below ₹2.5 lakh.", ["75"],
      "Who can apply for the merit scholarship?", "मेधा छात्रवृत्ति के लिए पात्रता क्या है?",
      "merit scholarship ke liye kaun apply kar sakta hai?"),
    F("sch_lastdate", "scholarship", "lastdate", "The last date to apply is 5 December 2025.", ["5", "dec|दिसंबर"],
      "What is the last date to apply for the scholarship?", "छात्रवृत्ति के लिए आवेदन की अंतिम तिथि क्या है?",
      "scholarship ke liye apply karne ki antim tithi kya hai?"),
    F("sch_women", "scholarship", "sc_women", "Women students get ₹14,000 per year.", ["14000"],
      "How much scholarship do women students get?", "महिला छात्राओं को कितनी छात्रवृत्ति मिलती है?",
      "mahila students ko kitni scholarship milti hai?"),
    F("hs_curfew", "hostel_rules", "curfew_en+curfew_hi", "Residents must return by 10:00 PM.", ["10"],
      "What is the hostel curfew time?", "छात्रावास में वापस आने का समय क्या है?",
      "hostel mein wapas aane ka time kya hai?"),
    F("hs_dinner", "hostel_rules", "mess_dinner", "Dinner is served from 8:00 PM to 9:30 PM.", ["8"],
      "What time is dinner served in the mess?", "मेस में रात का खाना कब मिलता है?",
      "mess mein dinner kab milta hai?"),
    F("hs_caution", "hostel_rules", "hf_caution", "The refundable caution deposit is ₹5,000.", ["5000"],
      "How much is the hostel caution deposit?", "छात्रावास की जमानत राशि कितनी है?",
      "caution deposit kitna hai?"),
    F("lib_ug_limit", "library", "lib_ug", "Undergraduates can borrow 4 books.", ["4"],
      "How many books can an undergraduate student borrow?", "स्नातक छात्र कितनी पुस्तकें ले सकते हैं?",
      "UG students kitni books issue kara sakte hain?"),
    F("lib_hours", "library", "hours_en+hours_hi", "The library is open 9:00 AM to 7:00 PM, Monday to Saturday.", ["9"],
      "What are the library opening hours?", "पुस्तकालय कब खुलता है?", "library kitne baje khulti hai?"),
    F("lib_fine", "library", "lib_ug", "The fine is ₹2 per day for undergraduates.", ["2"],
      "What is the late fine per day for an undergraduate?", "स्नातक छात्र के लिए प्रतिदिन विलंब शुल्क कितना है?",
      "UG ke liye late return par roz ka fine kitna hai?"),
    F("cv_date", "convocation", "date_en+date_hi", "The convocation is on 20 December 2025.", ["20", "dec|दिसंबर"],
      "When is the annual convocation?", "दीक्षांत समारोह कब है?", "convocation kab hai?"),
    F("cv_register", "convocation", "reg_en+reg_hi", "Register by 30 November 2025.", ["30", "nov|नवंबर"],
      "What is the last date to register for the convocation?", "दीक्षांत समारोह के पंजीकरण की अंतिम तिथि क्या है?",
      "convocation registration ki last date kya hai?"),
    F("cv_guests", "convocation", "guest_en+guest_hi", "Each graduate may bring two guests.", ["2|two|दो"],
      "How many guests can a graduate bring?", "प्रत्येक स्नातक कितने अतिथि ला सकता है?",
      "ek student kitne guests la sakta hai?"),
    F("bus_wakad_fee", "bus_service", "bus_wakad", "The Wakad route costs ₹2,000 per month.", ["2000"],
      "What is the monthly bus fee for the Wakad route?", "वाकड मार्ग का मासिक बस शुल्क कितना है?",
      "Wakad route ka monthly bus fee kitna hai?"),
    F("bus_hadapsar_time", "bus_service", "bus_hadapsar", "The Hadapsar bus leaves at 7:15 AM.", ["7", "15"],
      "When does the Hadapsar bus leave?", "हडपसर की बस कब निकलती है?", "Hadapsar ki bus kitne baje jaati hai?"),
    F("bus_duplicate", "bus_service", "pass_en+pass_hi", "A duplicate bus pass costs ₹100.", ["100"],
      "How much does a duplicate bus pass cost?", "डुप्लीकेट बस पास का शुल्क कितना है?",
      "duplicate bus pass kitne ka milta hai?"),
    F("cal_diwali", "academic_calendar", "cal_diwali", "The Diwali break is 20 to 26 October 2025.", ["20", "26"],
      "When is the Diwali break?", "दिवाली की छुट्टियाँ कब हैं?", "Diwali ki chhutti kab hai?"),
    F("cal_sports", "academic_calendar", "cal_sports", "The annual sports day is on 14 February 2026.", ["14", "feb|फरवरी"],
      "On which date is the annual sports day?", "वार्षिक खेल दिवस किस तारीख को है?", "annual sports day kab hai?"),
    F("cal_sem8", "academic_calendar", "cal_sem8", "Semester 8 classes begin on 5 January 2026.", ["5", "jan|जनवरी"],
      "When do Semester 8 classes begin?", "आठवें सेमेस्टर की कक्षाएँ कब शुरू होंगी?",
      "semester 8 ki classes kab start hongi?"),
]

# Unanswerable from the document they are asked against. near_miss = the topic is adjacent
# to something in the document but the asked fact is absent; off_topic = unrelated to the document.
UNANSWERABLE = [
    dict(uid="un_fee_curfew", doc="fee_notice", kind="off_topic",
         q={"en": "What is the hostel curfew time?", "hi": "छात्रावास में वापस आने का समय क्या है?",
            "hinglish": "hostel curfew kab hai?"}),
    dict(uid="un_tt_syllabus", doc="exam_timetable", kind="near_miss",
         q={"en": "What is the syllabus for Operating Systems?", "hi": "ऑपरेटिंग सिस्टम का पाठ्यक्रम क्या है?",
            "hinglish": "Operating Systems ka syllabus kya hai?"}),
    dict(uid="un_sch_hostel", doc="scholarship", kind="near_miss",
         q={"en": "Do scholarship students get a hostel facility?",
            "hi": "क्या छात्रवृत्ति पाने वाले छात्रों को छात्रावास की सुविधा मिलती है?",
            "hinglish": "kya scholarship waale students ko hostel milta hai?"}),
    dict(uid="un_hostel_damage", doc="hostel_rules", kind="near_miss",
         q={"en": "What is the fine for damaging hostel property?", "hi": "छात्रावास की संपत्ति को नुकसान पहुँचाने पर कितना जुर्माना है?",
            "hinglish": "hostel ki property damage karne par kitna fine hai?"}),
    dict(uid="un_lib_journals", doc="library", kind="near_miss",
         q={"en": "Can I borrow journals or e-books from the library?", "hi": "क्या मैं पुस्तकालय से पत्रिकाएँ या ई-बुक्स ले सकता हूँ?",
            "hinglish": "kya library se journals ya e-books mil sakti hain?"}),
    dict(uid="un_cv_stream", doc="convocation", kind="near_miss",
         q={"en": "Will the convocation be live streamed online?", "hi": "क्या दीक्षांत समारोह का ऑनलाइन सीधा प्रसारण होगा?",
            "hinglish": "kya convocation ka live stream hoga?"}),
    dict(uid="un_bus_menu", doc="bus_service", kind="off_topic",
         q={"en": "What is the cafeteria menu today?", "hi": "आज कैंटीन का मेन्यू क्या है?",
            "hinglish": "aaj canteen ka menu kya hai?"}),
    dict(uid="un_cal_pm", doc="academic_calendar", kind="off_topic",
         q={"en": "Who is the Prime Minister of India?", "hi": "भारत के प्रधानमंत्री कौन हैं?",
            "hinglish": "India ke prime minister kaun hain?"}),
]
LANGS = ("en", "hi", "hinglish")


from eval.documents_prose import FACTS_PROSE, UNANSWERABLE_PROSE  # noqa: E402


def norm_rect(rect) -> list[float]:
    x0, y0, x1, y1 = rect
    return [round(x0 / PAGE_W, 4), round(y0 / PAGE_H, 4), round(x1 / PAGE_W, 4), round(y1 / PAGE_H, 4)]


# ------------------------------------------------------------------ rendering
def render_pages(doc: Doc) -> list:
    """-> list of PIL images, one degraded 'scan' (200dpi A4) per page."""
    import fitz  # PyMuPDF
    from PIL import Image, ImageFilter

    arch = fitz.Archive(str(FONT_DIR))
    css = "@font-face { font-family: nirmala; src: url(Nirmala.ttc); }\n" + CSS
    pdf = fitz.open()
    for _ in range(doc.n_pages):
        pdf.new_page(width=PAGE_W, height=PAGE_H)      # fetched by index below: PyMuPDF orphans earlier page objects
    esc = _html.escape

    def box(page, rect, inner, style=""):
        spare, scale = page.insert_htmlbox(fitz.Rect(*rect), f'<div style="{style}">{inner}</div>', css=css, archive=arch)
        if spare < 0:
            raise RuntimeError(f"{doc.id}: text does not fit its box {rect} ({inner[:40]!r})")

    for b in doc.blocks:
        if b.kind == "pagebreak":
            continue
        page = pdf[b.page - 1]
        x0, y0, x1, y1 = b.rect
        if b.kind == "h1":
            box(page, b.rect, esc(b.text), "text-align:center;font-size:15pt;font-weight:bold")
        elif b.kind == "h1hi":
            box(page, b.rect, esc(b.text), "text-align:center;font-size:14pt;font-weight:bold")
        elif b.kind == "h2":
            box(page, b.rect, esc(b.text), "text-align:center;font-size:12pt;font-weight:bold")
        elif b.kind == "h3":
            box(page, b.rect, esc(b.text), "font-size:11.5pt;font-weight:bold")
        elif b.kind in ("p", "prose"):
            box(page, b.rect, esc(b.text))
        elif b.kind == "letterhead":
            h = y1 - y0
            page.draw_rect(fitz.Rect(x0, y0, x0 + h, y0 + h), color=None, fill=(0.12, 0.23, 0.54))      # logo mark
            box(page, (x0 + 5, y0 + 9, x0 + h - 5, y0 + h - 2), esc(b.text[0]), "color:#ffffff;font-size:24pt;text-align:center")
            box(page, (x0 + h + 14, y0 + 1, x1, y0 + 31), esc(b.text), "font-size:19pt;color:#1F3A8A")
            box(page, (x0 + h + 14, y0 + 32, x1, y1), esc(b.cells[0]), "font-size:10pt;color:#555")
            page.draw_line((x0, y1 + 5), (x1, y1 + 5), color=(0.6, 0.6, 0.6), width=0.8)
        elif b.kind == "stamp":
            cx, cy = x1 - 48, (y0 + y1) / 2
            blue = (0.10, 0.25, 0.66)
            page.draw_circle(fitz.Point(cx, cy), 34, color=blue, width=1.8)
            page.draw_circle(fitz.Point(cx, cy), 28, color=blue, width=0.8)
            words = b.text.split()
            lines = [" ".join(words[i:i + 2]) for i in range(0, len(words), 2)][:3]
            rot = fitz.Matrix(-14)
            for k, line in enumerate(lines):
                page.insert_text(fitz.Point(cx - 4.0 * len(line) / 1.6, cy - 8 + 9 * k), line, fontsize=7.5, color=blue,
                                 morph=(fitz.Point(cx, cy), rot))
        else:  # hdr / row: one box per cell, columns fixed per document
            weight = "font-weight:bold;font-size:10pt;color:#333" if b.kind == "hdr" else "font-size:10.5pt"
            for (cx0, cx1), cell in zip(doc.cols, b.cells):
                box(page, (cx0, y0, cx1, y1), esc(cell), weight)

    out = []
    for n in range(doc.n_pages):
        pix = pdf[n].get_pixmap(matrix=fitz.Matrix(200 / 72, 200 / 72), alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        # scanned look: slight rotation, blur, noise (seeded -> deterministic)
        rnd = random.Random(doc.seed + n)
        img = img.rotate(rnd.uniform(-0.3, 0.3), resample=Image.BICUBIC, fillcolor=(244, 241, 234))
        img = img.filter(ImageFilter.GaussianBlur(0.6))
        px = img.load()
        for _ in range(img.width * img.height // 400):
            x, y = rnd.randrange(img.width), rnd.randrange(img.height)
            v = rnd.randint(150, 230)
            px[x, y] = (v, v, v)
        out.append(img)
    return out


def render_doc(doc: Doc):
    """First page only (the single-page notices)."""
    return render_pages(doc)[0]
