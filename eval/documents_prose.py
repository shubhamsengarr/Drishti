"""Dense-paragraph evaluation documents (the "prose" family) + their labeled questions.

The original eight documents are short structured blocks (notices, tables). These three are the opposite: long
full-sentence paragraphs, headings between them, no tables - the shape of a letter or a policy circular.

  offer_letter        2 pages, English: letterhead with a logo mark, address line, dated reference, addressee,
                      subject, then dense paragraphs (the document type that failed in real use)
  attendance_circular 1 page, English: a circular with numbered sections of full-sentence paragraphs
  parking_order       1 page, Hindi only: an office order in dense Devanagari prose

Gold = the paragraph block(s) that state the fact, exactly as in documents.py. Paragraph heights are MEASURED
with the rendering engine (documents._measure_prose) so the spacing is tight and realistic.
"""
from __future__ import annotations

from eval.documents import (Doc, _h1, _h1hi, _h2, _h3, _letterhead, _p, _pagebreak, _prose)


def F(fid, doc, block, expected, keys, en, hi, hing):
    return dict(fact=fid, doc=doc, blocks=block.split("+"), expected=expected, keys=keys,
                q={"en": en, "hi": hi, "hinglish": hing})


PROSE_DOCS: list[Doc] = [
    Doc("offer_letter", "Offer letter (2 pages)", seed=101, family="prose", blocks=[
        _letterhead("lh", "Nexora Technologies Private Limited", "Software · Cloud · Applied AI"),
        _p("addr", "4th Floor, Orchid Tech Park, Hinjewadi Phase 2, Pune 411057 · www.nexora.example · CIN U72200MH2018PTC000000"),
        _p("date", "Date: 15-06-2026"),
        _p("ref", "Ref: NXR/HR/OL/2026/0412"),
        _p("to", "To, Mr. Rohan Mehta, 12 Lake View Apartments, Baner, Pune 411045"),
        _p("subject", "Subject: Offer of Employment for the position of Software Engineer"),
        _p("dear", "Dear Rohan,"),
        _prose("para_offer", "We are pleased to offer you the position of Software Engineer at Nexora Technologies Private Limited "
               "(the Company), subject to the terms and conditions set out in this letter. Your place of work will be our Pune office, "
               "and you will report to Ms. Anjali Kulkarni, Engineering Manager. This offer is based on the information you provided "
               "during the selection process and on the satisfactory outcome of our background verification."),
        _prose("para_join", "Your date of joining will be 30 June 2026. You are requested to report to the Human Resources department "
               "at 10:00 AM on the date of joining and to bring the documents listed in Annexure A. If you are unable to join on the "
               "stated date, you must inform us in writing at least seven days in advance, failing which this offer may be withdrawn."),
        _prose("para_ctc", "Your annual cost to company (CTC) will be ₹8,40,000. This comprises a basic salary of ₹3,36,000, house rent "
               "allowance of ₹1,68,000, special allowance of ₹2,40,000 and the Company's contribution to the provident fund. The salary "
               "will be credited to your bank account on the last working day of every month, after deduction of applicable taxes."),
        _prose("para_probation", "You will be on probation for a period of six months from the date of joining. During the probation "
               "period, either party may terminate the employment by giving fifteen days' written notice. On successful completion of "
               "the probation, your employment will be confirmed in writing by the Human Resources department."),
        _pagebreak(),
        _prose("para_hours", "Your normal working hours will be from 9:30 AM to 6:30 PM, Monday to Friday. The Company may require you "
               "to work additional hours depending on project needs. You will be entitled to 18 days of paid leave, 10 days of sick "
               "leave and 12 public holidays in every calendar year."),
        _prose("para_notice", "After confirmation, either party may terminate the employment by giving sixty days' written notice or "
               "salary in lieu of the notice period. The Company reserves the right to terminate your services without notice in case "
               "of misconduct, breach of confidentiality or violation of Company policies."),
        _prose("para_conf", "You will be required to sign the Company's confidentiality and intellectual property agreement on the date "
               "of joining. You shall not disclose any confidential information about the Company or its clients during or after your "
               "employment, and all work created by you in the course of employment shall remain the property of the Company."),
        _prose("para_accept", "Please sign and return the duplicate copy of this letter by 22 June 2026 as a token of your acceptance of "
               "the terms of this offer. We look forward to welcoming you to the Nexora team and wish you a long and rewarding career "
               "with us."),
        _p("sign1", "Yours sincerely,"),
        _p("sign2", "For Nexora Technologies Private Limited"),
        _p("sign3", "Priya Nair, Head - Human Resources"),
        _h2("annex_h", "Annexure A - Documents to be submitted on joining"),
        _prose("annex", "Original and self-attested copies of your educational certificates and mark sheets, a PAN card, an Aadhaar card, "
               "four passport size photographs, the relieving letter and last three salary slips from your previous employer, and proof "
               "of your current address."),
    ]),
    Doc("attendance_circular", "Attendance and leave circular", seed=113, family="prose", blocks=[
        _h1("title", "GOVERNMENT COLLEGE OF SCIENCE, PUNE"),
        _h2("subtitle", "CIRCULAR NO. 14/2026 - REVISED ATTENDANCE AND LEAVE REGULATIONS"),
        _p("date", "Date: 10-06-2026"),
        _h3("h_min", "1. Minimum attendance"),
        _prose("ac_min", "With effect from the academic year 2026-27, every student must maintain a minimum attendance of 75 percent in "
               "each course to be eligible to appear in the end-semester examination. Attendance will be calculated separately for theory "
               "and practical sessions, and the consolidated figure will be displayed on the notice board on the first working day of "
               "every month."),
        _h3("h_cond", "2. Condonation of shortage"),
        _prose("ac_cond", "A student whose attendance is between 65 and 75 percent may apply for condonation to the Head of the "
               "Department, provided the shortage is supported by a valid medical certificate or a letter from the sports or cultural "
               "coordinator. A condonation fee of ₹500 per course will be charged. Students with attendance below 65 percent will not be "
               "allowed to appear in the examination."),
        _h3("h_leave", "3. Applying for leave"),
        _prose("ac_leave", "Leave of up to three days may be sanctioned by the class coordinator, while leave of more than three days "
               "requires the approval of the Head of the Department. Applications must be submitted at least two working days in advance, "
               "except in case of illness. In case of illness, the medical certificate must be submitted within five days of resuming "
               "classes."),
        _h3("h_exam", "4. Absence from examinations"),
        _prose("ac_exam", "A student who remains absent from an examination due to illness must inform the Controller of Examinations "
               "within 24 hours and submit a medical certificate within three working days. A re-examination, if granted, will be "
               "conducted within twenty one days at a fee of ₹1,000 per paper."),
        _prose("ac_close", "These regulations come into force from 1 July 2026 and supersede all earlier circulars on the subject."),
        _p("ac_sign", "Dr. S. K. Deshpande, Principal"),
    ]),
    Doc("parking_order", "Vehicle parking order (Hindi)", seed=127, family="prose", blocks=[
        _h1hi("title", "कार्यालय आदेश"),
        _h1hi("title2", "परिसर में वाहन पार्किंग एवं सुरक्षा नियम"),
        _p("date", "दिनांक: 12-07-2026"),
        _prose("pk1", "महाविद्यालय परिसर में वाहन पार्किंग की सुविधा केवल पंजीकृत विद्यार्थियों और कर्मचारियों के लिए उपलब्ध है। "
               "सभी वाहन स्वामियों को अपने वाहन का पंजीकरण सुरक्षा कार्यालय में कराना अनिवार्य है और पंजीकरण के लिए ₹150 वार्षिक "
               "शुल्क देय होगा।"),
        _prose("pk2", "पंजीकृत वाहनों को एक स्टिकर जारी किया जाएगा जिसे वाहन के आगे के शीशे पर चिपकाना आवश्यक है। बिना स्टिकर वाले "
               "वाहनों को परिसर में प्रवेश की अनुमति नहीं दी जाएगी। स्टिकर खो जाने पर नया स्टिकर ₹50 के शुल्क पर प्राप्त किया जा सकता है।"),
        _prose("pk3", "दोपहिया वाहनों के लिए पार्किंग का समय प्रातः 7:30 बजे से सायं 6:30 बजे तक निर्धारित है। चार पहिया वाहनों को केवल "
               "कर्मचारियों और दिव्यांग विद्यार्थियों के लिए आरक्षित स्थान पर खड़ा करने की अनुमति है। परिसर में वाहन की अधिकतम गति सीमा "
               "15 किलोमीटर प्रति घंटा है।"),
        _prose("pk4", "नियमों का उल्लंघन करने पर पहली बार ₹200 का जुर्माना लगाया जाएगा और दूसरी बार उल्लंघन करने पर वाहन का पंजीकरण एक "
               "माह के लिए निलंबित कर दिया जाएगा। यह आदेश 1 अगस्त 2026 से प्रभावी होगा।"),
        _p("pk_sign", "प्राचार्य"),
    ]),
]

FACTS_PROSE = [
    F("ol_joining", "offer_letter", "para_join", "The date of joining is 30 June 2026.", ["30", "jun|जून"],
      "What is the date of joining?", "ज्वाइनिंग की तारीख क्या है?", "joining date kab hai?"),
    F("ol_company", "offer_letter", "lh+para_offer+sign2", "The company is Nexora Technologies Private Limited.", ["nexora|नेक्सोरा"],
      "What is the company name?", "कंपनी का नाम क्या है?", "company name kya hai?"),
    F("ol_candidate", "offer_letter", "to+dear", "The candidate is Rohan Mehta.", ["rohan|रोहन"],
      "What is the candidate's name?", "उम्मीदवार का नाम क्या है?", "candidate name kya hai?"),
    F("ol_ctc", "offer_letter", "para_ctc", "The annual CTC is ₹8,40,000.", ["840000"],
      "What is the annual CTC offered?", "वार्षिक सीटीसी कितनी है?", "annual CTC kitna hai?"),
    F("ol_probation", "offer_letter", "para_probation", "The probation period is six months.", ["six|6|छह|छः"],
      "How long is the probation period?", "परिवीक्षा अवधि कितनी है?", "probation period kitna hai?"),
    F("ol_notice", "offer_letter", "para_notice", "The notice period after confirmation is sixty days.", ["60|sixty|साठ"],
      "What is the notice period after confirmation?", "पुष्टि के बाद नोटिस अवधि कितनी है?",
      "confirmation ke baad notice period kitna hai?"),
    F("ol_accept", "offer_letter", "para_accept", "The signed copy is due by 22 June 2026.", ["22", "jun|जून"],
      "By when should the signed copy of the letter be returned?", "हस्ताक्षरित प्रति कब तक लौटानी है?",
      "signed copy kab tak wapas bhejni hai?"),
    F("ol_manager", "offer_letter", "para_offer", "The candidate reports to Ms. Anjali Kulkarni.", ["anjali|अंजलि"],
      "Who will the candidate report to?", "उम्मीदवार किसे रिपोर्ट करेगा?", "candidate kisko report karega?"),
    F("ac_attend", "attendance_circular", "ac_min", "The minimum attendance is 75 percent.", ["75"],
      "What is the minimum attendance required to appear in the examination?", "परीक्षा में बैठने के लिए न्यूनतम उपस्थिति कितनी चाहिए?",
      "exam ke liye minimum attendance kitni chahiye?"),
    F("ac_fee", "attendance_circular", "ac_cond", "The condonation fee is ₹500 per course.", ["500"],
      "What is the condonation fee per course?", "प्रति पाठ्यक्रम उपस्थिति माफ़ी शुल्क कितना है?",
      "condonation fee per course kitni hai?"),
    F("ac_below", "attendance_circular", "ac_cond", "Below 65 percent a student cannot appear in the examination.", ["65"],
      "Below what attendance percentage is a student not allowed to take the exam?",
      "कितने प्रतिशत से कम उपस्थिति होने पर छात्र परीक्षा नहीं दे सकता?", "kitne percent se kam attendance par exam nahi de sakte?"),
    F("ac_advance", "attendance_circular", "ac_leave", "Leave applications must be submitted two working days in advance.", ["2|two|दो"],
      "How many working days in advance must a leave application be submitted?", "अवकाश आवेदन कितने कार्य दिवस पहले जमा करना होगा?",
      "leave application kitne din pehle dena hota hai?"),
    F("ac_medical", "attendance_circular", "ac_leave", "The medical certificate is due within five days of resuming classes.",
      ["5|five|पाँच|पांच"], "Within how many days must the medical certificate be submitted after resuming classes?",
      "कक्षाएँ फिर शुरू करने के कितने दिन के भीतर मेडिकल प्रमाणपत्र जमा करना होगा?",
      "classes resume karne ke kitne din mein medical certificate dena hai?"),
    F("ac_reexam", "attendance_circular", "ac_exam", "The re-examination fee is ₹1,000 per paper.", ["1000"],
      "What is the re-examination fee per paper?", "प्रति पेपर पुनः परीक्षा शुल्क कितना है?", "re-exam fee per paper kitni hai?"),
    F("pk_reg", "parking_order", "pk1", "The annual vehicle registration fee is ₹150.", ["150"],
      "What is the annual vehicle registration fee?", "वाहन पंजीकरण का वार्षिक शुल्क कितना है?",
      "vehicle registration ka annual fee kitna hai?"),
    F("pk_sticker", "parking_order", "pk2", "A replacement sticker costs ₹50.", ["50"],
      "How much does a replacement sticker cost?", "खोए हुए स्टिकर के बदले नया स्टिकर कितने में मिलेगा?",
      "sticker kho jaye to naya sticker kitne ka milta hai?"),
    F("pk_time", "parking_order", "pk3", "Two-wheeler parking hours are 7:30 AM to 6:30 PM.", ["7", "6"],
      "What are the parking hours for two-wheelers?", "दोपहिया वाहनों के लिए पार्किंग का समय क्या है?",
      "two-wheeler parking ka time kya hai?"),
    F("pk_speed", "parking_order", "pk3", "The speed limit on campus is 15 km/h.", ["15"],
      "What is the maximum speed limit inside the campus?", "परिसर में अधिकतम गति सीमा कितनी है?",
      "campus mein speed limit kitni hai?"),
    F("pk_fine", "parking_order", "pk4", "The fine for a first violation is ₹200.", ["200"],
      "What is the fine for the first violation?", "पहली बार नियम तोड़ने पर कितना जुर्माना लगेगा?",
      "pehli baar rule todne par kitna fine hai?"),
]

UNANSWERABLE_PROSE = [
    dict(uid="un_ol_bonus", doc="offer_letter", kind="near_miss",
         q={"en": "Is a joining bonus offered?", "hi": "क्या ज्वाइनिंग बोनस दिया जाएगा?", "hinglish": "kya joining bonus milega?"}),
    dict(uid="un_ol_wfh", doc="offer_letter", kind="near_miss",
         q={"en": "Can I work from home?", "hi": "क्या मैं घर से काम कर सकता हूँ?", "hinglish": "kya main work from home kar sakta hoon?"}),
    dict(uid="un_ac_dress", doc="attendance_circular", kind="off_topic",
         q={"en": "What is the dress code for students?", "hi": "विद्यार्थियों के लिए ड्रेस कोड क्या है?", "hinglish": "students ka dress code kya hai?"}),
    dict(uid="un_ac_unfair", doc="attendance_circular", kind="near_miss",
         q={"en": "What is the penalty for using unfair means in examinations?",
            "hi": "परीक्षा में अनुचित साधनों के प्रयोग पर क्या दंड है?", "hinglish": "exam mein unfair means use karne par kya penalty hai?"}),
    dict(uid="un_pk_cycle", doc="parking_order", kind="near_miss",
         q={"en": "What is the parking fee for bicycles?", "hi": "साइकिल पार्किंग का शुल्क कितना है?", "hinglish": "cycle parking ka fee kitna hai?"}),
    dict(uid="un_pk_canteen", doc="parking_order", kind="off_topic",
         q={"en": "What are the cafeteria timings?", "hi": "कैंटीन का समय क्या है?", "hinglish": "canteen ka time kya hai?"}),
]
