"""Phase 9: TRAINING documents for the reranker fine-tuning dataset.

Ten new synthetic documents that are NOT in the evaluation set (eval/documents.py, documents_prose.py): different
institutions, people, numbers and topics, so a reranker fine-tuned on them can still be scored honestly on the original
eleven documents and on the real photographs. Same generator, same OCR path, same labeling rule (the gold passage is the
rectangle the fact is rendered in).

What the set is built to teach (the failures Phase 7/8/8b exposed):
  * short, bare-fact questions ("joining date?", "candidate name?") against a short or bare line: every fact also has a
    "terse" form besides the en / hi / hinglish questions;
  * topically relevant but wrong passages: every question's hardest same-document negatives are mined with the current
    reranker, and every document has near-miss unanswerable asks (same topic, fact not stated);
  * letterhead / stamp noise: five documents carry a letterhead block and a tilted circular stamp, which the OCR turns
    into junk lines next to real text.

family = "train_notice" (4 short structured documents + 1 Hindi notice) or "train_letter" (5 letter-style documents).
"""
from __future__ import annotations

from eval.documents import Doc, _h1, _h1hi, _h2, _h3, _hdr, _letterhead, _p, _prose, _row, _stamp


def F(fid, doc, block, expected, keys, en, hi, hing, terse):
    return dict(fact=fid, doc=doc, blocks=block.split("+"), expected=expected, keys=keys,
                q={"en": en, "hi": hi, "hinglish": hing, "terse": terse})


def U(uid, doc, kind, en, hi, hing, terse):
    return dict(uid=uid, doc=doc, kind=kind, q={"en": en, "hi": hi, "hinglish": hing, "terse": terse})


TRAIN_DOCS: list[Doc] = [
    # ------------------------------------------------------------------ short structured notices
    Doc("sports_day", "Sports day notice", seed=201, family="train_notice", blocks=[
        _h1("title", "LOTUS VALLEY INSTITUTE OF TECHNOLOGY, NASHIK"),
        _h2("subtitle", "ANNUAL SPORTS DAY 2026 - NOTICE"),
        _p("date", "Date of notice: 02-09-2026"),
        _p("sd_date", "The Annual Sports Day will be held on 18 September 2026 at the Main Playground, starting at 8:30 AM."),
        _p("sd_entry", "Students who wish to participate must submit their entry form to the Sports Office on or before 10 September 2026."),
        _p("sd_events", "Events: 100 m race, long jump, shot put and a 4 x 100 m relay. A student may take part in at most three events."),
        _p("sd_guest", "The prizes will be distributed by the Chief Guest, Ms. Kavita Rao, an Olympic medallist."),
        _p("sd_sign", "Prof. N. R. Patil, Director of Sports"),
    ]),
    Doc("canteen_rates", "Canteen rate list", seed=211, family="train_notice", cols=[(50, 290), (300, 380), (390, 545)], blocks=[
        _h1("title", "CAMPUS CANTEEN - RATE LIST 2026"),
        _p("note", "Rates are effective from 1 August 2026 and include all taxes."),
        _hdr("hdr", "Item / वस्तु", "Price", "Available"),
        _row("r_tea", "Tea / चाय", "₹15", "All day"),
        _row("r_samosa", "Samosa / समोसा", "₹20", "All day"),
        _row("r_thali", "Veg Thali / शाकाहारी थाली", "₹80", "12:00 PM - 3:00 PM"),
        _row("r_coffee", "Cold Coffee / कोल्ड कॉफ़ी", "₹45", "10:00 AM - 5:00 PM"),
        _row("r_roll", "Paneer Roll / पनीर रोल", "₹60", "11:00 AM - 6:00 PM"),
        _p("manager", "For complaints contact the Canteen Manager, Mr. Suresh Pillai."),
    ]),
    Doc("lab_safety", "Computer lab rules", seed=221, family="train_notice", blocks=[
        _h1("title", "DEPARTMENT OF COMPUTER SCIENCE"),
        _h2("subtitle", "COMPUTER LAB - SAFETY AND USAGE RULES"),
        _p("lab_hours", "Lab hours are 9:00 AM to 5:00 PM, Monday to Saturday. Students must carry their identity card."),
        _p("lab_food", "Food and drinks are strictly not allowed inside the lab, and mobile phones must be kept on silent."),
        _p("lab_fine", "Any damage to equipment will be charged at the replacement cost plus a fine of ₹300."),
        _p("lab_fire", "In case of fire use the exit near Room 204 and call the lab assistant at extension 3141."),
    ]),
    Doc("internship_drive", "Internship drive table", seed=231, family="train_notice", cols=[(50, 170), (178, 330), (338, 440), (448, 545)], blocks=[
        _h1("title", "CAMPUS INTERNSHIP DRIVE - OCTOBER 2026"),
        _p("intro", "Final-year students may apply to the companies below through the Training and Placement Cell."),
        _hdr("hdr", "Company", "Role", "Stipend / month", "Last date"),
        _row("r_zenith", "Zenith Labs", "Data Analyst Intern", "₹25,000", "12 Oct"),
        _row("r_orbit", "Orbit Soft", "Web Developer Intern", "₹18,000", "15 Oct"),
        _row("r_kiran", "Kiran Foods", "Marketing Intern", "₹12,000", "20 Oct"),
        _p("contact", "Contact: Mrs. Deepa Iyer, Training and Placement Officer."),
    ]),
    Doc("medical_camp", "Health camp notice (Hindi)", seed=241, family="train_notice", blocks=[
        _h1hi("title", "निःशुल्क स्वास्थ्य शिविर"),
        _p("date", "दिनांक: 05-11-2026"),
        _p("mc_when", "यह शिविर 12 नवंबर 2026 को प्रातः 10:00 बजे से दोपहर 2:00 बजे तक कॉलेज के सभागार में लगेगा।"),
        _p("mc_tests", "शिविर में रक्तचाप, मधुमेह और आँखों की जाँच निःशुल्क की जाएगी।"),
        _p("mc_reg", "पंजीकरण के लिए कृपया 9 नवंबर 2026 तक कमरा नंबर 15 में अपना नाम दर्ज कराएँ।"),
        _p("mc_contact", "अधिक जानकारी के लिए डॉ. सुनीता शर्मा से संपर्क करें।"),
    ]),
    # ------------------------------------------------------------------ letters with a letterhead and a stamp
    Doc("experience_cert", "Experience certificate", seed=251, family="train_letter", blocks=[
        _letterhead("lh", "Vertex Analytics Pvt. Ltd.", "Data · Insights · Strategy"),
        _p("date", "Date: 03-08-2026"),
        _h2("heading", "TO WHOMSOEVER IT MAY CONCERN"),
        _prose("ec_role", "This is to certify that Ms. Ananya Verma was employed with Vertex Analytics Pvt. Ltd. as a Senior Data Analyst "
               "from 12 July 2021 to 30 June 2024. During this period she worked in the Retail Analytics team and reported to "
               "Mr. Karan Malhotra, Head of Analytics."),
        _prose("ec_salary", "Her last drawn monthly salary was ₹1,15,000. She was relieved from her duties on 30 June 2024 after serving a "
               "notice period of 60 days, and no dues are pending against her."),
        _prose("ec_close", "We found her sincere, hard-working and dedicated to her work. We wish her success in all her future endeavours."),
        _p("sign", "Meera Joshi, HR Manager"),
        _stamp("stamp", "Vertex Analytics HR Dept Reg 4471"),
    ]),
    Doc("rent_notice", "Rent revision letter", seed=261, family="train_letter", blocks=[
        _letterhead("lh", "Sharma Properties", "Residential · Commercial leasing"),
        _p("date", "Date: 18-12-2026"),
        _p("to", "To, Mr. Vikram Singh, Flat 302, Green Heights, Sector 56, Gurugram"),
        _p("subject", "Subject: Revision of monthly rent"),
        _prose("rn_rent", "This is to inform you that the monthly rent for Flat 302 will be revised from ₹16,000 to ₹18,500 with effect "
               "from 1 January 2027, in accordance with clause 7 of the rent agreement."),
        _prose("rn_due", "The rent must be paid on or before the 5th of every month by bank transfer. A late fee of ₹100 per day will be "
               "charged after the due date until the payment is received."),
        _prose("rn_deposit", "Your security deposit of ₹32,000 will continue to be held with us and will be refunded within thirty days of "
               "vacating the flat."),
        _p("sign", "Rajesh Sharma, Owner"),
        _stamp("stamp", "Sharma Properties Gurugram"),
    ]),
    Doc("bonafide_hi", "Bonafide certificate (Hindi)", seed=271, family="train_letter", blocks=[
        _letterhead("lh", "Shree Saraswati Vidya Mandir", "Sector 21, Faridabad"),
        _h1hi("title", "बोनाफाइड प्रमाण पत्र"),
        _p("ref", "क्रमांक: SSVM/2026/0187"),
        _prose("bf_name", "प्रमाणित किया जाता है कि कुमारी रिया यादव, पुत्री श्री महेश यादव, इस विद्यालय की कक्षा 10 'ब' की नियमित छात्रा है। "
               "उसका प्रवेश क्रमांक 4521 है।"),
        _prose("bf_fee", "सत्र 2026-27 के लिए उसकी वार्षिक फीस ₹18,000 निर्धारित है, जो दो किस्तों में जमा की जा सकती है।"),
        _prose("bf_purpose", "यह प्रमाण पत्र छात्रा के अनुरोध पर बैंक खाता खोलने के लिए जारी किया गया है।"),
        _p("sign", "प्रधानाचार्य"),
        _stamp("stamp", "SSVM Faridabad Office"),
    ]),
    Doc("admission_letter", "Admission letter", seed=281, family="train_letter", blocks=[
        _letterhead("lh", "Crestwood University", "Excellence in Learning"),
        _p("date", "Date: 14-06-2026"),
        _p("to", "To, Mr. Arjun Nair, 45 Palm Grove, Kochi"),
        _p("subject", "Subject: Confirmation of admission"),
        _prose("al_prog", "We are pleased to inform you that you have been admitted to the MBA programme in Finance at Crestwood University "
               "for the academic year 2026-27, on the basis of your CAT score and personal interview."),
        _prose("al_fee", "The total tuition fee for the first year is ₹2,40,000, payable in two instalments: ₹1,40,000 by 25 July 2026 "
               "and the balance by 5 January 2027."),
        _prose("al_report", "Classes begin on 3 August 2026. Please report to the Admissions Office at 9:30 AM with your original certificates."),
        _p("sign", "Dr. Leela Menon, Registrar"),
        _stamp("stamp", "Crestwood University Registrar"),
    ]),
    Doc("purchase_order", "Purchase order", seed=291, family="train_letter", blocks=[
        _letterhead("lh", "Pinnacle Traders", "Office supplies and equipment"),
        _p("po", "PO No: PT/2026/0918"),
        _p("date", "Date: 21-09-2026"),
        _p("supplier", "To, Bright Stationers, Shivaji Nagar, Pune"),
        _prose("po_items", "Please supply 250 reams of A4 paper (75 GSM) at ₹285 per ream, and 40 laser toner cartridges at ₹3,200 each, "
               "as per the quotation dated 15 September 2026."),
        _prose("po_total", "The total order value is ₹1,99,250 excluding GST, and delivery must be completed by 10 October 2026 at our "
               "Pune warehouse."),
        _prose("po_pay", "Payment will be made within 30 days of receipt of the goods and a satisfactory quality check."),
        _p("sign", "For Pinnacle Traders, Authorised Signatory"),
        _stamp("stamp", "Pinnacle Traders Pune"),
    ]),
]

TRAIN_FACTS = [
    # sports_day
    F("sd_date", "sports_day", "sd_date", "The Sports Day is on 18 September 2026.", ["18", "sep|सितंबर"],
      "When is the Annual Sports Day?", "वार्षिक खेल दिवस कब है?", "sports day kab hai?", "sports day date?"),
    F("sd_entry", "sports_day", "sd_entry", "Entry forms are due by 10 September 2026.", ["10", "sep|सितंबर"],
      "By when must the entry form be submitted?", "प्रवेश फॉर्म कब तक जमा करना है?", "entry form kab tak jama karna hai?", "entry form deadline?"),
    F("sd_events", "sports_day", "sd_events", "A student may take part in at most three events.", ["3|three|तीन"],
      "In how many events can a student participate?", "एक छात्र कितने खेलों में भाग ले सकता है?", "ek student kitne events mein participate kar sakta hai?", "max events?"),
    F("sd_guest", "sports_day", "sd_guest", "The Chief Guest is Ms. Kavita Rao.", ["kavita|कविता"],
      "Who is the Chief Guest?", "मुख्य अतिथि कौन हैं?", "chief guest kaun hai?", "chief guest?"),
    # canteen_rates
    F("cn_thali", "canteen_rates", "r_thali", "A veg thali costs ₹80.", ["80"],
      "What is the price of a veg thali?", "शाकाहारी थाली की कीमत क्या है?", "veg thali ka price kitna hai?", "thali price?"),
    F("cn_tea", "canteen_rates", "r_tea", "Tea costs ₹15.", ["15"],
      "How much does a cup of tea cost?", "चाय कितने की है?", "chai kitne ki hai?", "tea rate?"),
    F("cn_roll", "canteen_rates", "r_roll", "A paneer roll costs ₹60.", ["60"],
      "What is the price of a paneer roll?", "पनीर रोल की कीमत क्या है?", "paneer roll ka rate kya hai?", "paneer roll?"),
    F("cn_thali_time", "canteen_rates", "r_thali", "The thali is available from 12:00 PM to 3:00 PM.", ["12", "3"],
      "At what time is the veg thali available?", "शाकाहारी थाली किस समय मिलती है?", "thali kis time milti hai?", "thali timing?"),
    # lab_safety
    F("lb_hours", "lab_safety", "lab_hours", "Lab hours are 9:00 AM to 5:00 PM.", ["9", "5"],
      "What are the lab hours?", "लैब का समय क्या है?", "lab ka time kya hai?", "lab hours?"),
    F("lb_fine", "lab_safety", "lab_fine", "The fine for damaging equipment is ₹300.", ["300"],
      "What is the fine for damaging equipment?", "उपकरण को नुकसान पहुँचाने पर कितना जुर्माना है?", "equipment damage ka fine kitna hai?", "damage fine?"),
    F("lb_exit", "lab_safety", "lab_fire", "In case of fire, use the exit near Room 204.", ["204"],
      "Which exit should be used in case of fire?", "आग लगने पर किस निकास का उपयोग करें?", "fire lagne par kaun sa exit use karein?", "fire exit?"),
    F("lb_ext", "lab_safety", "lab_fire", "The lab assistant's extension is 3141.", ["3141"],
      "What is the lab assistant's extension number?", "लैब सहायक का एक्सटेंशन नंबर क्या है?", "lab assistant ka extension number kya hai?", "extension number?"),
    # internship_drive
    F("in_zenith", "internship_drive", "r_zenith", "Zenith Labs pays ₹25,000 per month.", ["25000"],
      "What is the monthly stipend at Zenith Labs?", "ज़ेनिथ लैब्स में मासिक वजीफ़ा कितना है?", "Zenith Labs ka monthly stipend kitna hai?", "Zenith stipend?"),
    F("in_orbit", "internship_drive", "r_orbit", "The last date for Orbit Soft is 15 Oct.", ["15"],
      "What is the last date to apply to Orbit Soft?", "ऑर्बिट सॉफ्ट में आवेदन की अंतिम तिथि क्या है?", "Orbit Soft ki last date kya hai?", "Orbit Soft last date?"),
    F("in_kiran", "internship_drive", "r_kiran", "Kiran Foods offers a Marketing Intern role.", ["marketing|मार्केटिंग"],
      "What role does Kiran Foods offer?", "किरण फूड्स कौन सा पद दे रहा है?", "Kiran Foods kaun sa role de raha hai?", "Kiran Foods role?"),
    F("in_contact", "internship_drive", "contact", "The contact is Mrs. Deepa Iyer.", ["deepa|दीपा"],
      "Who is the Training and Placement Officer?", "प्रशिक्षण एवं प्लेसमेंट अधिकारी कौन हैं?", "placement officer kaun hai?", "placement officer?"),
    # medical_camp
    F("mc_when", "medical_camp", "mc_when", "The camp is on 12 November 2026, 10 AM to 2 PM.", ["12", "नवंबर|nov"],
      "When is the health camp?", "स्वास्थ्य शिविर कब लगेगा?", "health camp kab lagega?", "camp date?"),
    F("mc_tests", "medical_camp", "mc_tests", "Blood pressure, diabetes and eye tests are free.", ["रक्तचाप|blood pressure|bp"],
      "Which tests are done at the camp?", "शिविर में कौन सी जाँच होगी?", "camp mein kaun si jaanch hogi?", "camp tests?"),
    F("mc_reg", "medical_camp", "mc_reg", "Registration closes on 9 November 2026 in Room 15.", ["9"],
      "By when should one register for the camp?", "शिविर के लिए पंजीकरण कब तक कराना है?", "camp ke liye registration kab tak karna hai?", "registration deadline?"),
    F("mc_contact", "medical_camp", "mc_contact", "Contact Dr. Sunita Sharma for more information.", ["सुनीता|sunita"],
      "Whom should I contact for more information?", "अधिक जानकारी के लिए किससे संपर्क करें?", "zyada jaankari ke liye kisse sampark karein?", "contact person?"),
    # experience_cert
    F("ec_name", "experience_cert", "ec_role", "The employee is Ms. Ananya Verma.", ["ananya|अनन्या"],
      "What is the employee's name?", "कर्मचारी का नाम क्या है?", "employee ka naam kya hai?", "employee name?"),
    F("ec_start", "experience_cert", "ec_role", "She joined on 12 July 2021.", ["12", "jul|जुलाई"],
      "When did the employee join the company?", "कर्मचारी ने कंपनी कब ज्वाइन की?", "employee ne company kab join ki?", "date of joining?"),
    F("ec_manager", "experience_cert", "ec_role", "She reported to Mr. Karan Malhotra.", ["karan|करण"],
      "Who did she report to?", "वह किसे रिपोर्ट करती थीं?", "wo kisko report karti thi?", "her manager?"),
    F("ec_salary", "experience_cert", "ec_salary", "Her last drawn monthly salary was ₹1,15,000.", ["115000"],
      "What was the last drawn monthly salary?", "आखिरी मासिक वेतन कितना था?", "last drawn monthly salary kitni thi?", "last salary?"),
    # rent_notice
    F("rn_rent", "rent_notice", "rn_rent", "The new monthly rent is ₹18,500.", ["18500"],
      "What is the revised monthly rent?", "संशोधित मासिक किराया कितना है?", "naya monthly rent kitna hai?", "new rent?"),
    F("rn_from", "rent_notice", "rn_rent", "The revised rent applies from 1 January 2027.", ["1", "jan|जनवरी"],
      "From when does the revised rent apply?", "संशोधित किराया कब से लागू होगा?", "naya rent kab se lagu hoga?", "rent effective date?"),
    F("rn_due", "rent_notice", "rn_due", "The late fee is ₹100 per day.", ["100"],
      "What is the late fee for delayed rent?", "किराया देर से देने पर कितनी लेट फीस है?", "rent late dene par late fee kitni hai?", "late fee?"),
    F("rn_deposit", "rent_notice", "rn_deposit", "The security deposit is ₹32,000.", ["32000"],
      "What is the security deposit?", "सिक्योरिटी डिपॉज़िट कितना है?", "security deposit kitna hai?", "deposit?"),
    # bonafide_hi
    F("bf_name", "bonafide_hi", "bf_name", "The student is Riya Yadav.", ["रिया|riya"],
      "What is the student's name?", "छात्रा का नाम क्या है?", "student ka naam kya hai?", "student name?"),
    F("bf_class", "bonafide_hi", "bf_name", "She is in class 10.", ["10"],
      "Which class is the student in?", "छात्रा किस कक्षा में पढ़ती है?", "student kis class mein hai?", "class?"),
    F("bf_adm", "bonafide_hi", "bf_name", "Her admission number is 4521.", ["4521"],
      "What is the admission number?", "प्रवेश क्रमांक क्या है?", "admission number kya hai?", "admission no?"),
    F("bf_fee", "bonafide_hi", "bf_fee", "The annual fee is ₹18,000.", ["18000"],
      "What is the annual fee for 2026-27?", "सत्र 2026-27 की वार्षिक फीस कितनी है?", "annual fee kitni hai?", "annual fee?"),
    # admission_letter
    F("al_prog", "admission_letter", "al_prog", "The programme is the MBA in Finance.", ["mba", "finance|फाइनेंस"],
      "Which programme has the candidate been admitted to?", "उम्मीदवार को किस कोर्स में प्रवेश मिला है?", "candidate ko kaun se course mein admission mila hai?", "programme?"),
    F("al_fee", "admission_letter", "al_fee", "The total first-year tuition fee is ₹2,40,000.", ["240000"],
      "What is the total tuition fee for the first year?", "पहले वर्ष की कुल ट्यूशन फीस कितनी है?", "pehle saal ki total tuition fee kitni hai?", "tuition fee?"),
    F("al_inst", "admission_letter", "al_fee", "The first instalment is due on 25 July 2026.", ["25", "jul|जुलाई"],
      "When is the first instalment due?", "पहली किस्त कब देय है?", "pehli instalment kab deni hai?", "first instalment date?"),
    F("al_report", "admission_letter", "al_report", "Classes begin on 3 August 2026.", ["3", "aug|अगस्त"],
      "When do classes begin?", "कक्षाएँ कब शुरू होंगी?", "classes kab shuru hongi?", "class start date?"),
    # purchase_order
    F("po_reams", "purchase_order", "po_items", "250 reams of A4 paper are ordered.", ["250"],
      "How many reams of paper are ordered?", "कितने रिम कागज़ मँगाए गए हैं?", "kitne reams paper order kiye gaye hain?", "reams ordered?"),
    F("po_toner", "purchase_order", "po_items", "A toner cartridge costs ₹3,200.", ["3200"],
      "What is the price of a toner cartridge?", "टोनर कार्ट्रिज की कीमत क्या है?", "toner cartridge ka price kya hai?", "toner price?"),
    F("po_total", "purchase_order", "po_total", "The total order value is ₹1,99,250 excluding GST.", ["199250"],
      "What is the total order value?", "कुल ऑर्डर मूल्य कितना है?", "total order value kitna hai?", "order total?"),
    F("po_delivery", "purchase_order", "po_total", "Delivery is due by 10 October 2026.", ["10", "oct|अक्टूबर"],
      "By when must the delivery be completed?", "डिलीवरी कब तक पूरी करनी है?", "delivery kab tak complete honi chahiye?", "delivery date?"),
    # bare identity facts: the answer is a letterhead, an addressee line or a signature line (the "candidate name?" failure)
    F("ec_company", "experience_cert", "lh", "The company is Vertex Analytics Pvt. Ltd.", ["vertex|वर्टेक्स"],
      "Which company issued the certificate?", "यह प्रमाणपत्र किस कंपनी ने जारी किया?", "ye certificate kis company ne diya hai?", "employer?"),
    F("ec_hr", "experience_cert", "sign", "The letter is signed by Meera Joshi, HR Manager.", ["meera|मीरा"],
      "Who signed the certificate?", "प्रमाणपत्र पर किसके हस्ताक्षर हैं?", "certificate par kiska signature hai?", "signed by?"),
    F("rn_tenant", "rent_notice", "to", "The tenant is Mr. Vikram Singh.", ["vikram|विक्रम"],
      "Who is the tenant?", "किराएदार कौन है?", "tenant kaun hai?", "tenant name?"),
    F("rn_owner", "rent_notice", "sign", "The owner is Rajesh Sharma.", ["rajesh|राजेश"],
      "Who is the owner of the property?", "संपत्ति का मालिक कौन है?", "property ka owner kaun hai?", "owner name?"),
    F("bf_school", "bonafide_hi", "lh", "The school is Shree Saraswati Vidya Mandir.", ["saraswati|सरस्वती"],
      "What is the name of the school?", "विद्यालय का नाम क्या है?", "school ka naam kya hai?", "school name?"),
    F("al_candidate", "admission_letter", "to", "The letter is addressed to Mr. Arjun Nair.", ["arjun|अर्जुन"],
      "Who is the admission letter addressed to?", "प्रवेश पत्र किसे संबोधित है?", "admission letter kisko address kiya gaya hai?", "addressee?"),
    F("al_university", "admission_letter", "lh", "The university is Crestwood University.", ["crestwood|क्रेस्टवुड"],
      "Which university issued the letter?", "यह पत्र किस विश्वविद्यालय ने जारी किया है?", "ye letter kaun si university ne jaari kiya hai?", "university name?"),
    F("po_supplier", "purchase_order", "supplier", "The supplier is Bright Stationers, Pune.", ["bright|ब्राइट"],
      "Who is the supplier?", "आपूर्तिकर्ता कौन है?", "supplier kaun hai?", "supplier name?"),
    F("po_buyer", "purchase_order", "lh", "The buyer is Pinnacle Traders.", ["pinnacle|पिनेकल"],
      "Which company placed the order?", "ऑर्डर किस कंपनी ने दिया है?", "order kis company ne diya hai?", "buyer?"),
]

TRAIN_UNANSWERABLE = [
    U("un_sd_prize", "sports_day", "near_miss", "What is the prize money for the winners?", "विजेताओं के लिए पुरस्कार राशि कितनी है?", "winners ko prize money kitna milega?", "prize money?"),
    U("un_sd_fee", "sports_day", "near_miss", "Is there an entry fee for the events?", "क्या खेलों के लिए प्रवेश शुल्क है?", "events ke liye entry fee hai kya?", "entry fee?"),
    U("un_cn_juice", "canteen_rates", "near_miss", "What is the price of fresh juice?", "ताज़ा जूस की कीमत क्या है?", "fresh juice ka price kya hai?", "juice price?"),
    U("un_cn_phone", "canteen_rates", "off_topic", "What is the canteen's phone number?", "कैंटीन का फ़ोन नंबर क्या है?", "canteen ka phone number kya hai?", "canteen phone?"),
    U("un_lb_wifi", "lab_safety", "off_topic", "What is the Wi-Fi password of the lab?", "लैब के वाई-फाई का पासवर्ड क्या है?", "lab ka wifi password kya hai?", "wifi password?"),
    U("un_lb_sunday", "lab_safety", "near_miss", "Is the lab open on Sundays?", "क्या लैब रविवार को खुली रहती है?", "kya lab Sunday ko khuli rehti hai?", "Sunday hours?"),
    U("un_in_tcs", "internship_drive", "near_miss", "What is the stipend at the Infosys internship?", "इन्फोसिस इंटर्नशिप में वजीफ़ा कितना है?", "Infosys internship ka stipend kitna hai?", "Infosys stipend?"),
    U("un_in_duration", "internship_drive", "near_miss", "What is the duration of the internship?", "इंटर्नशिप की अवधि कितनी है?", "internship kitne mahine ki hai?", "internship duration?"),
    U("un_mc_cost", "medical_camp", "near_miss", "Is there a fee for the dental check-up?", "क्या दंत जाँच का शुल्क लगेगा?", "dental check-up ka fee lagega kya?", "dental fee?"),
    U("un_mc_bus", "medical_camp", "off_topic", "Which bus goes to the hospital?", "अस्पताल के लिए कौन सी बस जाती है?", "hospital ke liye kaun si bus jaati hai?", "hospital bus?"),
    U("un_ec_address", "experience_cert", "near_miss", "What is the employee's home address?", "कर्मचारी का घर का पता क्या है?", "employee ka ghar ka address kya hai?", "home address?"),
    U("un_ec_bonus", "experience_cert", "near_miss", "What bonus did she receive at the time of leaving?", "जाते समय उन्हें कितना बोनस मिला?", "jaate waqt bonus kitna mila?", "bonus?"),
    U("un_rn_water", "rent_notice", "near_miss", "What is the monthly water bill?", "मासिक पानी का बिल कितना है?", "monthly water bill kitna hai?", "water bill?"),
    U("un_rn_parking", "rent_notice", "near_miss", "Is parking included in the rent?", "क्या किराये में पार्किंग शामिल है?", "kya rent mein parking included hai?", "parking included?"),
    U("un_bf_mother", "bonafide_hi", "near_miss", "What is the name of the student's mother?", "छात्रा की माता का नाम क्या है?", "student ki mother ka naam kya hai?", "mother name?"),
    U("un_bf_date", "bonafide_hi", "near_miss", "What is the student's date of birth?", "छात्रा की जन्म तिथि क्या है?", "student ki date of birth kya hai?", "date of birth?"),
    U("un_al_hostel", "admission_letter", "near_miss", "What is the hostel fee?", "छात्रावास की फीस कितनी है?", "hostel fee kitni hai?", "hostel fee?"),
    U("un_al_cat", "admission_letter", "near_miss", "What was the candidate's CAT percentile?", "उम्मीदवार का CAT पर्सेंटाइल कितना था?", "candidate ka CAT percentile kitna tha?", "CAT percentile?"),
    U("un_po_gst", "purchase_order", "near_miss", "What is the GST rate on the order?", "ऑर्डर पर जीएसटी की दर क्या है?", "order par GST rate kitna hai?", "GST rate?"),
    U("un_po_phone", "purchase_order", "near_miss", "What is the supplier's phone number?", "आपूर्तिकर्ता का फ़ोन नंबर क्या है?", "supplier ka phone number kya hai?", "supplier phone?"),
]

# dataset split, BY DOCUMENT (no document contributes to more than one split)
VAL_DOCS = {"canteen_rates", "bonafide_hi", "purchase_order"}
