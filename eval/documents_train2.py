"""Phase 10: eleven more TRAINING documents (nine train, two validation) for the reranker dataset.

Same generator and labeling rule as eval/documents_train.py; different institutions, people, numbers and topics again, so no
document, fact or exact question repeats across splits or with the evaluation documents. Every document carries 5 facts
(asked as en / hi / hinglish / terse) and 3 same-topic unanswerable asks (near-misses sit close to the refusal threshold,
which is what the fine-tune has to learn to separate).
"""
from __future__ import annotations

from eval.documents import Doc, _h1, _h1hi, _h2, _hdr, _letterhead, _p, _prose, _row, _stamp
from eval.documents_train import F, U

DOCS2: list[Doc] = [
    Doc("library_fines", "Library fine notice", seed=301, family="train_notice", cols=[(50, 290), (300, 545)], blocks=[
        _h1("title", "CENTRAL LIBRARY - FINES AND MEMBERSHIP"),
        _p("date", "Effective from 1 July 2026"),
        _hdr("hdr", "Item", "Rule"),
        _row("r_late", "Late return", "₹2 per day per book"),
        _row("r_lost", "Lost book", "Cost of the book plus ₹100"),
        _row("r_member", "Annual membership", "₹250 for students"),
        _row("r_limit", "Borrowing limit", "3 books for 14 days"),
        _p("librarian", "Queries may be sent to the Chief Librarian, Mr. Anil Deshmukh."),
    ]),
    Doc("mess_menu", "Hostel mess notice", seed=311, family="train_notice", cols=[(50, 230), (240, 545)], blocks=[
        _h1("title", "BOYS HOSTEL MESS - SCHEDULE AND FEES"),
        _p("date", "Notice dated 25-07-2026"),
        _hdr("hdr", "Meal", "Timing"),
        _row("r_break", "Breakfast", "7:30 AM to 9:00 AM"),
        _row("r_lunch", "Lunch", "12:30 PM to 2:30 PM"),
        _row("r_dinner", "Dinner", "7:30 PM to 9:30 PM"),
        _p("fee", "The monthly mess fee is ₹3,500, payable to the mess secretary by the 7th of each month."),
        _p("special", "A special Sunday dinner will be served on the first Sunday of every month."),
    ]),
    Doc("electricity_bill", "Electricity bill notice", seed=321, family="train_notice", blocks=[
        _h1("title", "MAHAVIDYUT DISTRIBUTION COMPANY"),
        _h2("sub", "ELECTRICITY BILL - AUGUST 2026"),
        _p("consumer", "Consumer number: 1004 2871 6633. Billing period: 1 July 2026 to 31 July 2026."),
        _p("amount", "The amount payable for this period is ₹2,340 for 312 units consumed."),
        _p("due", "Please pay on or before 18 August 2026 to avoid a late payment charge of ₹60."),
        _p("helpline", "For billing complaints call the helpline on 1912 between 8:00 AM and 8:00 PM."),
    ]),
    Doc("trip_circular", "Educational trip circular (Hindi)", seed=331, family="train_notice", blocks=[
        _h1hi("title", "शैक्षणिक भ्रमण सूचना"),
        _p("date", "दिनांक: 11-08-2026"),
        _p("tr_date", "विद्यार्थियों का शैक्षणिक भ्रमण 22 अगस्त 2026 को जयपुर के लिए रवाना होगा।"),
        _p("tr_fee", "भ्रमण का शुल्क प्रति विद्यार्थी ₹1,200 है, जिसमें बस और भोजन शामिल हैं।"),
        _p("tr_time", "बस प्रातः 6:00 बजे कॉलेज के मुख्य द्वार से रवाना होगी।"),
        _p("tr_lead", "भ्रमण के समन्वयक प्रो. मोहन लाल वर्मा होंगे।"),
        _p("tr_last", "नाम दर्ज कराने की अंतिम तिथि 16 अगस्त 2026 है।"),
    ]),
    Doc("job_advert", "Job advertisement", seed=341, family="train_letter", blocks=[
        _letterhead("lh", "Orion Software Solutions", "Product engineering · Cloud services"),
        _h2("title", "WALK-IN RECRUITMENT NOTICE"),
        _prose("ja_post", "Orion Software Solutions invites applications for the post of Junior Backend Developer at its Bengaluru office. "
               "Candidates should have a B.Tech degree and at least one year of experience in Java or Python."),
        _prose("ja_pay", "The annual salary offered is between ₹6,00,000 and ₹8,00,000, depending on the interview performance, along "
               "with health insurance and a yearly performance bonus."),
        _prose("ja_date", "Interested candidates must send their resume to careers@orion.example on or before 30 September 2026. "
               "Interviews will be held on 5 October 2026 at 10:00 AM."),
        _p("sign", "Neha Bhatia, Talent Acquisition Lead"),
        _stamp("stamp", "Orion Software Solutions HR"),
    ]),
    Doc("warranty_card", "Warranty card", seed=351, family="train_letter", blocks=[
        _letterhead("lh", "Aqua Fresh Appliances", "Water purifiers · Service across India"),
        _h2("title", "WARRANTY CERTIFICATE"),
        _p("model", "Product: AquaPure RO Water Purifier, Model AP-450, Serial No. 7731"),
        _prose("wc_period", "This product carries a warranty of 24 months from the date of purchase, which is 9 March 2026. The warranty "
               "covers manufacturing defects only and does not cover damage caused by misuse or unauthorised repair."),
        _prose("wc_service", "To claim service, call our customer care on 1800 120 4455 or visit the nearest authorised service centre. "
               "Filter cartridges must be replaced every 6 months at a charge of ₹850."),
        _p("sign", "Authorised Signatory, Aqua Fresh Appliances"),
        _stamp("stamp", "Aqua Fresh Appliances Dealer Copy"),
    ]),
    Doc("event_invite", "Conference invitation", seed=361, family="train_letter", blocks=[
        _letterhead("lh", "Meridian Institute of Management", "Pune · Centre for Business Research"),
        _p("date", "Date: 04-09-2026"),
        _p("to", "To, Dr. Sandeep Kulkarni, Head of Department, Commerce"),
        _prose("ev_event", "You are cordially invited to the National Conference on Sustainable Finance, to be held on 14 November 2026 "
               "at the Meridian Auditorium, Pune. The keynote address will be delivered by Prof. Rekha Menon."),
        _prose("ev_fee", "The registration fee is ₹1,500 for faculty members and ₹600 for research scholars. Delegates must register by "
               "31 October 2026 through the conference website."),
        _prose("ev_hosp", "Lunch and refreshments will be provided to all delegates, while accommodation can be arranged on request at "
               "₹2,200 per night."),
        _p("sign", "Dr. Vinod Joshi, Conference Chair"),
        _stamp("stamp", "Meridian Institute Pune"),
    ]),
    Doc("insurance_letter", "Insurance renewal letter", seed=371, family="train_letter", blocks=[
        _letterhead("lh", "Sunrise Life Insurance", "Protecting what matters"),
        _p("date", "Date: 28-07-2026"),
        _p("to", "To, Mrs. Pooja Bansal, 21 Rose Villa, Jaipur"),
        _p("subject", "Subject: Renewal of life insurance policy"),
        _prose("in_policy", "Your policy number SLI-2214-9087 will complete its term of annual cover on 15 September 2026. The sum assured "
               "under the policy is ₹5,00,000."),
        _prose("in_prem", "The renewal premium for the next year is ₹12,400, which must be paid on or before the renewal date to keep the "
               "policy active. A grace period of 30 days is allowed after the due date."),
        _p("sign", "Anand Rao, Branch Manager"),
        _stamp("stamp", "Sunrise Life Insurance Jaipur"),
    ]),
    Doc("hostel_leave_hi", "Hostel leave order (Hindi)", seed=381, family="train_letter", blocks=[
        _letterhead("lh", "Government Girls Hostel", "Kanpur"),
        _h1hi("title", "छात्रावास अवकाश आदेश"),
        _p("ref", "क्रमांक: GGH/2026/044"),
        _prose("hl_name", "प्रमाणित किया जाता है कि कुमारी सीमा पांडे, पुत्री श्री रमेश पांडे, इस छात्रावास के कमरा संख्या 27 में रहती हैं।"),
        _prose("hl_leave", "उन्हें 10 अक्टूबर 2026 से 18 अक्टूबर 2026 तक दीपावली अवकाश की अनुमति दी गई है और उन्हें 19 अक्टूबर 2026 "
               "तक छात्रावास में वापस आना होगा।"),
        _p("sign", "अधीक्षिका"),
        _stamp("stamp", "Government Girls Hostel Kanpur"),
    ]),
    # ---- validation documents
    Doc("course_registration", "Course registration table", seed=391, family="train_notice", cols=[(50, 200), (208, 380), (388, 545)], blocks=[
        _h1("title", "ELECTIVE COURSE REGISTRATION - SPRING 2027"),
        _p("intro", "Students of the sixth semester may register for one elective from the list below."),
        _hdr("hdr", "Course", "Faculty", "Seats"),
        _row("r_ml", "Machine Learning", "Dr. Farah Khan", "60"),
        _row("r_cloud", "Cloud Computing", "Prof. Ravi Menon", "45"),
        _row("r_sec", "Cyber Security", "Dr. Hema Rao", "40"),
        _p("deadline", "Registration closes on 12 January 2027 at 5:00 PM at the Academic Section."),
    ]),
    Doc("salary_letter", "Salary certificate", seed=401, family="train_letter", blocks=[
        _letterhead("lh", "Kavya Textiles Pvt. Ltd.", "Weaving · Export · Retail"),
        _p("date", "Date: 09-10-2026"),
        _h2("heading", "SALARY CERTIFICATE"),
        _prose("sl_emp", "This is to certify that Mr. Imran Sheikh is working with Kavya Textiles Pvt. Ltd. as a Production Supervisor "
               "since 1 April 2019 and is a permanent employee."),
        _prose("sl_pay", "His gross monthly salary is ₹74,500 and his net monthly salary after deductions is ₹68,450. This certificate "
               "is issued at his request for a bank loan application."),
        _p("sign", "Sunil Gupta, Accounts Manager"),
        _stamp("stamp", "Kavya Textiles Accounts Dept"),
    ]),
]

FACTS2 = [
    # library_fines
    F("lf_late", "library_fines", "r_late", "The late fine is ₹2 per day per book.", ["2"], "What is the fine for returning a book late?", "किताब देर से लौटाने पर कितना जुर्माना है?", "book late return karne par fine kitna hai?", "late fine?"),
    F("lf_lost", "library_fines", "r_lost", "For a lost book you pay its cost plus ₹100.", ["100"], "What is charged for a lost book?", "किताब खो जाने पर कितना शुल्क लगता है?", "book kho jaye to kitna charge lagega?", "lost book charge?"),
    F("lf_member", "library_fines", "r_member", "The annual membership is ₹250 for students.", ["250"], "What is the annual membership fee for students?", "विद्यार्थियों के लिए वार्षिक सदस्यता शुल्क कितना है?", "students ka annual membership fee kitna hai?", "membership fee?"),
    F("lf_limit", "library_fines", "r_limit", "A member may borrow 3 books for 14 days.", ["3", "14"], "How many books can a member borrow?", "एक सदस्य कितनी किताबें ले सकता है?", "ek member kitni books le sakta hai?", "borrowing limit?"),
    F("lf_chief", "library_fines", "librarian", "The Chief Librarian is Mr. Anil Deshmukh.", ["anil|अनिल"], "Who is the Chief Librarian?", "मुख्य पुस्तकालयाध्यक्ष कौन हैं?", "chief librarian kaun hai?", "librarian name?"),
    # mess_menu
    F("ms_break", "mess_menu", "r_break", "Breakfast is from 7:30 AM to 9:00 AM.", ["7", "9"], "When is breakfast served?", "नाश्ता कब परोसा जाता है?", "breakfast kis time milta hai?", "breakfast time?"),
    F("ms_dinner", "mess_menu", "r_dinner", "Dinner is from 7:30 PM to 9:30 PM.", ["7", "9"], "What is the dinner timing?", "रात के भोजन का समय क्या है?", "dinner ka time kya hai?", "dinner time?"),
    F("ms_fee", "mess_menu", "fee", "The monthly mess fee is ₹3,500.", ["3500"], "What is the monthly mess fee?", "मासिक मेस शुल्क कितना है?", "monthly mess fee kitni hai?", "mess fee?"),
    F("ms_due", "mess_menu", "fee", "The mess fee is due by the 7th of each month.", ["7"], "By which date should the mess fee be paid?", "मेस शुल्क किस तारीख तक जमा करना है?", "mess fee kis date tak dena hai?", "fee due date?"),
    F("ms_sunday", "mess_menu", "special", "A special dinner is served on the first Sunday of every month.", ["sunday|रविवार"], "When is the special dinner served?", "विशेष रात्रिभोज कब होता है?", "special dinner kab hota hai?", "special dinner?"),
    # electricity_bill
    F("eb_amount", "electricity_bill", "amount", "The amount payable is ₹2,340.", ["2340"], "What is the amount payable on the bill?", "बिल में देय राशि कितनी है?", "bill mein payable amount kitna hai?", "bill amount?"),
    F("eb_units", "electricity_bill", "amount", "312 units were consumed.", ["312"], "How many units were consumed?", "कितनी यूनिट बिजली खर्च हुई?", "kitni units consume hui?", "units consumed?"),
    F("eb_due", "electricity_bill", "due", "The due date is 18 August 2026.", ["18", "aug|अगस्त"], "What is the last date to pay the bill?", "बिल जमा करने की अंतिम तिथि क्या है?", "bill pay karne ki last date kya hai?", "due date?"),
    F("eb_late", "electricity_bill", "due", "The late payment charge is ₹60.", ["60"], "What is the late payment charge?", "विलंब से भुगतान पर कितना शुल्क है?", "late payment charge kitna hai?", "late charge?"),
    F("eb_help", "electricity_bill", "helpline", "The helpline number is 1912.", ["1912"], "What is the helpline number?", "हेल्पलाइन नंबर क्या है?", "helpline number kya hai?", "helpline?"),
    # trip_circular
    F("tp_date", "trip_circular", "tr_date", "The trip leaves on 22 August 2026 for Jaipur.", ["22", "अगस्त|aug"], "When does the trip leave?", "भ्रमण कब रवाना होगा?", "trip kab jayegi?", "trip date?"),
    F("tp_fee", "trip_circular", "tr_fee", "The trip fee is ₹1,200 per student.", ["1200"], "What is the trip fee per student?", "प्रति विद्यार्थी भ्रमण शुल्क कितना है?", "trip ka fee per student kitna hai?", "trip fee?"),
    F("tp_time", "trip_circular", "tr_time", "The bus leaves at 6:00 AM.", ["6"], "At what time does the bus leave?", "बस कितने बजे रवाना होगी?", "bus kitne baje niklegi?", "bus time?"),
    F("tp_lead", "trip_circular", "tr_lead", "The coordinator is Prof. Mohan Lal Verma.", ["मोहन|mohan"], "Who is the trip coordinator?", "भ्रमण के समन्वयक कौन हैं?", "trip coordinator kaun hai?", "coordinator?"),
    F("tp_last", "trip_circular", "tr_last", "The last date to register is 16 August 2026.", ["16", "अगस्त|aug"], "What is the last date to register for the trip?", "भ्रमण के लिए नाम दर्ज कराने की अंतिम तिथि क्या है?", "trip ke liye registration ki last date kya hai?", "registration last date?"),
    # job_advert
    F("ja_company", "job_advert", "lh", "The company is Orion Software Solutions.", ["orion|ओरियन"], "Which company is hiring?", "कौन सी कंपनी भर्ती कर रही है?", "kaun si company hire kar rahi hai?", "hiring company?"),
    F("ja_post", "job_advert", "ja_post", "The post is Junior Backend Developer in Bengaluru.", ["backend", "bengaluru|bangalore"], "Which post is advertised?", "कौन सा पद विज्ञापित है?", "kaun sa post advertise hua hai?", "post?"),
    F("ja_pay", "job_advert", "ja_pay", "The salary is ₹6,00,000 to ₹8,00,000 a year.", ["600000", "800000"], "What is the annual salary range?", "वार्षिक वेतन सीमा क्या है?", "annual salary range kya hai?", "salary range?"),
    F("ja_last", "job_advert", "ja_date", "Resumes are due by 30 September 2026.", ["30", "sep|सितंबर"], "By when should the resume be sent?", "रिज़्यूमे कब तक भेजना है?", "resume kab tak bhejna hai?", "resume deadline?"),
    F("ja_interview", "job_advert", "ja_date", "Interviews are on 5 October 2026 at 10:00 AM.", ["5", "oct|अक्टूबर"], "When will the interviews be held?", "साक्षात्कार कब होंगे?", "interviews kab honge?", "interview date?"),
    # warranty_card
    F("wc_company", "warranty_card", "lh", "The company is Aqua Fresh Appliances.", ["aqua"], "Which company issued the warranty?", "वारंटी किस कंपनी ने दी है?", "warranty kis company ne di hai?", "issuer?"),
    F("wc_period", "warranty_card", "wc_period", "The warranty is 24 months.", ["24"], "How long is the warranty?", "वारंटी कितने समय की है?", "warranty kitne time ki hai?", "warranty period?"),
    F("wc_purchase", "warranty_card", "wc_period", "The purchase date is 9 March 2026.", ["9", "mar|मार्च"], "On what date was the product purchased?", "उत्पाद कब खरीदा गया था?", "product kab kharida gaya tha?", "purchase date?"),
    F("wc_care", "warranty_card", "wc_service", "Customer care is 1800 120 4455.", ["1800", "4455"], "What is the customer care number?", "कस्टमर केयर नंबर क्या है?", "customer care number kya hai?", "care number?"),
    F("wc_filter", "warranty_card", "wc_service", "A filter replacement costs ₹850 every 6 months.", ["850"], "What is the charge for replacing the filter cartridge?", "फ़िल्टर कार्ट्रिज बदलने का शुल्क कितना है?", "filter cartridge badalne ka charge kitna hai?", "filter charge?"),
    # event_invite
    F("ei_date", "event_invite", "ev_event", "The conference is on 14 November 2026.", ["14", "nov|नवंबर"], "When is the conference?", "सम्मेलन कब है?", "conference kab hai?", "conference date?"),
    F("ei_keynote", "event_invite", "ev_event", "The keynote speaker is Prof. Rekha Menon.", ["rekha|रेखा"], "Who will deliver the keynote address?", "मुख्य वक्तव्य कौन देंगे?", "keynote kaun dega?", "keynote speaker?"),
    F("ei_fee", "event_invite", "ev_fee", "The fee is ₹1,500 for faculty.", ["1500"], "What is the registration fee for faculty?", "शिक्षकों के लिए पंजीकरण शुल्क कितना है?", "faculty ke liye registration fee kitni hai?", "faculty fee?"),
    F("ei_scholar", "event_invite", "ev_fee", "The fee is ₹600 for research scholars.", ["600"], "What is the fee for research scholars?", "शोधार्थियों के लिए शुल्क कितना है?", "research scholars ki fee kitni hai?", "scholar fee?"),
    F("ei_invitee", "event_invite", "to", "The invitation is addressed to Dr. Sandeep Kulkarni.", ["sandeep|संदीप"], "Who is the invitation addressed to?", "निमंत्रण किसे संबोधित है?", "invitation kisko addressed hai?", "invitee?"),
    # insurance_letter
    F("il_policy", "insurance_letter", "in_policy", "The policy number is SLI-2214-9087.", ["2214"], "What is the policy number?", "पॉलिसी नंबर क्या है?", "policy number kya hai?", "policy no?"),
    F("il_sum", "insurance_letter", "in_policy", "The sum assured is ₹5,00,000.", ["500000"], "What is the sum assured?", "बीमा राशि कितनी है?", "sum assured kitna hai?", "sum assured?"),
    F("il_prem", "insurance_letter", "in_prem", "The renewal premium is ₹12,400.", ["12400"], "What is the renewal premium?", "नवीनीकरण प्रीमियम कितना है?", "renewal premium kitna hai?", "premium?"),
    F("il_renew", "insurance_letter", "in_policy", "The renewal date is 15 September 2026.", ["15", "sep|सितंबर"], "When is the renewal date?", "नवीनीकरण की तिथि क्या है?", "renewal date kya hai?", "renewal date?"),
    F("il_holder", "insurance_letter", "to", "The policyholder is Mrs. Pooja Bansal.", ["pooja|पूजा"], "Who is the policyholder?", "पॉलिसीधारक कौन है?", "policyholder kaun hai?", "holder name?"),
    # hostel_leave_hi
    F("hl_name", "hostel_leave_hi", "hl_name", "The student is Seema Pandey.", ["सीमा|seema"], "What is the student's name?", "छात्रा का नाम क्या है?", "student ka naam kya hai?", "student name?"),
    F("hl_room", "hostel_leave_hi", "hl_name", "Her room number is 27.", ["27"], "What is the room number?", "कमरा संख्या क्या है?", "room number kya hai?", "room no?"),
    F("hl_from", "hostel_leave_hi", "hl_leave", "Leave starts on 10 October 2026.", ["10", "अक्टूबर|oct"], "From when is the leave granted?", "अवकाश कब से स्वीकृत है?", "leave kab se mili hai?", "leave start?"),
    F("hl_back", "hostel_leave_hi", "hl_leave", "She must return by 19 October 2026.", ["19", "अक्टूबर|oct"], "By when must she return to the hostel?", "उन्हें छात्रावास में कब तक वापस आना है?", "hostel wapas kab tak aana hai?", "return date?"),
    F("hl_hostel", "hostel_leave_hi", "lh", "The hostel is the Government Girls Hostel.", ["girls|गर्ल्स"], "Which hostel issued the order?", "यह आदेश किस छात्रावास ने जारी किया?", "ye order kis hostel ne jaari kiya?", "hostel name?"),
    # course_registration (validation)
    F("cr_ml", "course_registration", "r_ml", "Machine Learning is taught by Dr. Farah Khan with 60 seats.", ["farah|फराह"], "Who teaches Machine Learning?", "मशीन लर्निंग कौन पढ़ाते हैं?", "machine learning kaun padhata hai?", "ML faculty?"),
    F("cr_cloud", "course_registration", "r_cloud", "Cloud Computing has 45 seats.", ["45"], "How many seats are there in Cloud Computing?", "क्लाउड कंप्यूटिंग में कितनी सीटें हैं?", "cloud computing mein kitni seats hain?", "cloud seats?"),
    F("cr_sec", "course_registration", "r_sec", "Cyber Security is taught by Dr. Hema Rao.", ["hema|हेमा"], "Who is the faculty for Cyber Security?", "साइबर सुरक्षा के शिक्षक कौन हैं?", "cyber security ka faculty kaun hai?", "security faculty?"),
    F("cr_close", "course_registration", "deadline", "Registration closes on 12 January 2027 at 5:00 PM.", ["12", "jan|जनवरी"], "When does registration close?", "पंजीकरण कब बंद होगा?", "registration kab band hoga?", "closing date?"),
    # salary_letter (validation)
    F("sa_name", "salary_letter", "sl_emp", "The employee is Mr. Imran Sheikh.", ["imran|इमरान"], "Who is the employee?", "कर्मचारी कौन है?", "employee kaun hai?", "employee?"),
    F("sa_since", "salary_letter", "sl_emp", "He has worked since 1 April 2019.", ["2019"], "Since when has he worked with the company?", "वह कंपनी में कब से कार्यरत हैं?", "wo company mein kab se kaam kar raha hai?", "working since?"),
    F("sa_gross", "salary_letter", "sl_pay", "The gross monthly salary is ₹74,500.", ["74500"], "What is the gross monthly salary?", "सकल मासिक वेतन कितना है?", "gross monthly salary kitni hai?", "gross salary?"),
    F("sa_net", "salary_letter", "sl_pay", "The net monthly salary is ₹68,450.", ["68450"], "What is the net monthly salary?", "शुद्ध मासिक वेतन कितना है?", "net monthly salary kitni hai?", "net salary?"),
    F("sa_company", "salary_letter", "lh", "The company is Kavya Textiles Pvt. Ltd.", ["kavya|काव्या"], "Which company issued the certificate?", "प्रमाणपत्र किस कंपनी ने जारी किया?", "certificate kis company ne diya hai?", "issuing firm?"),
]

UNANS2 = [
    U("u_lf_ebook", "library_fines", "near_miss", "What is the fine for returning an e-book late?", "ई-बुक देर से लौटाने पर कितना जुर्माना है?", "e-book late return par fine kitna hai?", "e-book fine?"),
    U("u_lf_reading", "library_fines", "off_topic", "Until what time does the reading room stay open in the evening?", "वाचनालय शाम को कितने बजे तक खुला रहता है?", "reading room shaam ko kitne baje tak khula rehta hai?", "reading room closing?"),
    U("u_lf_faculty", "library_fines", "near_miss", "How many books can a faculty member borrow?", "एक शिक्षक कितनी किताबें ले सकता है?", "faculty kitni books le sakta hai?", "faculty limit?"),
    U("u_ms_lunchfee", "mess_menu", "near_miss", "What is the cost of a single lunch for guests?", "अतिथि के लिए एक बार के दोपहर के भोजन का मूल्य क्या है?", "guest ke lunch ka cost kitna hai?", "guest lunch?"),
    U("u_ms_menu", "mess_menu", "near_miss", "What is on the menu for Monday lunch?", "सोमवार के दोपहर के भोजन में क्या मिलेगा?", "Monday lunch mein kya milega?", "Monday menu?"),
    U("u_ms_sec", "mess_menu", "near_miss", "What is the name of the mess secretary?", "मेस सचिव का नाम क्या है?", "mess secretary ka naam kya hai?", "secretary name?"),
    U("u_eb_meter", "electricity_bill", "near_miss", "What is the meter reading at the start of the period?", "अवधि की शुरुआत में मीटर रीडिंग क्या थी?", "start ki meter reading kya thi?", "opening reading?"),
    U("u_eb_tariff", "electricity_bill", "near_miss", "What is the tariff per unit?", "प्रति यूनिट दर क्या है?", "per unit rate kya hai?", "unit rate?"),
    U("u_eb_office", "electricity_bill", "off_topic", "Where is the nearest payment centre?", "निकटतम भुगतान केंद्र कहाँ है?", "nearest payment centre kahan hai?", "payment centre?"),
    U("u_tp_meal", "trip_circular", "near_miss", "Which hotel will the students stay in?", "विद्यार्थी किस होटल में रुकेंगे?", "students kis hotel mein rukenge?", "hotel name?"),
    U("u_tp_return", "trip_circular", "near_miss", "When will the bus return to the college?", "बस कॉलेज कब वापस आएगी?", "bus college wapas kab aayegi?", "return time?"),
    U("u_tp_refund", "trip_circular", "off_topic", "What is the refund policy for cancellations?", "रद्द करने पर धनवापसी की क्या नीति है?", "cancel karne par refund policy kya hai?", "refund policy?"),
    U("u_ja_exp", "job_advert", "near_miss", "How many years of experience are required for senior roles?", "वरिष्ठ पदों के लिए कितने वर्ष का अनुभव चाहिए?", "senior roles ke liye kitne saal ka experience chahiye?", "senior experience?"),
    U("u_ja_wfh", "job_advert", "near_miss", "Is remote work allowed for this position?", "क्या इस पद के लिए घर से काम करने की अनुमति है?", "kya is post ke liye remote work allowed hai?", "remote work?"),
    U("u_ja_venue", "job_advert", "near_miss", "What is the address of the interview venue?", "साक्षात्कार स्थल का पता क्या है?", "interview venue ka address kya hai?", "venue address?"),
    U("u_wc_price", "warranty_card", "near_miss", "What was the purchase price of the purifier?", "प्यूरीफायर का खरीद मूल्य क्या था?", "purifier ka purchase price kya tha?", "purchase price?"),
    U("u_wc_ext", "warranty_card", "near_miss", "Can the warranty be extended to 5 years?", "क्या वारंटी 5 वर्ष तक बढ़ाई जा सकती है?", "kya warranty 5 saal tak badh sakti hai?", "extended warranty?"),
    U("u_wc_dealer", "warranty_card", "near_miss", "What is the name of the dealer shop?", "डीलर की दुकान का नाम क्या है?", "dealer shop ka naam kya hai?", "dealer name?"),
    U("u_ei_speakers", "event_invite", "near_miss", "Who are the panel speakers on the second day?", "दूसरे दिन के पैनल वक्ता कौन हैं?", "doosre din ke panel speakers kaun hain?", "panel speakers?"),
    U("u_ei_late", "event_invite", "near_miss", "What is the late registration fee?", "विलंब से पंजीकरण का शुल्क कितना है?", "late registration fee kitni hai?", "late reg fee?"),
    U("u_ei_papers", "event_invite", "near_miss", "What is the deadline for paper submission?", "शोध पत्र जमा करने की अंतिम तिथि क्या है?", "paper submission ki deadline kya hai?", "paper deadline?"),
    U("u_il_nominee", "insurance_letter", "near_miss", "Who is the nominee of the policy?", "पॉलिसी का नामांकित व्यक्ति कौन है?", "policy ka nominee kaun hai?", "nominee?"),
    U("u_il_claim", "insurance_letter", "near_miss", "How many claims has the policyholder made?", "पॉलिसीधारक ने कितने दावे किए हैं?", "policyholder ne kitne claims kiye hain?", "claims made?"),
    U("u_il_bonus", "insurance_letter", "near_miss", "What bonus has been declared this year?", "इस वर्ष कितना बोनस घोषित हुआ है?", "is saal kitna bonus declare hua hai?", "bonus declared?"),
    U("u_hl_guardian", "hostel_leave_hi", "near_miss", "What is the guardian's phone number?", "अभिभावक का फ़ोन नंबर क्या है?", "guardian ka phone number kya hai?", "guardian phone?"),
    U("u_hl_dest", "hostel_leave_hi", "near_miss", "Where is the student going for the holidays?", "छात्रा छुट्टियों में कहाँ जा रही है?", "student chhuttiyon mein kahan ja rahi hai?", "destination?"),
    U("u_hl_warden", "hostel_leave_hi", "near_miss", "What is the warden's name?", "अधीक्षिका का नाम क्या है?", "warden ka naam kya hai?", "warden name?"),
    U("u_cr_fee", "course_registration", "near_miss", "What is the registration fee for an elective?", "इलेक्टिव के पंजीकरण का शुल्क कितना है?", "elective ka registration fee kitna hai?", "elective fee?"),
    U("u_cr_syll", "course_registration", "near_miss", "What is the syllabus of the Machine Learning course?", "मशीन लर्निंग का पाठ्यक्रम क्या है?", "machine learning ka syllabus kya hai?", "ML syllabus?"),
    U("u_cr_sem", "course_registration", "near_miss", "Which electives are offered in the fourth semester?", "चौथे सेमेस्टर में कौन से इलेक्टिव उपलब्ध हैं?", "fourth semester mein kaun se electives hain?", "fourth sem electives?"),
    U("u_sa_tax", "salary_letter", "near_miss", "How much income tax was deducted?", "कितना आयकर काटा गया?", "kitna income tax kata gaya?", "tax deducted?"),
    U("u_sa_loan", "salary_letter", "near_miss", "What loan amount has been requested?", "कितनी ऋण राशि माँगी गई है?", "kitna loan amount maanga gaya hai?", "loan amount?"),
    U("u_sa_leave", "salary_letter", "off_topic", "How many casual leaves does the employee get?", "कर्मचारी को कितनी आकस्मिक छुट्टियाँ मिलती हैं?", "employee ko kitni casual leaves milti hain?", "casual leaves?"),
]

VAL2 = {"course_registration", "salary_letter"}
