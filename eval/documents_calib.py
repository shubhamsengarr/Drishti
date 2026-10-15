"""Phase 12: CALIBRATION documents. They exist only to choose the fine-tuned reranker's refusal threshold.

Never trained on, never part of a reported comparison. Different institutions, people, numbers and topics from the training,
validation, held-out test and real test documents. Questions follow the evaluation protocol (en / hi / hinglish, roughly a third
unanswerable near-misses), because the threshold is applied to that kind of question.
"""
from __future__ import annotations

from eval.documents import Doc, _h1, _h1hi, _h2, _hdr, _letterhead, _p, _prose, _row, _stamp
from eval.documents_train import F, U

CALIB_DOCS: list[Doc] = [
    Doc("gym_notice", "Campus gym notice", seed=501, family="calib_notice", blocks=[
        _h1("title", "SPORTS COMPLEX - CAMPUS GYMNASIUM"),
        _p("gy_hours", "The gym is open from 6:00 AM to 9:00 PM on all days except Tuesday, when it is closed for maintenance."),
        _p("gy_fee", "The monthly membership fee is ₹400 for students and ₹700 for staff, payable at the sports office."),
        _p("gy_trainer", "Personal guidance is available from the fitness trainer, Mr. Harish Negi, between 5:00 PM and 8:00 PM."),
        _p("gy_rules", "Members must wear sports shoes and carry a towel. Bags are not allowed on the workout floor."),
    ]),
    Doc("revaluation", "Revaluation fee table", seed=511, family="calib_notice", cols=[(50, 290), (300, 420), (430, 545)], blocks=[
        _h1("title", "EXAMINATION CELL - REVALUATION AND PHOTOCOPY"),
        _p("intro", "Applications for the December 2026 examinations are invited on the following terms."),
        _hdr("hdr", "Service", "Fee", "Last date"),
        _row("r_reval", "Revaluation of answer book", "₹750", "8 Jan 2027"),
        _row("r_copy", "Photocopy of answer book", "₹300", "5 Jan 2027"),
        _row("r_verify", "Verification of marks", "₹200", "5 Jan 2027"),
        _p("result", "Revised results will be declared within 30 days of the last date."),
    ]),
    Doc("blood_camp_hi", "Blood donation camp (Hindi)", seed=521, family="calib_notice", blocks=[
        _h1hi("title", "रक्तदान शिविर"),
        _p("bc_when", "रक्तदान शिविर 4 दिसंबर 2026 को प्रातः 9:00 बजे से कॉलेज के पुस्तकालय भवन में आयोजित किया जाएगा।"),
        _p("bc_age", "18 से 60 वर्ष की आयु के स्वस्थ व्यक्ति, जिनका वज़न कम से कम 50 किलोग्राम हो, रक्तदान कर सकते हैं।"),
        _p("bc_cert", "प्रत्येक रक्तदाता को एक प्रमाण पत्र और जलपान दिया जाएगा।"),
        _p("bc_contact", "पंजीकरण के लिए एनएसएस समन्वयक डॉ. कविता जोशी से संपर्क करें।"),
    ]),
    Doc("scholarship_award", "Scholarship award letter", seed=531, family="calib_letter", blocks=[
        _letterhead("lh", "Narmada Education Trust", "Supporting learners since 1998"),
        _p("date", "Date: 02-11-2026"),
        _p("to", "To, Ms. Divya Raghavan, B.Sc. Physics, Second Year"),
        _prose("sa_award", "We are happy to inform you that you have been selected for the Narmada Merit Scholarship for the year 2026-27. "
               "The scholarship amount is ₹45,000, which will be paid in a single instalment."),
        _prose("sa_pay", "The amount will be transferred to your bank account by 15 December 2026. To keep the scholarship next year you must "
               "maintain a CGPA of at least 8.0."),
        _p("sign", "R. Iyengar, Secretary"),
        _stamp("stamp", "Narmada Education Trust"),
    ]),
    Doc("service_invoice", "Vehicle service invoice", seed=541, family="calib_letter", blocks=[
        _letterhead("lh", "Speedway Motors", "Authorised two-wheeler service centre"),
        _p("inv", "Invoice No: SM/2026/7781 · Date: 19-09-2026"),
        _p("cust", "Customer: Mr. Prakash Rawat · Vehicle: MP09 KX 4412"),
        _prose("si_work", "Work done: engine oil change, brake pad replacement and chain adjustment. Labour charges ₹850 and spare parts ₹5,930."),
        _prose("si_total", "Total amount payable: ₹6,780. The next free service is due at 25,000 km or on 19 March 2027, whichever is earlier."),
        _p("sign", "Service Advisor: Ritu Saxena"),
        _stamp("stamp", "Speedway Motors Indore"),
    ]),
    Doc("seminar_circular", "Seminar circular", seed=551, family="calib_letter", blocks=[
        _h1("title", "DEPARTMENT OF CIVIL ENGINEERING"),
        _h2("sub", "CIRCULAR - GUEST SEMINAR ON EARTHQUAKE-RESISTANT DESIGN"),
        _prose("se_when", "A guest seminar on earthquake-resistant design will be held on 27 January 2027 at 11:00 AM in Seminar Hall B. "
               "The speaker is Dr. Anupam Ghosh from the National Institute of Disaster Management."),
        _prose("se_reg", "Attendance is compulsory for final-year students. Others may register with the department office by 22 January 2027; "
               "seats are limited to 120."),
        _p("sign", "Prof. S. Bhardwaj, Head of Department"),
    ]),
    Doc("appointment_hi", "Appointment letter (Hindi)", seed=561, family="calib_letter", blocks=[
        _letterhead("lh", "Gramin Vikas Sanstha", "Bhopal"),
        _h1hi("title", "नियुक्ति पत्र"),
        _p("ref", "क्रमांक: GVS/HR/2026/112"),
        _prose("ap_post", "श्री अमित चौहान को संस्था में फील्ड समन्वयक के पद पर नियुक्त किया जाता है। उनका मासिक वेतन ₹32,000 होगा।"),
        _prose("ap_join", "उन्हें 1 दिसंबर 2026 को सीहोर स्थित क्षेत्रीय कार्यालय में कार्यभार ग्रहण करना होगा। परिवीक्षा अवधि तीन माह की होगी।"),
        _p("sign", "निदेशक"),
        _stamp("stamp", "Gramin Vikas Sanstha Bhopal"),
    ]),
    Doc("tender_notice", "Canteen tender notice", seed=571, family="calib_notice", blocks=[
        _h1("title", "TENDER NOTICE - RUNNING OF STAFF CANTEEN"),
        _p("tn_scope", "Sealed bids are invited from experienced caterers for running the staff canteen for a period of two years."),
        _p("tn_emd", "Each bid must be accompanied by an earnest money deposit of ₹25,000 by demand draft."),
        _p("tn_due", "Bids must reach the Estate Office by 3:00 PM on 18 February 2027 and will be opened the same day at 4:00 PM."),
        _p("tn_contact", "For details contact the Estate Officer, Mr. Rajiv Thakur."),
    ]),
]

CALIB_FACTS = [
    F("gy_hours", "gym_notice", "gy_hours", "The gym is open 6 AM to 9 PM.", ["6", "9"], "What are the gym timings?", "जिम का समय क्या है?", "gym ka time kya hai?", "-"),
    F("gy_closed", "gym_notice", "gy_hours", "The gym is closed on Tuesday.", ["tuesday|मंगलवार"], "On which day is the gym closed?", "जिम किस दिन बंद रहता है?", "gym kis din band rehta hai?", "-"),
    F("gy_fee", "gym_notice", "gy_fee", "The student fee is ₹400 a month.", ["400"], "What is the monthly gym fee for students?", "विद्यार्थियों के लिए जिम का मासिक शुल्क कितना है?", "students ke liye gym fee kitni hai?", "-"),
    F("gy_trainer", "gym_notice", "gy_trainer", "The trainer is Mr. Harish Negi.", ["harish|हरीश"], "Who is the fitness trainer?", "फिटनेस ट्रेनर कौन हैं?", "fitness trainer kaun hai?", "-"),
    F("rv_fee", "revaluation", "r_reval", "Revaluation costs ₹750.", ["750"], "What is the revaluation fee?", "पुनर्मूल्यांकन शुल्क कितना है?", "revaluation fee kitni hai?", "-"),
    F("rv_copy", "revaluation", "r_copy", "A photocopy costs ₹300.", ["300"], "What is the fee for a photocopy of the answer book?", "उत्तर पुस्तिका की फोटोकॉपी का शुल्क कितना है?", "answer book ki photocopy ka fee kitna hai?", "-"),
    F("rv_last", "revaluation", "r_reval", "The last date for revaluation is 8 Jan 2027.", ["8", "jan|जनवरी"], "What is the last date to apply for revaluation?", "पुनर्मूल्यांकन के लिए आवेदन की अंतिम तिथि क्या है?", "revaluation ki last date kya hai?", "-"),
    F("rv_result", "revaluation", "result", "Results come within 30 days.", ["30"], "Within how many days will revised results be declared?", "संशोधित परिणाम कितने दिनों में घोषित होंगे?", "revised result kitne din mein aayega?", "-"),
    F("bc_when", "blood_camp_hi", "bc_when", "The camp is on 4 December 2026.", ["4", "दिसंबर|dec"], "When is the blood donation camp?", "रक्तदान शिविर कब है?", "blood donation camp kab hai?", "-"),
    F("bc_age", "blood_camp_hi", "bc_age", "Donors must be 18 to 60 years old.", ["18", "60"], "What is the age limit for donors?", "रक्तदान के लिए आयु सीमा क्या है?", "blood donate karne ki age limit kya hai?", "-"),
    F("bc_weight", "blood_camp_hi", "bc_age", "Donors must weigh at least 50 kg.", ["50"], "What is the minimum weight to donate blood?", "रक्तदान के लिए न्यूनतम वज़न कितना होना चाहिए?", "blood donate karne ke liye minimum weight kitna hai?", "-"),
    F("bc_contact", "blood_camp_hi", "bc_contact", "Contact Dr. Kavita Joshi.", ["कविता|kavita"], "Whom should I contact to register?", "पंजीकरण के लिए किससे संपर्क करें?", "registration ke liye kisse contact karein?", "-"),
    F("sa_amount", "scholarship_award", "sa_award", "The scholarship is ₹45,000.", ["45000"], "What is the scholarship amount?", "छात्रवृत्ति की राशि कितनी है?", "scholarship amount kitna hai?", "-"),
    F("sa_student", "scholarship_award", "to", "The student is Ms. Divya Raghavan.", ["divya|दिव्या"], "Who has been awarded the scholarship?", "छात्रवृत्ति किसे मिली है?", "scholarship kisko mili hai?", "-"),
    F("sa_date", "scholarship_award", "sa_pay", "The money is paid by 15 December 2026.", ["15", "dec|दिसंबर"], "By when will the amount be transferred?", "राशि कब तक भेजी जाएगी?", "amount kab tak transfer hoga?", "-"),
    F("sa_cgpa", "scholarship_award", "sa_pay", "A CGPA of at least 8.0 is required.", ["8"], "What CGPA is needed to keep the scholarship?", "छात्रवृत्ति बनाए रखने के लिए कितना सीजीपीए चाहिए?", "scholarship ke liye kitna CGPA chahiye?", "-"),
    F("si_total", "service_invoice", "si_total", "The total is ₹6,780.", ["6780"], "What is the total amount payable?", "कुल देय राशि कितनी है?", "total payable amount kitna hai?", "-"),
    F("si_labour", "service_invoice", "si_work", "Labour charges are ₹850.", ["850"], "How much are the labour charges?", "लेबर चार्ज कितना है?", "labour charge kitna hai?", "-"),
    F("si_next", "service_invoice", "si_total", "The next service is at 25,000 km or 19 March 2027.", ["25000|25,000"], "When is the next free service due?", "अगली मुफ्त सर्विस कब है?", "agli free service kab hai?", "-"),
    F("si_customer", "service_invoice", "cust", "The customer is Mr. Prakash Rawat.", ["prakash|प्रकाश"], "Who is the customer?", "ग्राहक कौन है?", "customer kaun hai?", "-"),
    F("se_date", "seminar_circular", "se_when", "The seminar is on 27 January 2027.", ["27", "jan|जनवरी"], "When is the guest seminar?", "अतिथि संगोष्ठी कब है?", "guest seminar kab hai?", "-"),
    F("se_speaker", "seminar_circular", "se_when", "The speaker is Dr. Anupam Ghosh.", ["anupam|अनुपम"], "Who is the speaker?", "वक्ता कौन हैं?", "speaker kaun hai?", "-"),
    F("se_seats", "seminar_circular", "se_reg", "Seats are limited to 120.", ["120"], "How many seats are available?", "कितनी सीटें उपलब्ध हैं?", "kitni seats available hain?", "-"),
    F("se_reg", "seminar_circular", "se_reg", "Register by 22 January 2027.", ["22", "jan|जनवरी"], "By when must others register?", "अन्य लोगों को कब तक पंजीकरण कराना है?", "baaki logon ko kab tak register karna hai?", "-"),
    F("ap_name", "appointment_hi", "ap_post", "The appointee is Mr. Amit Chauhan.", ["अमित|amit"], "Who has been appointed?", "किसकी नियुक्ति हुई है?", "kiski appointment hui hai?", "-"),
    F("ap_salary", "appointment_hi", "ap_post", "The monthly salary is ₹32,000.", ["32000"], "What is the monthly salary?", "मासिक वेतन कितना है?", "monthly salary kitni hai?", "-"),
    F("ap_join", "appointment_hi", "ap_join", "Joining is on 1 December 2026.", ["1", "दिसंबर|dec"], "When must he join?", "उन्हें कब कार्यभार ग्रहण करना है?", "unhe kab join karna hai?", "-"),
    F("ap_probation", "appointment_hi", "ap_join", "Probation is three months.", ["तीन|3|three"], "How long is the probation period?", "परिवीक्षा अवधि कितनी है?", "probation period kitna hai?", "-"),
    F("tn_emd", "tender_notice", "tn_emd", "The EMD is ₹25,000.", ["25000"], "What is the earnest money deposit?", "बयाना राशि कितनी है?", "earnest money deposit kitna hai?", "-"),
    F("tn_due", "tender_notice", "tn_due", "Bids are due by 3 PM on 18 February 2027.", ["18", "feb|फरवरी"], "What is the last date for submitting bids?", "बोली जमा करने की अंतिम तिथि क्या है?", "bid submit karne ki last date kya hai?", "-"),
    F("tn_period", "tender_notice", "tn_scope", "The contract is for two years.", ["two|2|दो"], "For how long is the canteen contract?", "कैंटीन का अनुबंध कितने समय का है?", "canteen contract kitne time ka hai?", "-"),
    F("tn_contact", "tender_notice", "tn_contact", "Contact Mr. Rajiv Thakur.", ["rajiv|राजीव"], "Who is the contact person?", "संपर्क व्यक्ति कौन है?", "contact person kaun hai?", "-"),
]

CALIB_UNANSWERABLE = [
    U("cu_gy_pool", "gym_notice", "near_miss", "Is there a swimming pool membership fee?", "क्या स्विमिंग पूल का सदस्यता शुल्क है?", "swimming pool ki membership fee hai kya?", "-"),
    U("cu_gy_locker", "gym_notice", "near_miss", "How much is the locker rent?", "लॉकर का किराया कितना है?", "locker ka rent kitna hai?", "-"),
    U("cu_rv_retotal", "revaluation", "near_miss", "What is the fee for re-totalling?", "पुनर्गणना का शुल्क कितना है?", "re-totalling ka fee kitna hai?", "-"),
    U("cu_rv_online", "revaluation", "near_miss", "Can the fee be paid online?", "क्या शुल्क ऑनलाइन जमा किया जा सकता है?", "kya fee online pay ho sakti hai?", "-"),
    U("cu_bc_hb", "blood_camp_hi", "near_miss", "What is the minimum haemoglobin level required?", "न्यूनतम हीमोग्लोबिन स्तर कितना चाहिए?", "minimum haemoglobin kitna chahiye?", "-"),
    U("cu_bc_leave", "blood_camp_hi", "near_miss", "Will donors get a day's leave?", "क्या रक्तदाताओं को एक दिन की छुट्टी मिलेगी?", "kya donors ko chhutti milegi?", "-"),
    U("cu_sa_renew", "scholarship_award", "near_miss", "How many years is the scholarship renewable for?", "छात्रवृत्ति कितने वर्षों तक नवीनीकृत हो सकती है?", "scholarship kitne saal tak renew hogi?", "-"),
    U("cu_sa_bank", "scholarship_award", "near_miss", "Which bank account will receive the money?", "राशि किस बैंक खाते में जाएगी?", "paisa kis bank account mein aayega?", "-"),
    U("cu_si_warranty", "service_invoice", "near_miss", "What is the warranty on the brake pads?", "ब्रेक पैड पर कितनी वारंटी है?", "brake pads par kitni warranty hai?", "-"),
    U("cu_si_gst", "service_invoice", "near_miss", "How much GST was charged?", "कितना जीएसटी लगाया गया?", "kitna GST laga?", "-"),
    U("cu_se_cert", "seminar_circular", "near_miss", "Will participants get a certificate?", "क्या प्रतिभागियों को प्रमाणपत्र मिलेगा?", "kya participants ko certificate milega?", "-"),
    U("cu_se_fee", "seminar_circular", "near_miss", "Is there a registration fee for the seminar?", "क्या संगोष्ठी का पंजीकरण शुल्क है?", "seminar ki registration fee hai kya?", "-"),
    U("cu_ap_hra", "appointment_hi", "near_miss", "How much house rent allowance is given?", "कितना मकान किराया भत्ता मिलेगा?", "HRA kitna milega?", "-"),
    U("cu_ap_notice", "appointment_hi", "near_miss", "What is the notice period for resignation?", "इस्तीफे के लिए नोटिस अवधि कितनी है?", "resignation ka notice period kitna hai?", "-"),
    U("cu_tn_turnover", "tender_notice", "near_miss", "What minimum annual turnover must a bidder have?", "बोलीदाता का न्यूनतम वार्षिक टर्नओवर कितना होना चाहिए?", "bidder ka minimum turnover kitna hona chahiye?", "-"),
    U("cu_tn_rent", "tender_notice", "near_miss", "What is the monthly rent for the canteen space?", "कैंटीन स्थान का मासिक किराया कितना है?", "canteen space ka monthly rent kitna hai?", "-"),
]
