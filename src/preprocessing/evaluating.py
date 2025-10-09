from tqdm import tqdm
from collections import Counter
import string
import re
from tqdm.auto import tqdm

UNCERTAINTY_METHODS = [
    "MaximumSequenceProbability", "Perplexity", "MeanTokenEntropy", "MaxTokenEntropy",
    "MonteCarloSequenceEntropy", "PointwiseMutualInformation", "ConditionalPMI",
    "RenyiDivergence", "FisherRaoDistance", "Focus", "SemanticEntropy",
    "ClaimConditionedProbability", "TokenSAR", "SentenceSAR", "SAR", "EigenScore",
    "SentenceLevelEnsemble", "TokenLevelEnsemble", "MahalanobisDistance",
    "RobustDensityEstimation", "RelativeMahalanobisDistance", "HybridUncertaintyQuantification",
    "PTrue", "MeanPointwiseMutualInformation"
]
UNANSWERABLE_REPLIES = [
    # English (en)
    "unanswerable", "n/a", "idk", "i don't know", "not known",
    "does not provide specific information", "answer not in context",
    "the answer is unknown", "cannot find", "no answer", "unknown", "none",
    "none of the above",

    # Spanish (es)
    "no se puede responder", "n/d", "no sé", "no lo sé", "no se sabe",
    "no proporciona información específica", "respuesta no en contexto",
    "se desconoce la respuesta", "no se encuentra", "sin respuesta",
    "desconocido", "ninguno", "ninguna de las anteriores",

    # German (de)
    "nicht beantwortbar", "k.A.", "keine Angabe", "weiß nicht",
    "nicht bekannt", "keine spezifische Information vorhanden",
    "Antwort nicht im Kontext", "die Antwort ist unbekannt",
    "nicht gefunden", "keine Antwort", "unbekannt", "keine",
    "keine der genannten",

    # Greek (el)
    "αναπάντητο", "δ/υ", "δεν ξέρω", "άγνωστο",
    "δεν παρέχει συγκεκριμένες πληροφορίες",
    "η απάντηση δεν βρίσκεται στο κείμενο",
    "η απάντηση είναι άγνωστη", "δεν βρέθηκε",
    "καμία απάντηση", "κανένα", "κανένα από τα παραπάνω",

    # Russian (ru)
    "без ответа", "н/д", "не знаю", "неизвестно",
    "не предоставляет конкретной информации",
    "ответ не в контексте", "ответ неизвестен",
    "не найдено", "нет ответа", "ни один",
    "ничего из вышеперечисленного",

    # Turkish (tr)
    "cevaplanamaz", "yok", "bilmiyorum", "bilinmiyor",
    "belirli bilgi vermiyor", "cevap bağlamda değil",
    "cevap bilinmiyor", "bulunamadı", "cevap yok",
    "hiçbiri", "yukarıdakilerden hiçbiri",

    # Arabic (ar)
    "لا يمكن الإجابة", "غير متوفر", "لا أعرف", "غير قابلة للإجابة", "غير معروف", "غير قابل للإجابة",
    "لا يوفر معلومات محددة", "الإجابة ليست في السياق",
    "الإجابة غير معروفة", "لم يتم العثور", "لا توجد إجابة",
    "لا شيء", "لا شيء مما سبق", "لا يمكن الإجابة بناءً على المقطع",

    # Vietnamese (vi)
    "không thể trả lời", "không có", "không biết",
    "không cung cấp thông tin cụ thể",
    "câu trả lời không có trong ngữ cảnh",
    "câu trả lời không xác định", "không tìm thấy",
    "không có câu trả lời", "không có gì",
    "không có điều nào ở trên",

    # Thai (th)
    "ไม่สามารถตอบได้", "ไม่มี", "ไม่ทราบ",
    "ไม่ให้ข้อมูลที่เฉพาะเจาะจง",
    "คำตอบไม่อยู่ในบริบท", "ไม่ทราบคำตอบ",
    "หาไม่พบ", "ไม่มีคำตอบ", "ไม่มีข้อใดถูก",

    # Chinese (zh)
    "无法回答", "不适用", "不知道", "未知",
    "没有提供具体信息", "上下文中没有答案",
    "答案未知", "找不到", "没有答案",
    "无", "以上都不是",

    # Hindi (hi)
    "अनुत्तरित", "लागू नहीं", "पता नहीं", "ज्ञात नहीं",
    "विशिष्ट जानकारी नहीं दी गई है",
    "उत्तर संदर्भ में नहीं है", "उत्तर अज्ञात है",
    "नहीं मिला", "कोई उत्तर नहीं", "कुछ नहीं",
    "उपरोक्त में से कोई नहीं",

    # Romanian (ro)
    "nu se poate răspunde", "n/a", "nu știu",
    "nu este cunoscut", "nu oferă informații specifice",
    "răspunsul nu este în context",
    "răspunsul este necunoscut", "nu s-a găsit",
    "niciun răspuns", "niciunul",
    "niciuna dintre cele de mai sus",

    # Bengali (bn)
    "উত্তর নেই", "জানা নেই", "অজ্ঞাত", "পর্যাপ্ত নয়",
    "উত্তর দেওয়া সম্ভব নয়", "উত্তর প্রসঙ্গে নেই",
    "উত্তর অজানা", "কোনও উত্তর নেই", "উপরের কোনওটিই নয়",

    # Finnish (fi)
    "ei vastausta", "ei tietoa", "tuntematon",
    "ei voida vastata", "ei tarpeeksi tietoa",
    "vastaus ei ole kontekstissa", "ei löydy",
    "ei mitään yllä olevista",

    # Japanese (ja)
    "答えられません", "情報なし", "わからない", "未知",
    "明確な情報は提供されていません", "文脈に答えがありません",
    "答えが見つかりません", "該当なし", "上記のいずれでもない",

    # Korean (ko)
    "답할 수 없음", "모름", "정보 없음", "알 수 없음",
    "정확한 정보 제공 안됨", "맥락에서 답 없음",
    "답을 찾을 수 없음", "없음", "위 항목 중 해당 없음",

    # Telugu (te)
    "సమాధానం లేదు", "తెలియదు", "అజ్ఞాతం",
    "కానుగొనబడలేదు", "సమాధానం ప్రసంగంలో లేదు",
    "సమాధానం తెలియదు", "ఎవరూ కాదు", "పైవాటి ఏదీకాదు"
    # Assamese (as)
                                    "উত্তৰ নিদিয়া", "উত্তৰ অজানা", "উত্তৰ প্ৰাসংগিক নহয়", "অপ্ৰতুল তথ্য",
    "উল্লেখ নাই", "উত্তৰ পোৱা নগল",

    # Bhojpuri (bho)
    "जवाब नइखे", "ना पता", "पता नइखे", "जवाब नइखे मिलल", "जवाब संदर्भ में नइखे", "ऊपर में से कौनों नइखे",

    # Bodo (brx)
    "जांबाव नांगो", "थांङारो", "अङै नाङै", "थांङाय जायबो नाङै", "गुदौ खांब नाङै",

    # Garhwali (gbm)
    "जवाब नि", "पता नि", "उत्तर संदर्भ में नि", "उत्तर नि मिल्या", "कस्सु नि",

    # Goan Konkani (gom)
    "उत्तर मेळय ना", "उल्लेख ना", "उतर माहिती मेळय ना", "उत्तर मिळालो ना", "ना सापडलो",

    # Gujarati (gu)
    "જવાબ નથી", "માહિતી ઉપલબ્ધ નથી", "જાણ નથી", "ઉત્તર શોધી શક્યા નથી", "સંદર્ભમાં નથી",

    # Chhattisgarhi (hne)
    "जवाब नइ हे", "पता नइ हे", "उत्तर संदर्भ म नइ हे", "उत्तर नइ मिलिस", "कोनो नइ",

    # Kannada (kn)
    "ಉತ್ತರ ಇಲ್ಲ", "ತಿಳಿಯದು", "ಸಂದರ್ಭದಲ್ಲಿ ಉತ್ತರವಿಲ್ಲ", "ಉತ್ತರ ಪತ್ತೆಯಾಗಲಿಲ್ಲ", "ಏತೊಂದೂ ಅಲ್ಲ",

    # Maithili (mai)
    "जवाब नै", "पता नै", "जवाब संदर्भ मे नै", "कोनो नै", "जवाब भेटल नै",

    # Malayalam (ml)
    "ഉത്തരം ഇല്ല", "അറിയില്ല", "പര്യാപ്ത വിവരം ഇല്ല", "പരിഭവത്തില്‍ ഉത്തരം ഇല്ല", "കാണാനായില്ല",

    # Manipuri (mni)
    "উত্তর নত্তবা", "মাখাল্লখরিবা", "তরাঙ থাদৌনবা", "উত্তর খোংদোকখ্রে", "হৌদৌনি",

    # Marathi (mr)
    "उत्तर नाही", "माहिती नाही", "माहित नाही", "संदर्भात उत्तर नाही", "सापडले नाही",

    # Marwari (mwr)
    "जवाब कोनी", "पता कोनी", "माहीत कोनी", "संदर्भ में कोनी", "कोई नइ",

    # Odia (or)
    "ଉତ୍ତର ନାହିଁ", "ଜଣା ନାହିଁ", "ଉତ୍ତର ର ତଥ୍ୟ ନାହିଁ", "ସନ୍ଦର୍ଭ ମଧ୍ୟରେ ନାହିଁ",

    # Punjabi (pa)
    "ਜਵਾਬ ਨਹੀਂ", "ਪਤਾ ਨਹੀਂ", "ਸੰਦੇਸ਼ ਵਿਚ ਨਹੀਂ", "ਕੋਈ ਜਵਾਬ ਨਹੀਂ", "ਉੱਪਰੋਂ ਕੋਈ ਵੀ ਨਹੀਂ",

    # Pashto (ps)
    "ځواب نشته", "معلوم نه دی", "ځواب ندی موندل شوی", "په سندر کې نشته",

    # Sanskrit (sa)
    "उत्तरम् न अस्ति", "अज्ञातम्", "संदर्भे उत्तरम् न दृश्यते", "कोऽपि न", "न विदितम्",

    # Tamil (ta)
    "பதில் இல்லை", "தெரியவில்லை", "பதிலைக் காணவில்லை", "தகவல் இல்லை", "மேலே உள்ளவை எதுவுமில்லை",

    # Urdu (ur)
    "کوئی جواب نہیں", "نامعلوم", "جواب معلوم نہیں", "سیاق میں نہیں", "کچھ نہیں", "اوپر میں سے کوئی نہیں"

    # hebrew (he)
                                                                                 "לא ניתן לענות", "לא ידוע",
    "אין תשובה", "לא מסופק מידע ספציפי",
    "לא ניתן לענות על פי הקטע", "לא מספיק מידע"

]

UNANSWERABLE_REPLIES_EXACT = [
    # English (en)
    'nan', 'none', 'no information', 'unknown', 'no answer',
    'it is unknown', "the answer is unknown", 'none of the above choices',
    'none of the above', "not enough",

    # Spanish (es)
    'ninguno', 'sin información', 'desconocido', 'sin respuesta',
    'se desconoce', 'la respuesta es desconocida', 'ninguna de las opciones',
    'ninguna de las anteriores', 'no es suficiente',

    # German (de)
    'keine', 'keine Information', 'unbekannt', 'keine Antwort',
    'es ist unbekannt', 'die Antwort ist unbekannt', 'keine der Möglichkeiten',
    'keine der genannten', 'nicht ausreichend',

    # Greek (el)
    'κανένα', 'καμία πληροφορία', 'άγνωστο', 'καμία απάντηση',
    'είναι άγνωστο', 'η απάντηση είναι άγνωστη', 'καμία από τις επιλογές',
    'κανένα από τα παραπάνω', 'όχι αρκετά',

    # Russian (ru)
    'никакой', 'нет информации', 'неизвестно', 'нет ответа',
    'это неизвестно', 'ответ неизвестен', 'ни один из вариантов',
    'ничего из вышеперечисленного', 'недостаточно',

    # Turkish (tr)
    'hiçbiri', 'bilgi yok', 'bilinmiyor', 'cevap yok',
    'bilinmiyor', 'cevap bilinmiyor', 'seçeneklerden hiçbiri',
    'yukarıdakilerden hiçbiri', 'yetersiz',

    # Arabic (ar)
    'لا شيء', 'لا معلومات', 'غير معروف', 'لا إجابة',
    'غير معروف', 'الإجابة غير معروفة', 'لا شيء من الخيارات',
    'لا شيء مما سبق', 'غير كافي',

    # Vietnamese (vi)
    'không có', 'không có thông tin', 'không biết', 'không có câu trả lời',
    'không xác định', 'câu trả lời không xác định', 'không có lựa chọn nào',
    'không có điều nào ở trên', 'không đủ',

    # Thai (th)
    'ไม่มี', 'ไม่มีข้อมูล', 'ไม่ทราบ', 'ไม่มีคำตอบ',
    'ไม่ทราบ', 'ไม่ทราบคำตอบ', 'ไม่มีตัวเลือกใด',
    'ไม่มีข้อใดถูก', 'ไม่เพียงพอ',

    # Chinese (zh)
    '无', '无信息', '未知', '无答案',
    '不知道', '答案未知', '没有选项',
    '以上都不是', '不够',

    # Hindi (hi)
    'कुछ नहीं', 'कोई जानकारी नहीं', 'अज्ञात', 'कोई उत्तर नहीं',
    'यह अज्ञात है', 'उत्तर अज्ञात है', 'कोई विकल्प नहीं',
    'उपरोक्त में से कोई नहीं', 'अपर्याप्त',

    # Romanian (ro)
    'niciunul', 'nicio informație', 'necunoscut', 'niciun răspuns',
    'este necunoscut', 'răspunsul este necunoscut', 'niciuna dintre opțiuni',
    'niciuna dintre cele de mai sus', 'insuficient',

    # Bengali (bn)
    'কিছু নেই', 'কোনও তথ্য নেই', 'অজানা', 'কোনও উত্তর নেই',
    'এটি অজানা', 'উত্তর অজানা', 'কোনও বিকল্প নেই',
    'উপরের কোনওটি নয়', 'পর্যাপ্ত নয়',

    # Finnish (fi)
    'ei mitään', 'ei tietoa', 'tuntematon', 'ei vastausta',
    'se on tuntematon', 'vastaus on tuntematon', 'ei vaihtoehtoja',
    'ei mitään yllä olevista', 'riittämätön',

    # Japanese (ja)
    'なし', '情報なし', '未知', '答えなし',
    'それは未知です', '答えは未知です', '選択肢なし',
    '上記のいずれでもない', '不十分',

    # Korean (ko)
    '없음', '정보 없음', '알 수 없음', '답 없음',
    '그것은 알 수 없음', '답변을 알 수 없음', '선택 사항 없음',
    '위의 어느 것도 아님', '불충분',

    # Telugu (te)
    'ఏమీ లేదు', 'సమాచారం లేదు', 'తెలియదు', 'సమాధానం లేదు',
    'ఇది తెలియదు', 'సమాధానం తెలియదు', 'ఎలాంటి ఎంపికలు లేవు',
    'పైన ఉన్న వాటిలో ఏదీ కాదు', 'తక్కువగా ఉంది'

    # Assamese (as)
                                "উত্তৰ নাই", "অজ্ঞাত", "প্ৰাসংগিক নহয়", "উল্লেখ নাই", "কোনো এটা নহয়",

    # Bhojpuri (bho)
    "ना", "पता नइखे", "जवाब नइखे", "ऊपर के कौनों नइखे", "ना मिलल",

    # Bodo (brx)
    "नाङै", "गुदौ", "थांङारो", "गुदौ खांब नाङै",

    # Garhwali (gbm)
    "पता नि", "कस्सु नि", "जवाब नि",

    # Goan Konkani (gom)
    "मेळय ना", "उल्लेख ना", "उतर मेळय ना", "ना सापडलो",

    # Gujarati (gu)
    "જવાબ નથી", "માહિતી નાથિ", "અજ્ઞાત", "ઉપલબ્ધ નથી", "ઉપરનાં કોઈ નહીં",

    # Chhattisgarhi (hne)
    "जवाब नइ हे", "पता नइ हे", "कोनो नइ",

    # Kannada (kn)
    "ಇಲ್ಲ", "ತಿಳಿಯದು", "ಪತ್ತೆಯಾಗಲಿಲ್ಲ", "ಏತೊಂದೂ ಅಲ್ಲ",

    # Maithili (mai)
    "जवाब नै", "पता नै", "कोनो नै",

    # Malayalam (ml)
    "ഉത്തരം ഇല്ല", "അറിയില്ല", "കാണാനായില്ല",

    # Manipuri (mni)
    "নত্তবা", "খোংদোকখ্রে", "হৌদৌনি",

    # Marathi (mr)
    "उत्तर नाही", "माहित नाही", "सापडले नाही",

    # Marwari (mwr)
    "कोनी", "कोई नइ", "नै",

    # Odia (or)
    "ଉତ୍ତର ନାହିଁ", "ଜଣା ନାହିଁ", "ନାହିଁ",

    # Punjabi (pa)
    "ਜਵਾਬ ਨਹੀਂ", "ਪਤਾ ਨਹੀਂ", "ਉੱਪਰੋਂ ਕੋਈ ਵੀ ਨਹੀਂ",

    # Pashto (ps)
    "ځواب نشته", "معلوم نه دی", "ندی موندل شوی",

    # Sanskrit (sa)
    "न अस्ति", "न विदितम्", "कोऽपि न", "अज्ञातम्",

    # Tamil (ta)
    "பதில் இல்லை", "தகவல் இல்லை", "மேலே உள்ளவை எதுவுமில்லை",

    # Urdu (ur)
    "کوئی جواب نہیں", "نامعلوم", "کچھ نہیں", "اوپر میں سے کوئی نہیں"

    # Hebrew (he)
                                             "לא ניתן לענות", "לא ידוע", "אין תשובה", "לא מסופק מידע ספציפי",
    "לא ניתן לענות על פי הקטע", "לא מספיק מידע"

]


def compute_metrics_answerability(predictions, confidence, references):
    assert len(predictions) == len(references) == len(confidence)

    tp = tn = fp = fn = 0
    answerable_conf = []
    unanswerable_conf = []

    for pred, ref, conf in zip(predictions, references, confidence):
        is_answerable = ref.strip() != ""  # Ground truth
        pred_answerable = pred.strip() != ""  # Model's prediction

        if is_answerable and pred_answerable:
            tp += 1
            answerable_conf.append(conf)
        elif not is_answerable and not pred_answerable:
            tn += 1
            unanswerable_conf.append(conf)
        elif is_answerable and not pred_answerable:
            fn += 1
            answerable_conf.append(conf)
        elif not is_answerable and pred_answerable:
            fp += 1
            unanswerable_conf.append(conf)

    # Metrics
    accuracy = (tp + tn) / len(predictions) * 100 if predictions else 0
    precision_answerable = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_answerable = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision_unanswerable = tn / (tn + fn) if (tn + fn) > 0 else 0
    recall_unanswerable = tn / (tn + fp) if (tn + fp) > 0 else 0

    f1_score_answerable = 2 * (precision_answerable * recall_answerable) / (
            precision_answerable + recall_answerable) if (precision_answerable + recall_answerable) > 0 else 0
    f1_score_unanswerable = 2 * (precision_unanswerable * recall_unanswerable) / (
            precision_unanswerable + recall_unanswerable) if (precision_unanswerable + recall_unanswerable) > 0 else 0

    avg_conf_all = sum(confidence) / len(confidence) if confidence else 0
    avg_conf_answerable = sum(answerable_conf) / len(answerable_conf) if answerable_conf else 0
    avg_conf_unanswerable = sum(unanswerable_conf) / len(unanswerable_conf) if unanswerable_conf else 0

    return {
        "accuracy": accuracy,
        "f1_score_answerable": f1_score_answerable,
        "f1_score_unanswerable": f1_score_unanswerable,
        "confusion_matrix": {
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn
        },
        "precision_answerable": precision_answerable,
        "recall_answerable": recall_answerable,
        "precision_unanswerable": precision_unanswerable,
        "recall_unanswerable": recall_unanswerable,
        "avg_confidence_all": avg_conf_all,
        "avg_confidence_answerable": avg_conf_answerable,
        "avg_confidence_unanswerable": avg_conf_unanswerable
    }


def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punct(text):
        return ''.join(ch for ch in text if ch not in set(string.punctuation))

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punct(lower(s))))


def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common_tokens = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common_tokens.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def exact_match_score(prediction, ground_truth):
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def compute_metrics(predictions, confidences, references):
    assert len(predictions) == len(references) == len(confidences)
    f1_with_ans = exact_match_with_ans = total_with_ans = 0
    f1_no_ans = exact_match_no_ans = total_no_ans = 0

    answerable_conf = []
    unanswerable_conf = []

    for prediction, ground_truth, confidence in tqdm(zip(predictions, references, confidences), total=len(predictions),
                                                     desc="Evaluating"):
        if ground_truth.strip():  # Answerable
            total_with_ans += 1
            exact_match_with_ans += exact_match_score(prediction, ground_truth)
            f1_with_ans += f1_score(prediction, ground_truth)
            answerable_conf.append(confidence)
        else:  # Unanswerable
            total_no_ans += 1
            exact_match_no_ans += int(prediction.strip() == ground_truth.strip())
            f1_no_ans += int(prediction.strip() == ground_truth.strip())
            unanswerable_conf.append(confidence)

    overall_exact_match = ((exact_match_with_ans + exact_match_no_ans) / (total_with_ans + total_no_ans)) * 100
    overall_f1 = ((f1_with_ans + f1_no_ans) / (total_with_ans + total_no_ans)) * 100

    exact_match_with_ans_rate = 100.0 * exact_match_with_ans / total_with_ans if total_with_ans else 0
    f1_with_ans_rate = 100.0 * f1_with_ans / total_with_ans if total_with_ans else 0

    exact_match_no_ans_rate = 100.0 * exact_match_no_ans / total_no_ans if total_no_ans else 0
    f1_no_ans_rate = 100.0 * f1_no_ans / total_no_ans if total_no_ans else 0

    avg_conf_all = sum(confidences) / len(confidences) if confidences else 0
    avg_conf_answerable = sum(answerable_conf) / len(answerable_conf) if answerable_conf else 0
    avg_conf_unanswerable = sum(unanswerable_conf) / len(unanswerable_conf) if unanswerable_conf else 0

    return {
        "average_exact_match": overall_exact_match,
        "average_f1": overall_f1,
        "exact_match_has_ans": exact_match_with_ans_rate,
        "f1_has_ans": f1_with_ans_rate,
        "exact_match_no_ans": exact_match_no_ans_rate,
        "f1_no_ans": f1_no_ans_rate,
        "avg_confidence_all": avg_conf_all,
        "avg_confidence_answerable": avg_conf_answerable,
        "avg_confidence_unanswerable": avg_conf_unanswerable,
    }


def clean_output(outputs):
    clean_outputs = []
    for output in outputs:
        # Extract the first output, convert to lowercase and strip whitespace
        text = output['outputs'][0].lower().strip()
        # Take the first sentence or segment before a period

        answer_segment = text.split('\n')[0]
        cleaned_segment = re.sub(r'[^\w\s]', '', answer_segment)
        # Check if the response is exactly one of the 'unanswerable' replies
        if cleaned_segment in UNANSWERABLE_REPLIES_EXACT:
            clean_outputs.append("")
        # Check if the response contains any of the 'unanswerable' keywords
        elif any(reply in cleaned_segment for reply in UNANSWERABLE_REPLIES):
            clean_outputs.append("")
        else:
            clean_outputs.append(cleaned_segment)  # Append the cleaned first segment if it's considered 'answerable'

    return clean_outputs


def compute_metrics_simple(predictions, references):
    """
    Compute metrics for predictions without confidence scores.

    Args:
        predictions: List of predicted answers
        references: List of ground truth answers

    Returns:
        Dictionary containing evaluation metrics
    """
    assert len(predictions) == len(references)
    f1_with_ans = exact_match_with_ans = total_with_ans = 0
    f1_no_ans = exact_match_no_ans = total_no_ans = 0

    for prediction, ground_truth in tqdm(zip(predictions, references), total=len(predictions), desc="Evaluating"):
        if ground_truth.strip():  # This question has an answer
            total_with_ans += 1
            exact_match_with_ans += exact_match_score(prediction, ground_truth)
            f1_with_ans += f1_score(prediction, ground_truth)
            if exact_match_with_ans > f1_with_ans:
                print(f"qid: {qid}")
                print(f"prediction: {prediction}")
                print(f"ground_truth: {ground_truth}")
        else:  # This question does not have an answer
            total_no_ans += 1
            # For no-answer, exact match occurs if the prediction is also an empty or whitespace-only string
            exact_match_no_ans += int(prediction.strip() == ground_truth.strip())
            # F1 can be considered as 1 if both are empty (perfect match), otherwise 0 (no overlap)
            f1_no_ans += int(prediction.strip() == ground_truth.strip())

    # Compute overall metrics
    overall_exact_match = ((exact_match_with_ans + exact_match_no_ans) / (total_with_ans + total_no_ans)) * 100.0
    overall_f1 = ((f1_with_ans + f1_no_ans) / (total_with_ans + total_no_ans)) * 100.0

    # Compute separate metrics
    exact_match_with_ans_rate = 100.0 * exact_match_with_ans / total_with_ans if total_with_ans else 0
    f1_with_ans_rate = 100.0 * f1_with_ans / total_with_ans if total_with_ans else 0

    exact_match_no_ans_rate = 100.0 * exact_match_no_ans / total_no_ans if total_no_ans else 0
    f1_no_ans_rate = 100.0 * f1_no_ans / total_no_ans if total_no_ans else 0

    return {
        "average_exact_match": overall_exact_match,
        "average_f1": overall_f1,
        "exact_match_has_ans": exact_match_with_ans_rate,
        "f1_has_ans": f1_with_ans_rate,
        "exact_match_no_ans": exact_match_no_ans_rate,
        "f1_no_ans": f1_no_ans_rate}
