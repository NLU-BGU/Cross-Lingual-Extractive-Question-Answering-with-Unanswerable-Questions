import psutil
import torch
import GPUtil
import os
import logging
from typing import List, Dict
import json
import lm_polygraph.estimators as estimators

# Set the logging level to INFO
logging.basicConfig(level=logging.INFO)

PROMPT_TYPES = ["Regular-Prompt", "Hint-Prompt", "Hint-Prompt_Ablation", "Hint-Translate-Prompt",
                'Hint-Translate-Prompt_Ablation', "CoT-Prompt", "Ablation1", "Ablation2", "Answerability",
                "Regular-Prompt-CoT", "Hint-Prompt-CoT", "Ablation1-CoT", "Ablation2-CoT", "Answerability-CoT"]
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
]

LANGUAGE_DICT = {
    "ar": "Arabic",
    "as": "Assamese",
    "bho": "Bhojpuri",
    "bn": "Bengali",
    "brx": "Bodo",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "gbm": "Garhwali",
    "gom": "Goan Konkani",
    "gu": "Gujarati",
    "hi": "Hindi",
    "hne": "Chhattisgarhi",
    "ja": "Japanese",
    "kn": "Kannada",
    "ko": "Korean",
    "mai": "Maithili",
    "ml": "Malayalam",
    "mni": "Manipuri",
    "mr": "Marathi",
    "mwr": "Marwari",
    "or": "Odia",
    "pa": "Punjabi",
    "ps": "Pashto",
    "ro": "Romanian",
    "ru": "Russian",
    "sa": "Sanskrit",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tr": "Turkish",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh": "Chinese"
}


def get_instruction(prompt_dict, prompt_type):
    if prompt_type in ["Ablation1", "Ablation1-CoT"]:
        return prompt_dict[f"instructions-Hint-Prompt"]
    elif prompt_type in ["Ablation2", "Ablation2-CoT"]:
        return prompt_dict["instructions-Regular-Prompt"]
    else:
        return prompt_dict[f"instructions-{prompt_type.replace('-CoT', '')}"]


def get_data_type_instances(raw_data, data_type):
    if data_type == "un-answerable":
        return [elem for elem in raw_data.dataset if elem['answerable'] == 'no']
    elif data_type == "answerable":
        return [elem for elem in raw_data.dataset if elem['answerable'] == 'yes']
    elif data_type == "all":
        return [elem for elem in raw_data.dataset]
    else:
        raise Exception(f"unrecognized data_type: {data_type}")


def make_demo(item, prompt, instruction=None, answer_related_prompts=None, test=False, language1=None, language2=None):
    prompt = prompt.replace("{INST}", instruction)
    prompt = prompt.replace("{HINT_ADD}", answer_related_prompts['instructions-Hint-additions'])

    prompt = prompt.replace("{P}", item["Passage"])
    prompt = prompt.replace("{Q}", item["Question"])
    if not test:
        prompt = prompt.replace("{LANG}", LANGUAGE_DICT['en'])
        prompt = prompt.replace("{LANG1}", LANGUAGE_DICT['en'])
        prompt = prompt.replace("{LANG2}", LANGUAGE_DICT['en'])
        prompt = prompt.replace("{A}", answer_related_prompts['answer_format'])
        prompt = prompt.replace("{FIN_A}", item['Answer'])
        prompt = prompt.replace("{CoT}", item['CoT'])
        prompt = prompt.replace("{NO_ANSWER}", answer_related_prompts['no-answer-response'])
    else:
        if language1:
            prompt = prompt.replace("{LANG}", LANGUAGE_DICT[language2])
            prompt = prompt.replace("{LANG1}", LANGUAGE_DICT[language1])
            prompt = prompt.replace("{LANG2}", LANGUAGE_DICT[language2])
        prompt = prompt.replace("{A}", "")
        prompt = f"{prompt}\n {answer_related_prompts['prompt_suffix']}"
    return prompt.strip()


def construct_prompts(prompt_dict: Dict, raw_data: List[Dict], zero_shot: bool, data_type: str, prompt_variant: str,
                      demo_variant: str = None, language1=None, language2=None):
    """
    prompt_dict: dictionary with prompt-related information (instructions, demonstrations, etc.)
    raw_data: the actual current instances
    zero_shot: whether zero shot
    data_type: "answerable" or "un-answerable"
    prompt_variant: either one of "variant1", "variant2", "variant3"
    demo_variant: (relevant for the few-shot experiments) which icl examples variant to take (either one of "1", "2", "3")
    """
    # get relevant raw data (either answerable or un-answerable)
    raw_data = get_data_type_instances(raw_data, data_type)
    # get relevant prompt types
    if zero_shot:
        relevant_prompt_types = [p for p in PROMPT_TYPES if not p.endswith("CoT") and not "Ablation" in p]
    else:
        relevant_prompt_types = [p for p in PROMPT_TYPES if p != "CoT-Prompt"]
    # get relevant prompt_suffix (in few-shot - prompt ends with "Answer:")
    prompt_suffix = "" if zero_shot else "Answer:"
    # get relevant prompt_stucture (in few shot - starts with "Instructions:" whereas in zero shot - directly starts with the actual instructions)
    prompt_stucture = prompt_dict['demo_prompt_zero_shot'] if zero_shot else prompt_dict['demo_prompt_few_shot']
    # get all instances' prompts
    all_prompts = []
    answers = []
    for instance in raw_data:
        instance_item = {'Passage': instance['context'],
                         'Question': instance['question'],
                         'Answer': instance['answer']}
        updated_instance = {'id': instance['id']}
        # updated_instance.update(json.loads(instance['additional_data']))
        for prompt_type in relevant_prompt_types:
            # get relevant instructions (the replace - to also treat the CoT versions in the few-shot setting)
            instruction = get_instruction(prompt_dict, prompt_type)

            head_prompt = ""
            answer_related_prompts = {
                'answer_format': prompt_dict['CoT-format'] if prompt_type.endswith("CoT") else prompt_dict[
                    'non-CoT-format'],
                'prompt_suffix': prompt_suffix,
                'instructions-Hint-additions': prompt_dict['instructions-Hint-additions'][prompt_variant],
                'no-answer-response': prompt_dict['no-answer-response'][
                    prompt_variant] if not "Answerability" in prompt_type else 'unanswerable'}
            # Generate the demonstration part (for the few-shot)
            if not zero_shot:
                curr_demos_variant = prompt_dict['demos'][f'demos-v{demo_variant}']
                if "Answerability" in prompt_type:  # replace answerable demonstration's answer to "answerable"
                    relevant_demos = [{key: value if key != "Answer" else "answerable." for key, value in
                                       curr_demos_variant['answerable-1'].items()}]
                else:
                    relevant_demos = [curr_demos_variant['answerable-1'], curr_demos_variant['answerable-2'],
                                      curr_demos_variant['un-answerable']]

                for demo in relevant_demos:
                    curr_prompt_demo = make_demo(item=demo,
                                                 prompt=prompt_stucture,
                                                 instruction=instruction,
                                                 answer_related_prompts=answer_related_prompts,
                                                 test=False,
                                                 language1=language1,
                                                 language2=language2)

                    head_prompt += curr_prompt_demo
                    head_prompt += prompt_dict["demo_sep"]

            # Generate the actual instance part
            head_prompt += make_demo(item=instance_item,
                                     prompt=prompt_stucture,
                                     instruction=instruction,
                                     answer_related_prompts=answer_related_prompts,
                                     test=True,
                                     language1=language1,
                                     language2=language2
                                     )

            updated_instance.update({prompt_type: head_prompt})
        all_prompts.append(updated_instance)
        answers.append(instance['answer'])

    return all_prompts, answers


def get_max_memory():
    """Get the maximum memory available for the currently visible GPU cards GPU, as well as, CPU for loading models."""
    max_memory_dict = dict()

    # GPU
    # Get list of GPUs that are visible to the process
    visible_devices = os.getenv('CUDA_VISIBLE_DEVICES')
    if visible_devices:
        visible_devices = [int(dev) for dev in visible_devices.split(',')]
    else:
        # If CUDA_VISIBLE_DEVICES is not set, consider all GPUs as visible
        visible_devices = list(range(len(GPUtil.getGPUs())))

    # Get list of all GPUs (both visible and not visible)
    gpus = GPUtil.getGPUs()

    visible_gpu_cnt = 0
    for i, gpu in enumerate(gpus):
        if i in visible_devices:
            free_in_GB = int(gpu.memoryFree / 1024)

            if visible_gpu_cnt == 0:  # the first card needs more memory
                if free_in_GB < 40:
                    raise Exception("Make sure you first visible GPU card has at least 40GiB available in memory.")
                max_memory = f'{free_in_GB - 20}GiB'
            else:
                if free_in_GB < 30:
                    raise Exception("Make sure all you visible GPU cards have at least 20GiB available in memory.")
                max_memory = f'{free_in_GB - 10}GiB'

            max_memory_dict[visible_gpu_cnt] = max_memory
            visible_gpu_cnt += 1

    # CPU
    available_memory = psutil.virtual_memory().available

    # Convert bytes to gigabytes for easier reading
    available_memory_gb = available_memory / (1024 ** 3)

    if available_memory_gb < 100:
        raise Exception("Make sure there are at least 100GiB available in the CPU memory.")
    max_memory_dict['cpu'] = f"{min(int(available_memory_gb / 2), 100)}GiB"

    gpu_max_memory_used_str = "\n".join(
        [f"card {str(visible_devices[gpu_i])}: {max_memory_dict[gpu_i]}" for gpu_i in range(len(max_memory_dict) - 1)])
    max_memory_used_str = f"GPU:\n{gpu_max_memory_used_str}\nCPU:\n{max_memory_dict['cpu']}"
    logging.info(f'max memory used:\n{max_memory_used_str}')
    return max_memory_dict


def get_uncertainty_method(name: str):
    """
    Dynamically load an uncertainty estimation class by name from lm_polygraph.estimators.

    Args:
        name (str): The class name of the uncertainty estimation method.

    Returns:
        An instance of the corresponding uncertainty estimator.

    Raises:
        ValueError: If the method name is not in the list of supported methods.
        ImportError: If the class is not found in lm_polygraph.estimators.
    """
    if name not in UNCERTAINTY_METHODS:
        raise ValueError(
            f"Unknown uncertainty method: '{name}'. Must be one of:\n{UNCERTAINTY_METHODS}"
        )

    try:
        method_cls = getattr(estimators, name)
        return method_cls()
    except AttributeError:
        raise ImportError(
            f"Uncertainty method '{name}' not found in 'lm_polygraph.estimators'."
        )