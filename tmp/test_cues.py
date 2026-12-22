import re

PAST_EVENT_CUES = re.compile(
    r"\b(?:tug['`]?il\w*|vafot\w*|o['`]?l\w*|yashagan\w*|bo['`]?lib\s+o['`]?tgan|"
    r"qo['`]?lga\s+kirit\w*|kirit\w*|kashf\s+et\w*|yarat\w*|quril\w*|tashkil\s+et\w*|"
    r"asos\s+sol\w*|jang\w*|urush\w*|hukmronlik\w*|sulola\w*)\b",
    re.IGNORECASE,
)

REAL_TIME_CUES = re.compile(
    r"(?:"
    r"\b(?:bugun\w*|hozir\w*|ertaga|joriy\s+(?:yil|sana|vaqt|oy|hafta)|"
    r"soat\s+necha\w*|vaqt\s+qancha\w*|hafta\s+kuni\w*|qaysi\s+sana\b|sana\s+necha\b|"
    r"valyuta\s+kurs\w*|dollar\s+kurs\w*|ob[- ]?havo\w*|"
    r"(?:so['`]?nggi|oxirgi)\s+yangilik\w*|yangiliklar\w*)\b"
    r"|"
    r"\b(?:ariza\w*|shartnoma\w*|murojaatnoma\w*|qaror\w*|bildirishnoma\w*|bayonnoma\w*|"
    r"tilxat\w*|ishonchnoma\w*|buyruq\w*|tushuntirish\s+xati|rasmiy\s+xat|rasmiy\s+hujjat)\b"
    r")",
    re.IGNORECASE,
)

def test_should_attach(msg):
    if not msg:
        return False
    norm = msg.lower()
    if PAST_EVENT_CUES.search(norm):
        return False
    return bool(REAL_TIME_CUES.search(norm))

queries = [
    ("bugun qaysi sana?", True),
    ("hozir soat necha bo'ldi?", True),
    ("bugungi yangiliklar qanday?", True),
    ("ariza yozib ber", True),
    ("Alisher Navoiy qaysi sanada tug'ilgan?", False),
    ("Amir Temur nechanchi yilda vafot etgan?", False),
    ("javohir sindarov shaxmat tojini nechanchi sanada qo'lga kiritdi qisqa javob ber", False),
    ("O'zbekiston mustaqilligi qachon e'lon qilingan?", False),
]

for q, expected in queries:
    res = test_should_attach(q)
    status = "OK" if res == expected else "FAIL"
    print(f"[{status}] {q:70s} -> {res} (expected {expected})")
