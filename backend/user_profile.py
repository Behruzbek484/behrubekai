"""
Yaxlit Foydalanuvchi Profili (Unified Cross-Session User Profile) dvigateli.

Sof funksional modul:
- O'zbek va ingliz tillaridagi suhbat xabarlaridan foydalanuvchi profili signallarini ajratadi:
  ism, murojaat usuli, taqiqlangan murojaatlar, kasb/rol, texnologiyalar (tech_stack),
  javob uslubi, til talabi va eslab qolingan shaxsiy faktlar.
- Ziddiyatlarni "eng so'nggi ko'rsatma ustuvor" qoidasi bilan hal qiladi:
  masalan, "Murod Dada deb chaqir" -> "Murod Dada deb chaqirishingni taqiqlayman" ->
  "Mening ismim Murod, Dear Murod deb chaqirsang bo'ladi" zanjiridan
  {name: "Murod", preferred_address: "Dear Murod", forbidden_addresses: ["Murod Dada"]}
  ko'rinishida yagona, ziddiyatsiz profil hosil qiladi.
- Model prompti uchun ixcham va aniq `<user_profile>` blokini shakllantiradi.
"""

from __future__ import annotations

import copy
import re
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from uzbek_nlp import UZBEK_STOPWORDS, normalize_uzbek_text


DEFAULT_USER_PROFILE: Dict[str, Any] = {
    "name": "",
    "preferred_address": "",
    "forbidden_addresses": [],
    "role": "",
    "tech_stack": [],
    "response_style": "",
    "language_pref": "",
    "pinned_facts": [],
    "custom_notes": "",
    "updated_at": "",
}

_NAME_STOPWORDS = {
    "nima", "kim", "qanday", "qaysi", "edi", "ekan", "emish", "deb", "deya",
    "yaxshi", "yomon", "bor", "yoq", "yo'q", "ha", "salom", "assalom", "assalomu",
    "alik", "rahmat", "uzr", "kechir", "meni", "menga", "mening", "sening",
    "dear", "chaqir", "chaqirma", "chaqirsang", "ayt", "aytma", "murojaat",
    "foydalanuvchi", "user", "model", "ai", "bot", "assistant", "admin",
    "haqida", "bilan", "uchun", "ham", "lekin", "ammo", "va", "yoki", "bu",
    "shu", "o'sha", "osha", "bundan", "buyon", "endi", "doim", "har", "faqat",
    "ismim", "ismi", "name", "is", "my", "am", "the", "a", "an", "not",
}

_ADDRESS_LEADING_NOISE = {
    "meni", "menga", "mening", "men", "bundan", "buyon", "endi", "boshqa",
    "hech", "qachon", "aslo", "doim", "har", "faqat", "shunchaki", "oddiy",
    "iltimos", "please", "va", "yoki", "lekin", "ammo", "esa", "ham", "yana",
    "keyin", "avval", "oldin", "endi", "shu", "bu", "o'sha", "osha",
    "ismim", "ismini", "sen", "siz", "menga", "qayta",
}

_ADDRESS_REJECT_EXACT = {
    "bunday", "shunday", "unday", "nima", "nimadir", "qanday", "kim", "nimaga",
    "nega", "hech narsa", "narsa", "gap", "soz", "so'z", "ism", "nom",
    "it", "that", "this", "what", "who", "anything", "something", "me",
}

_REVOCATION_MARKERS = (
    "taqiqlayman", "taqiq", "chaqirma", "chaqirmang", "chaqirishingni taqiq",
    "chaqirishni taqiq", "chaqirish mumkin emas", "aytma", "aytmang",
    "murojaat qilma", "murojaat qilmang", "atama", "atamang",
    "don't call", "do not call", "stop calling", "never call", "ban calling",
)

_SELF_TECH_CONTEXT_MARKERS = (
    "men ", "mening ", "ishlayman", "yozaman", "foydalanaman", "ishlataman",
    "o'rganayapman", "organayapman", "o'rganaman", "organaman", "dasturchi",
    "muhandis", "developer", "engineer", "stack", "stek", "texnologiya",
    "loyiham", "loyihalarim", "asosiy tilim", "kasbim", "i use", "i code",
    "my stack", "i work with", "working with",
)

_CANONICAL_TECH_PATTERNS: List[Tuple[str, str]] = [
    (r"\bpython\b", "Python"),
    (r"\btypescript\b|\bts\b", "TypeScript"),
    (r"\bjavascript\b|\bjs\b", "JavaScript"),
    (r"\breact(?:\.js)?\b", "React"),
    (r"\bnext\.?js\b", "Next.js"),
    (r"\bvue(?:\.js)?\b", "Vue"),
    (r"\bsvelte\b", "Svelte"),
    (r"\bfastapi\b", "FastAPI"),
    (r"\bdjango\b", "Django"),
    (r"\bflask\b", "Flask"),
    (r"\bnode\.?js\b", "Node.js"),
    (r"\bexpress(?:\.js)?\b", "Express"),
    (r"\bpostgresql\b|\bpostgres\b", "PostgreSQL"),
    (r"\bsqlite\b", "SQLite"),
    (r"\bmysql\b", "MySQL"),
    (r"\bmongodb\b|\bmongo\b", "MongoDB"),
    (r"\bredis\b", "Redis"),
    (r"\bsql\b", "SQL"),
    (r"\btailwind(?:\s*css)?\b", "Tailwind CSS"),
    (r"\bhtml\b", "HTML/CSS"),
    (r"\bcss\b", "HTML/CSS"),
    (r"\bc\+\+\b|\bcpp\b", "C++"),
    (r"\bc#\b|\bcsharp\b", "C#"),
    (r"\bgolang\b", "Go"),
    (r"\brust\b", "Rust"),
    (r"\bjava\b", "Java"),
    (r"\bkotlin\b", "Kotlin"),
    (r"\bswift\b", "Swift"),
    (r"\bflutter\b", "Flutter"),
    (r"\bdocker\b", "Docker"),
    (r"\blinux\b", "Linux"),
    (r"\bgit\b", "Git"),
]

_ROLE_KEYWORDS = (
    "dasturchi", "muhandis", "o'qituvchi", "oqituvchi", "talaba", "o'quvchi",
    "oquvchi", "dizayner", "tahlilchi", "menejer", "arxitektor", "tadqiqotchi",
    "developer", "engineer", "designer", "student", "teacher", "programmer",
    "analyst", "architect", "devops", "qa",
)


def create_empty_profile() -> Dict[str, Any]:
    return copy.deepcopy(DEFAULT_USER_PROFILE)


def _collapse_ws(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "")).strip()


def _title_phrase(phrase: str) -> str:
    words = _collapse_ws(phrase).split()
    out: List[str] = []
    for w in words:
        if not w:
            continue
        if w.isupper() and len(w) <= 4:
            out.append(w)
        else:
            out.append(w[0].upper() + w[1:].lower())
    return " ".join(out)


def _dedupe_ci(items: Iterable[str], *, max_items: int, max_len: int) -> List[str]:
    result: List[str] = []
    seen: set[str] = set()
    for raw in items:
        clean = _collapse_ws(str(raw or ""))[:max_len]
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(clean)
        if len(result) >= max_items:
            break
    return result


def _clean_address_phrase(raw_phrase: str) -> str:
    cleaned = _collapse_ws(raw_phrase).strip(".,!?;:\"'`()[]{}«»")
    if not cleaned:
        return ""
    tokens = cleaned.split()
    while tokens and tokens[0].lower().strip(".,!?;:'\"") in _ADDRESS_LEADING_NOISE:
        tokens.pop(0)
    while tokens and tokens[-1].lower().strip(".,!?;:'\"") in {"deb", "deya", "bilan", "va", "yoki"}:
        tokens.pop()
    if not tokens or len(tokens) > 4:
        return ""
    joined = " ".join(tokens).strip(".,!?;:\"'`()[]{}")
    low = joined.lower()
    if len(low) < 2 or low in _ADDRESS_REJECT_EXACT or low in UZBEK_STOPWORDS:
        return ""
    if all(t.lower() in _ADDRESS_REJECT_EXACT or t.lower() in UZBEK_STOPWORDS for t in tokens):
        return ""
    _task_noise = {
        "kod", "koding", "kodni", "yoz", "yozib", "ber", "bering", "qil", "qilib",
        "fayl", "faylni", "dastur", "dasturni", "ilova", "sayt", "html", "css", "js",
        "python", "javascript", "javob", "javobni", "tushuntir", "tahrirla", "qo'sh",
    }
    if any(t.lower().strip(".,!?;:'\"") in _task_noise for t in tokens):
        return ""
    return _title_phrase(joined)[:48]


def _extract_name_from_clause(clause_norm: str) -> str:
    patterns = (
        r"\b(?:mening\s+ismim|ismim)\s*(?:[:=\-]\s*|\s+)([a-zA-Z'‘’\-]+(?:\s+[a-zA-Z'‘’\-]+)?)",
        r"\bmy\s+name\s+is\s+([a-zA-Z'\-]+(?:\s+[a-zA-Z'\-]+)?)",
    )
    for pat in patterns:
        m = re.search(pat, clause_norm, re.IGNORECASE)
        if not m:
            continue
        raw_cand = _collapse_ws(m.group(1)).strip(".,!?;:\"'")
        # Agar ism ortidan "deb", "va", "meni", "dear" kabi davomiy so'z ilinib qolsa kesib tashlaymiz
        parts: List[str] = []
        for tok in raw_cand.split():
            tl = tok.lower().strip(".,!?;:\"'")
            if not tl or tl in _NAME_STOPWORDS or tl in UZBEK_STOPWORDS:
                break
            if len(tl) < 2 or not re.match(r"^[a-zA-Z'‘’\-]+$", tl):
                break
            parts.append(tok)
            if len(parts) >= 2:
                break
        if parts:
            return _title_phrase(" ".join(parts))[:48]
    return ""


def _extract_role_from_clause(clause_norm: str) -> str:
    low = clause_norm.lower()
    # "kasbim: backend dasturchi"
    m_kasb = re.search(r"\b(?:kasbim|lavozimim|mutaxassisligim)\s*(?:[:=\-]\s*|\s+)([a-zA-Z0-9'‘’\-\s]{3,50})", clause_norm, re.IGNORECASE)
    if m_kasb:
        cand = _collapse_ws(m_kasb.group(1)).strip(".,!?;:\"'")
        cand = re.sub(r"\b(bo'lib\s+ishlayman|sifatida\s+ishlayman|ishlayman)\b.*$", "", cand, flags=re.IGNORECASE).strip()
        cand = re.sub(r"(?:siman|iman|man)$", "", cand, flags=re.IGNORECASE).strip()
        if 3 <= len(cand) <= 48 and cand.lower() not in UZBEK_STOPWORDS:
            return cand[0].upper() + cand[1:]

    # "men backend dasturchiman", "men full-stack developer man", "men talabaman"
    role_union = "|".join(re.escape(k) for k in _ROLE_KEYWORDS)
    m_men = re.search(
        rf"\b(?:men|o'zim|ozim|i\s+am|i'm)\s+(?:a\s+|an\s+)?((?:[a-zA-Z0-9'‘’\-]+\s+){{0,2}}(?:{role_union}))(?:man|siman|iman|y?man)?\b",
        clause_norm,
        re.IGNORECASE,
    )
    if m_men:
        cand = _collapse_ws(m_men.group(1))
        # Oldindagi yordamchi so'zlarni olib tashlash ("hozirda", "asosan", "yosh")
        tokens = cand.split()
        while len(tokens) > 1 and tokens[0].lower() in {"hozirda", "hozir", "asosan", "oddiy", "haqiqiy", "shu", "bu"}:
            tokens.pop(0)
        cand = " ".join(tokens).strip()
        if 3 <= len(cand) <= 48:
            return cand[0].upper() + cand[1:]

    # "... bo'lib ishlayman" / "... sifatida ishlayman"
    m_work = re.search(
        r"\b([a-zA-Z0-9'‘’\-]+(?:\s+[a-zA-Z0-9'‘’\-]+){0,2})\s+(?:bo'lib|bolib|sifatida)\s+ishlayman\b",
        low,
    )
    if m_work:
        cand = _collapse_ws(m_work.group(1))
        if 3 <= len(cand) <= 48 and cand not in UZBEK_STOPWORDS:
            return cand[0].upper() + cand[1:]

    return ""


def _extract_tech_stack(text_norm: str) -> List[str]:
    low = text_norm.lower()
    if not any(marker in low for marker in _SELF_TECH_CONTEXT_MARKERS):
        return []
    found: List[str] = []
    for pat, label in _CANONICAL_TECH_PATTERNS:
        if re.search(pat, low, re.IGNORECASE):
            if label not in found:
                found.append(label)
    return found


def _extract_response_style(low: str) -> str:
    concise_markers = (
        "qisqa javob", "qisqa va aniq", "qisqacha javob", "qisqacha yoz",
        "qisqaroq javob", "qisqaroq yoz", "lo'nda javob", "londa javob",
        "lo'nda yoz", "londa yoz", "ortiqcha gap yozma", "uzun yozma",
        "be concise", "keep it short", "short answers", "concise answers",
    )
    detailed_markers = (
        "batafsil javob", "batafsil tushuntir", "to'liq tushuntir", "toliq tushuntir",
        "chuqurroq tushuntir", "kengroq tushuntir", "kengroq yoz",
        "detailed answers", "explain in detail", "be detailed",
    )
    code_first_markers = (
        "faqat kod bilan", "amaliy kod bilan", "doim kod bilan",
        "code first", "always include code",
    )
    # Oxirgi uchragan uslub talabi g'olib bo'ladi (bitta xabar ichida ziddiyat bo'lsa ham)
    candidates: List[Tuple[int, str]] = []
    for m in concise_markers:
        idx = low.rfind(m)
        if idx != -1:
            candidates.append((idx, "Qisqa va aniq"))
    for m in detailed_markers:
        idx = low.rfind(m)
        if idx != -1:
            candidates.append((idx, "Batafsil va tushunarli"))
    for m in code_first_markers:
        idx = low.rfind(m)
        if idx != -1:
            candidates.append((idx, "Amaliy kodga yo'naltirilgan"))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _extract_language_pref(low: str) -> str:
    lang_map = (
        ("faqat o'zbek", "O'zbekcha"),
        ("faqat ozbek", "O'zbekcha"),
        ("o'zbekcha javob", "O'zbekcha"),
        ("ozbekcha javob", "O'zbekcha"),
        ("o'zbek tilida javob", "O'zbekcha"),
        ("ozbek tilida javob", "O'zbekcha"),
        ("o'zbekcha yoz", "O'zbekcha"),
        ("ozbekcha yoz", "O'zbekcha"),
        ("reply in uzbek", "O'zbekcha"),
        ("respond in uzbek", "O'zbekcha"),
        ("ruscha javob", "Ruscha"),
        ("rus tilida javob", "Ruscha"),
        ("ruscha yoz", "Ruscha"),
        ("reply in russian", "Ruscha"),
        ("respond in russian", "Ruscha"),
        ("inglizcha javob", "Inglizcha"),
        ("ingliz tilida javob", "Inglizcha"),
        ("inglizcha yoz", "Inglizcha"),
        ("reply in english", "Inglizcha"),
        ("respond in english", "Inglizcha"),
    )
    candidates: List[Tuple[int, str]] = []
    for phrase, label in lang_map:
        idx = low.rfind(phrase)
        if idx != -1:
            candidates.append((idx, label))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _extract_pinned_fact(clause_clean: str) -> str:
    low = clause_clean.lower()
    triggers = (
        "eslab qol", "esingda tut", "esingda saqla", "yodingda tut",
        "unutma", "remember that", "keep in mind", "don't forget",
    )
    if not any(t in low for t in triggers):
        return ""
    # Agar bu faqat chaqirish/ism/uslub ko'rsatmasi bo'lsa, pinned_facts da dublikat qilmaymiz
    if any(k in low for k in ("deb chaqir", "deb ayt", "murojaat qil", "ismim", "call me")):
        return ""
    stripped = re.sub(
        r"^(?:iltimos\s+)?(?:eslab\s+qol(?:gin|ing)?|esingda\s+(?:tut|saqla)|yodingda\s+tut|unutma(?:gin|ng)?|remember(?:\s+that)?|keep\s+in\s+mind|don't\s+forget(?:\s+that)?)\s*[:,\-]?\s*",
        "",
        clause_clean,
        flags=re.IGNORECASE,
    ).strip(" .,:;-")
    if len(stripped) < 6:
        return ""
    return stripped[:140]


def extract_profile_delta_from_message(text: str) -> Dict[str, Any]:
    """
    Bitta foydalanuvchi xabaridan yaxlit profil uchun aniq o'zgarishlarni (delta) ajratadi.
    Har bir gap/bo'lak xronologik tartibda tahlil qilinadi.
    """
    delta: Dict[str, Any] = {
        "name": "",
        "preferred_address": "",
        "revoked_addresses": [],
        "role": "",
        "tech_stack": [],
        "response_style": "",
        "language_pref": "",
        "pinned_facts": [],
    }
    raw = (text or "").strip()
    if not raw or len(raw) < 3:
        return delta

    # Kod bloklarini profil tahlilidan chiqarib tashlaymiz (kod ichidagi o'zgaruvchilar profilni buzmasin)
    without_code = re.sub(r"```[\s\S]*?```", " ", raw)
    norm_full = normalize_uzbek_text(without_code)
    norm_low = norm_full.lower()

    # Texnologiyalar, uslub va til talabini butun xabardan olamiz
    delta["tech_stack"] = _extract_tech_stack(norm_full)
    delta["response_style"] = _extract_response_style(norm_low)
    delta["language_pref"] = _extract_language_pref(norm_low)

    # Gaplarga/bo'laklarga ajratish (vergul ham qo'shilgan — "mening ismim murod ,dear murod deb chaqirsang bo'ladi")
    clauses = [c.strip() for c in re.split(r"[.!?\n,;]+", norm_full) if c.strip()]
    if not clauses:
        clauses = [norm_full]

    for clause in clauses:
        c_low = clause.lower()
        is_question_clause = clause.endswith("?") or any(
            q in c_low
            for q in ("ismim nima", "meni kim", "meni qanday chaqir", "esingdami", "eslaysanmi", "what is my name")
        )

        # 1. Ism
        if not is_question_clause:
            cand_name = _extract_name_from_clause(clause)
            if cand_name:
                delta["name"] = cand_name

        # 2. Kasb / rol
        if not is_question_clause:
            cand_role = _extract_role_from_clause(clause)
            if cand_role:
                delta["role"] = cand_role

        # 3. Taqiqlangan / bekor qilingan murojaatlar (revocation)
        has_revocation = any(mk in c_low for mk in _REVOCATION_MARKERS)
        if has_revocation:
            revoked_found = False
            rev_patterns = (
                r"([a-zA-Z'‘’\-]+(?:\s+[a-zA-Z'‘’\-]+){0,6})\s+deb\s+(?:chaqir(?:ma\w*|ishing\w*\s+taqiq\w*|ish\w*\s+taqiq\w*|ish\w*\s+mumkin\s+emas)|aytma\w*|murojaat\s+qilma\w*|atama\w*)",
                r"(?:don'?t|do\s+not|stop|never)\s+call(?:ing)?\s+me\s+([a-zA-Z'\-]+(?:\s+[a-zA-Z'\-]+){0,4})",
            )
            for rpat in rev_patterns:
                for rm in re.finditer(rpat, clause, re.IGNORECASE):
                    phrase = _clean_address_phrase(rm.group(1))
                    if phrase:
                        if phrase.lower() not in {x.lower() for x in delta["revoked_addresses"]}:
                            delta["revoked_addresses"].append(phrase)
                        revoked_found = True
            if not revoked_found:
                if any(g in c_low for g in ("bunday", "shunday", "unday", "boshqa chaqirma", "endi chaqirma")):
                    if "__ALL__" not in delta["revoked_addresses"]:
                        delta["revoked_addresses"].append("__ALL__")
            # Taqiq bo'lagidan ijobiy murojaat chiqarmaymiz
            continue

        # 4. Ijobiy murojaat usuli (preferred_address)
        if not is_question_clause:
            pos_patterns = (
                r"([a-zA-Z'‘’\-]+(?:\s+[a-zA-Z'‘’\-]+){0,6})\s+deb\s+(?:chaqir(?:gin|ing|sang(?:\s+bo'ladi|\s+boladi)?|aver|ishing\s+mumkin)?|murojaat\s+qil(?:gin|ing|sang(?:\s+bo'ladi|\s+boladi)?)?|atagin|ata\b|ayt(?:gin|ing|sang(?:\s+bo'ladi|\s+boladi)?)?)",
                r"(?:call\s+me|address\s+me\s+as)\s+([a-zA-Z'\-]+(?:\s+[a-zA-Z'\-]+){0,4})",
            )
            for ppat in pos_patterns:
                pm = re.search(ppat, clause, re.IGNORECASE)
                if pm:
                    phrase = _clean_address_phrase(pm.group(1))
                    if phrase:
                        delta["preferred_address"] = phrase
                        break

        # 5. Eslab qolingan muhim faktlar
        if not is_question_clause:
            fact = _extract_pinned_fact(clause)
            if fact and fact.lower() not in {f.lower() for f in delta["pinned_facts"]}:
                delta["pinned_facts"].append(fact)

    return delta


def normalize_profile_payload(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Har qanday tashqi/DB JSON obyektini xavfsiz, validatsiyalangan va toza profil tuzilmasiga keltiradi.
    """
    src = raw if isinstance(raw, dict) else {}

    def _str_list(val: Any, *, max_items: int, max_len: int) -> List[str]:
        if isinstance(val, str):
            raw_items = [p.strip() for p in re.split(r"[,;\n]+", val) if p.strip()]
        elif isinstance(val, list):
            raw_items = [str(p).strip() for p in val if str(p).strip()]
        else:
            raw_items = []
        return _dedupe_ci(raw_items, max_items=max_items, max_len=max_len)

    name = _collapse_ws(str(src.get("name") or ""))[:60]
    preferred_address = _collapse_ws(str(src.get("preferred_address") or ""))[:60]
    forbidden_addresses = _str_list(src.get("forbidden_addresses"), max_items=8, max_len=48)
    # Ziddiyat himoyasi: agar foydalanuvchi preferred_address ni qo'lda yozgan bo'lsa, u forbidden ichida qolmasin
    if preferred_address:
        pref_low = preferred_address.lower()
        forbidden_addresses = [f for f in forbidden_addresses if f.lower() != pref_low]

    return {
        "name": name,
        "preferred_address": preferred_address,
        "forbidden_addresses": forbidden_addresses,
        "role": _collapse_ws(str(src.get("role") or ""))[:80],
        "tech_stack": _str_list(src.get("tech_stack"), max_items=12, max_len=36),
        "response_style": _collapse_ws(str(src.get("response_style") or ""))[:80],
        "language_pref": _collapse_ws(str(src.get("language_pref") or ""))[:40],
        "pinned_facts": _str_list(src.get("pinned_facts"), max_items=8, max_len=160),
        "custom_notes": str(src.get("custom_notes") or "").strip()[:500],
        "updated_at": _collapse_ws(str(src.get("updated_at") or ""))[:32],
    }


def merge_profile_delta(
    base_profile: Optional[Dict[str, Any]],
    delta: Optional[Dict[str, Any]],
    *,
    timestamp: Optional[str] = None,
) -> Tuple[Dict[str, Any], bool]:
    """
    Mavjud profilga yangi delta o'zgarishlarini ziddiyatsiz birlashtiradi.
    Qaytaradi: (yangilangan_profil, ozgardimi: bool).
    """
    profile = normalize_profile_payload(base_profile)
    before = copy.deepcopy(profile)
    d = delta if isinstance(delta, dict) else {}

    # 1. Ism
    new_name = _collapse_ws(str(d.get("name") or ""))[:60]
    if new_name:
        profile["name"] = new_name

    # 2. Avval taqiqlangan/bekor qilingan murojaatlarni qo'llaymiz
    revoked = d.get("revoked_addresses") or []
    if isinstance(revoked, list):
        for rev in revoked:
            rev_s = _collapse_ws(str(rev or ""))
            if not rev_s:
                continue
            if rev_s == "__ALL__":
                if profile["preferred_address"]:
                    profile["forbidden_addresses"] = _dedupe_ci(
                        profile["forbidden_addresses"] + [profile["preferred_address"]],
                        max_items=8,
                        max_len=48,
                    )
                    profile["preferred_address"] = ""
            else:
                profile["forbidden_addresses"] = _dedupe_ci(
                    profile["forbidden_addresses"] + [rev_s],
                    max_items=8,
                    max_len=48,
                )
                if profile["preferred_address"].lower() == rev_s.lower():
                    profile["preferred_address"] = ""

    # 3. Yangi ijobiy murojaat (agar o'sha xabarda keyinroq berilgan bo'lsa ustuvor)
    new_addr = _collapse_ws(str(d.get("preferred_address") or ""))[:60]
    if new_addr:
        profile["preferred_address"] = new_addr
        profile["forbidden_addresses"] = [
            f for f in profile["forbidden_addresses"] if f.lower() != new_addr.lower()
        ]

    # 4. Kasb / rol
    new_role = _collapse_ws(str(d.get("role") or ""))[:80]
    if new_role:
        profile["role"] = new_role

    # 5. Texnologiyalar
    new_tech = d.get("tech_stack") or []
    if isinstance(new_tech, list) and new_tech:
        profile["tech_stack"] = _dedupe_ci(
            profile["tech_stack"] + [str(t) for t in new_tech],
            max_items=12,
            max_len=36,
        )

    # 6. Javob uslubi va til talabi (eng so'nggisi ustuvor)
    new_style = _collapse_ws(str(d.get("response_style") or ""))[:80]
    if new_style:
        profile["response_style"] = new_style

    new_lang = _collapse_ws(str(d.get("language_pref") or ""))[:40]
    if new_lang:
        profile["language_pref"] = new_lang

    # 7. Eslab qolingan shaxsiy faktlar
    new_facts = d.get("pinned_facts") or []
    if isinstance(new_facts, list) and new_facts:
        merged_facts = _dedupe_ci(
            profile["pinned_facts"] + [str(f) for f in new_facts],
            max_items=8,
            max_len=160,
        )
        profile["pinned_facts"] = merged_facts

    # Solishtirish (updated_at dan tashqari)
    changed = any(
        profile[k] != before[k]
        for k in (
            "name",
            "preferred_address",
            "forbidden_addresses",
            "role",
            "tech_stack",
            "response_style",
            "language_pref",
            "pinned_facts",
            "custom_notes",
        )
    )
    if changed:
        profile["updated_at"] = timestamp or datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    return profile, changed


def build_profile_from_history(
    messages: Iterable[Dict[str, Any]],
    *,
    existing_custom_notes: str = "",
) -> Dict[str, Any]:
    """
    Barcha suhbat xabarlaridan xronologik tartibda toza, ziddiyatsiz yaxlit profil quradi.
    Foydalanuvchi qo'lda kiritgan `custom_notes` ni saqlab qoladi.
    """
    profile = create_empty_profile()
    if existing_custom_notes and existing_custom_notes.strip():
        profile["custom_notes"] = existing_custom_notes.strip()[:500]

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if (msg.get("role") or "").strip().lower() != "user":
            continue
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        delta = extract_profile_delta_from_message(content)
        profile, _ = merge_profile_delta(profile, delta)

    if is_profile_populated(profile) and not profile.get("updated_at"):
        profile["updated_at"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    return profile


def is_profile_populated(profile: Optional[Dict[str, Any]]) -> bool:
    p = normalize_profile_payload(profile)
    return bool(
        p["name"]
        or p["preferred_address"]
        or p["forbidden_addresses"]
        or p["role"]
        or p["tech_stack"]
        or p["response_style"]
        or p["language_pref"]
        or p["pinned_facts"]
        or p["custom_notes"]
    )


def format_profile_for_prompt(profile: Optional[Dict[str, Any]]) -> str:
    """
    Yaxlit profilni model uchun qisqa, aniq va qat'iy `<user_profile>` blokiga aylantiradi.
    Bo'sh profil uchun bo'sh satr qaytaradi (promptga shovqin qo'shmaydi).
    """
    p = normalize_profile_payload(profile)
    if not is_profile_populated(p):
        return ""

    lines: List[str] = [
        "Foydalanuvchining doimiy yaxlit profili (barcha suhbatlarda amal qiladi, eng ustuvor manba):"
    ]
    if p["name"]:
        lines.append(f"- Ismi: {p['name']}")
    if p["preferred_address"]:
        lines.append(
            f"- Murojaat usuli: {p['preferred_address']} (murojaat qilganda aynan shu shakldan foydalan)"
        )
    if p["forbidden_addresses"]:
        lines.append(
            "- QAT'IY TAQIQLANGAN murojaatlar: "
            + ", ".join(p["forbidden_addresses"])
            + " (bularni ASLO ishlatma!)"
        )
    if p["role"]:
        lines.append(f"- Kasbi / roli: {p['role']}")
    if p["tech_stack"]:
        lines.append("- Asosiy texnologiyalar: " + ", ".join(p["tech_stack"]))
    if p["response_style"]:
        lines.append(f"- Javob uslubi: {p['response_style']}")
    if p["language_pref"]:
        lines.append(f"- Til talabi: {p['language_pref']}")
    if p["pinned_facts"]:
        lines.append("- Eslab qolingan shaxsiy faktlar: " + " | ".join(p["pinned_facts"]))
    if p["custom_notes"]:
        lines.append(f"- Qo'shimcha eslatma: {p['custom_notes']}")

    return "<user_profile>\n" + "\n".join(lines) + "\n</user_profile>"
