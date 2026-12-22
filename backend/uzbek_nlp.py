"""
Uzbek Morphological Normalizer, Agglutinative Stemmer, Phonetic Key Generator & Intent Router.
Designed specifically to handle Uzbek suffix chains (kelishik, egalik, ko'plik,
fe'l va yasovchi qo'shimchalar), orthography variations, and fuzzy phonetic matching
before SQL FTS5 and Wikipedia RAG retrieval.
"""

from functools import lru_cache
import re
from typing import Dict, List, Any, Tuple

# All apostrophe variants used in Uzbek Latin text
APOSTROPHE_VARIANTS = ["‘", "’", "`", "ʻ", "ʼ", "´", "ʹ", "ˈ"]

# Uzbek & multilingual stopwords that should not drive SQL/RAG fact matching
UZBEK_STOPWORDS = {
    "va", "bilan", "uchun", "ham", "bu", "shu", "u", "uning", "unga", "unda", "undan",
    "ular", "ularning", "men", "menga", "sen", "biz", "siz", "qanday", "qanaqa", "nima",
    "nimadir", "nimalar", "kim", "kimdir", "kimlar", "kimligini", "qachon", "qachondan",
    "qayer", "qayerda", "qayerdan", "qaysi", "necha", "nechta", "nechchi", "nechanchi",
    "qancha", "nega", "nimaga", "haqida", "haqidagi", "to'g'risida", "togrisida",
    "bo'yicha", "boyicha", "mengacha", "malumot", "ma'lumot", "ber", "bering",
    "ayt", "ayting", "aytib", "gapir", "gapiring", "gapirib", "so'zla", "sozla", "so'zlab", "sozlab",
    "yoz", "yozib", "tushuntir", "tushuntirib", "misol", "keltir", "kerak", "mumkin", "emas", "bor", "yo'q", "yoq",
    "eng", "juda", "har", "bir", "ikki", "uch", "lekin", "ammo", "biroq", "yoki",
    "agar", "shunday", "qilib", "bo'lsa", "bolsa", "bo'ladi", "boladi", "bo'lgan",
    "bolgan", "ekan", "edi", "esa", "iltimos", "toliq", "to'liq", "batafsil",
    "qisqacha", "savol", "javob", "bilasanmi", "bilasizmi",
    "the", "is", "are", "in", "on", "of", "to", "for", "and", "or", "how", "what",
}

# Lightweight transliterated Russian stopwords (carefully filtered to avoid colliding with Uzbek/English tech words)
RUSSIAN_STOPWORDS = {
    "kak", "chto", "takoye", "takoe", "eto", "etogo", "etomu", "etom", "eti", "etix",
    "dlya", "kto", "gde", "kogda", "pochemu", "zachem", "kakoy", "kakaya", "kakiye", "kakie",
    "ili", "bez", "pri", "cherez", "posle", "pered", "mezhdu", "mozhno", "nuzhno", "nado",
    "yesli", "esli", "chtobi", "chtoby", "kotoriy", "kotoryy", "kotoraya", "kotoriye", "kotorye",
    "rabotayet", "rabotaet", "rabotayut", "sdelat", "napisat", "obyasni", "obyasnite",
    "rasskazhi", "rasskazhite", "pokazhi", "pokazhite", "pomogi", "pomogite", "skazhi", "skazhite",
    "pozhaluysta", "izbezhat", "nastroit", "ispolzovat", "ispolzovaniye", "ispolzovanie",
    "zashititsya", "zashchititsya", "seychas", "takzhe", "tozhe", "tolko", "ochen",
    "samiy", "samyy", "luchshe", "vse", "vsex", "menya", "mne", "tebe", "nam", "vam",
    "yego", "ego", "oni", "ono", "byla", "bila", "bylo", "bilo", "byli", "bili", "budet", "budut",
    "rodilsya", "rodilas", "yavlyayetsya", "yavlyaetsya", "otlichayetsya", "otlichaetsya",
    "raznitsa", "otlichiye", "otlichie", "problem", "problemi", "problemy", "vopros", "otvet",
    "primer", "primeri", "primery", "privet", "zdravstvuy", "zdravstvuyte", "spasibo", "poka",
    "takoy", "takaya", "takiye", "takie",
}

MULTILINGUAL_STOPWORDS = UZBEK_STOPWORDS | RUSSIAN_STOPWORDS

# Transliterated Russian -> EN/UZ technical & CS concept synonyms (zero ML overhead, preserves Uzbek NLP)
RUSSIAN_TECH_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    # Security / OWASP
    "inyektsii": ("injection", "sqli", "sql", "inyeksiya"),
    "inyektsiya": ("injection", "sqli", "sql", "inyeksiya"),
    "inyektsiy": ("injection", "sqli", "sql", "inyeksiya"),
    "inyektsiyu": ("injection", "sqli", "sql", "inyeksiya"),
    "uyazvimost": ("security", "owasp", "vulnerability", "zaiflik"),
    "uyazvimosti": ("security", "owasp", "vulnerability", "zaiflik"),
    "uyazvimostey": ("security", "owasp", "vulnerability", "zaiflik"),
    "bezopasnost": ("security", "owasp", "xavfsizlik", "headers"),
    "bezopasnosti": ("security", "owasp", "xavfsizlik", "headers"),
    "zashita": ("security", "himoya", "xavfsizlik"),
    "zashchita": ("security", "himoya", "xavfsizlik"),
    "zashiti": ("security", "himoya", "xavfsizlik"),
    "zashchiti": ("security", "himoya", "xavfsizlik"),
    "paroley": ("password", "parol", "hashing", "argon2", "bcrypt"),
    "paroli": ("password", "parol", "hashing", "argon2", "bcrypt"),
    "parolya": ("password", "parol", "hashing", "argon2", "bcrypt"),
    "xeshirovaniye": ("hashing", "hash", "xesh", "argon2", "bcrypt", "pbkdf2", "password"),
    "xeshirovanie": ("hashing", "hash", "xesh", "argon2", "bcrypt", "pbkdf2", "password"),
    "xeshirovaniya": ("hashing", "hash", "xesh", "argon2", "bcrypt", "pbkdf2", "password"),
    "xeshirovat": ("hashing", "hash", "xesh", "argon2", "bcrypt", "pbkdf2", "password"),
    "zagolovok": ("headers", "header", "csp", "hsts", "cors"),
    "zagolovki": ("headers", "header", "csp", "hsts", "cors"),
    "zagolovkov": ("headers", "header", "csp", "hsts", "cors"),
    "zagolovkami": ("headers", "header", "csp", "hsts", "cors"),
    "autentifikatsii": ("authentication", "auth", "jwt", "token", "oauth"),
    "avtorizatsiya": ("authentication", "auth", "jwt", "token", "ownership"),
    "avtorizatsii": ("authentication", "auth", "jwt", "token", "ownership"),
    "ogranicheniye": ("rate", "limit", "limiting", "429"),
    "ogranichenie": ("rate", "limit", "limiting", "429"),
    "utechka": ("leak", "secret", "memory", "xotira"),
    "utechki": ("leak", "secret", "memory", "xotira"),
    "ataki": ("attack", "xss", "csrf", "sqli", "security"),
    "ataka": ("attack", "xss", "csrf", "sqli", "security"),
    "atak": ("attack", "xss", "csrf", "sqli", "security"),
    # Backend / Databases
    "baze": ("database", "sqlite", "postgresql", "sql", "baza"),
    "bazi": ("database", "sqlite", "postgresql", "sql", "baza"),
    "bazu": ("database", "sqlite", "postgresql", "sql", "baza"),
    "dannix": ("database", "sqlite", "sql", "baza"),
    "dannyx": ("database", "sqlite", "sql", "baza"),
    "zapros": ("query", "sql", "parameterized", "n+1"),
    "zaprosi": ("query", "sql", "parameterized", "n+1"),
    "zaprosov": ("query", "sql", "parameterized", "n+1"),
    "zaprosami": ("query", "sql", "parameterized", "n+1"),
    "zaprose": ("query", "sql", "parameterized"),
    "indeksi": ("index", "btree", "sqlite", "indeks"),
    "indeksov": ("index", "btree", "sqlite", "indeks"),
    "indeksatsiya": ("index", "btree", "sqlite", "indeks"),
    "indeksirovaniye": ("index", "btree", "sqlite", "indeks"),
    "indeksirovanie": ("index", "btree", "sqlite", "indeks"),
    "tranzaktsiya": ("transaction", "acid", "sqlite", "tranzaksiya"),
    "tranzaktsii": ("transaction", "acid", "sqlite", "tranzaksiya"),
    "tranzaktsiy": ("transaction", "acid", "sqlite", "tranzaksiya"),
    "oshibka": ("error", "handling", "exception", "httpexception", "xato"),
    "oshibki": ("error", "handling", "exception", "httpexception", "xato"),
    "oshibok": ("error", "handling", "exception", "httpexception", "xato"),
    "obrabotka": ("error", "handling", "exception", "httpexception"),
    "obrabotki": ("error", "handling", "exception", "httpexception"),
    "validatsii": ("validation", "pydantic", "basemodel", "schema", "validatsiya"),
    "asinxronniy": ("async", "asyncio", "await", "asinxron", "to_thread"),
    "asinxronnyy": ("async", "asyncio", "await", "asinxron", "to_thread"),
    "asinxronnost": ("async", "asyncio", "await", "asinxron", "to_thread"),
    "asinxronnogo": ("async", "asyncio", "await", "asinxron", "to_thread"),
    "asinxronnie": ("async", "asyncio", "await", "asinxron", "to_thread"),
    "sinxronniy": ("sync", "blocking", "async", "to_thread"),
    "blokiruyushiy": ("blocking", "sync", "async", "to_thread"),
    "blokiruyushchiy": ("blocking", "sync", "async", "to_thread"),
    "bekend": ("backend", "fastapi", "api"),
    "bekende": ("backend", "fastapi", "api"),
    "bekenda": ("backend", "fastapi", "api"),
    "keshirovaniye": ("cache", "redis", "ttl", "kesh"),
    "keshirovanie": ("cache", "redis", "ttl", "kesh"),
    "keshirovaniya": ("cache", "redis", "ttl", "kesh"),
    "rezhim": ("wal", "rejim", "mode"),
    "rezhime": ("wal", "rejim", "mode"),
    # Frontend
    "frontende": ("frontend", "dom", "javascript", "react"),
    "frontenda": ("frontend", "dom", "javascript", "react"),
    "rendering": ("render", "dom", "react", "xss"),
    "renderinge": ("render", "dom", "react", "xss"),
    "rendyering": ("render", "dom", "react", "xss"),
    "rendyeringe": ("render", "dom", "react", "xss"),
    "otrisovka": ("render", "dom", "react"),
    "sobitiye": ("event", "delegation", "addeventlistener", "dom"),
    "sobitiya": ("event", "delegation", "addeventlistener", "dom"),
    "delegirovaniye": ("event", "delegation", "addeventlistener", "dom"),
    "delegirovanie": ("event", "delegation", "addeventlistener", "dom"),
    "zamikaniye": ("closure", "closures", "stale", "lexical"),
    "zamikanie": ("closure", "closures", "stale", "lexical"),
    "zamikaniya": ("closure", "closures", "stale", "lexical"),
    "sostoyaniye": ("state", "usestate", "react", "immutability"),
    "sostoyanie": ("state", "usestate", "react", "immutability"),
    "sostoyaniya": ("state", "usestate", "react", "immutability"),
    "xranilishe": ("localstorage", "storage"),
    "xranilishche": ("localstorage", "storage"),
    # DevOps
    "konteyneri": ("docker", "container", "dockerfile", "konteyner"),
    "konteynera": ("docker", "container", "dockerfile", "konteyner"),
    "konteynerov": ("docker", "container", "dockerfile", "konteyner"),
    "obratniy": ("reverse", "proxy", "nginx", "caddy"),
    "obratnyy": ("reverse", "proxy", "nginx", "caddy"),
    "buferizatsiya": ("buffering", "proxy_buffering", "sse", "nginx"),
    "buferizatsii": ("buffering", "proxy_buffering", "sse", "nginx"),
    "logirovaniye": ("logging", "structured", "journalctl"),
    "logirovanie": ("logging", "structured", "journalctl"),
    "zaversheniye": ("shutdown", "graceful", "sigterm"),
    "zavershenie": ("shutdown", "graceful", "sigterm"),
    # Algorithms / CS
    "dvoichniy": ("binary", "ikkilik", "search", "qidiruv"),
    "dvoichnyy": ("binary", "ikkilik", "search", "qidiruv"),
    "binarniy": ("binary", "ikkilik", "search", "qidiruv"),
    "binarnyy": ("binary", "ikkilik", "search", "qidiruv"),
    "poisk": ("search", "qidiruv", "binary", "fts5"),
    "poiska": ("search", "qidiruv", "binary", "fts5"),
    "slozhnost": ("complexity", "big-o", "murakkablik"),
    "slozhnosti": ("complexity", "big-o", "murakkablik"),
    "slojnost": ("complexity", "big-o", "murakkablik"),
    "slojnosti": ("complexity", "big-o", "murakkablik"),
    "inektsiya": ("injection", "sqli", "sql", "inyeksiya"),
    "inektsii": ("injection", "sqli", "sql", "inyeksiya"),
    "algoritma": ("algorithm", "algoritm", "dijkstra", "binary"),
    "algoritmi": ("algorithm", "algoritm", "dijkstra", "binary"),
    "algoritmov": ("algorithm", "algoritm", "dijkstra", "binary"),
    "sortirovka": ("sorting", "saralash", "quicksort", "mergesort"),
    "sortirovki": ("sorting", "saralash", "quicksort", "mergesort"),
    "svyazniy": ("linked", "list", "bog'langan"),
    "spisok": ("linked", "list", "massiv"),
    "deykstra": ("dijkstra", "graf", "graph", "shortest"),
    "pamyat": ("memory", "xotira", "leak", "ram"),
    "pamyati": ("memory", "xotira", "leak", "ram"),
    "mikroservisi": ("mikroservis", "microservice", "monolit", "arxitektura"),
    "mikroservisov": ("mikroservis", "microservice", "monolit", "arxitektura"),
    "arxitekturi": ("arxitektura", "architecture", "solid", "clean"),
}

# Prefix stems for Russian inflected forms (5+ chars) when exact form isn't listed
_RUSSIAN_SYNONYM_PREFIXES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("inyekts", ("injection", "sqli", "sql", "inyeksiya")),
    ("inekts", ("injection", "sqli", "sql", "inyeksiya")),
    ("xeshirov", ("hashing", "hash", "xesh", "argon2", "bcrypt", "pbkdf2", "password")),
    ("uyazvim", ("security", "owasp", "vulnerability", "zaiflik")),
    ("bezopasn", ("security", "owasp", "xavfsizlik", "headers")),
    ("buferiz", ("buffering", "proxy_buffering", "sse", "nginx")),
    ("keshirov", ("cache", "redis", "ttl", "kesh")),
    ("asinxron", ("async", "asyncio", "await", "asinxron", "to_thread")),
    ("tranzakts", ("transaction", "acid", "sqlite", "tranzaksiya")),
    ("indeksir", ("index", "btree", "sqlite", "indeks")),
    ("delegirov", ("event", "delegation", "addeventlistener", "dom")),
    ("zamikan", ("closure", "closures", "stale", "lexical")),
    ("dvoichn", ("binary", "ikkilik", "search", "qidiruv")),
    ("binarn", ("binary", "ikkilik", "search", "qidiruv")),
    ("slozhnost", ("complexity", "big-o", "murakkablik")),
    ("slojnost", ("complexity", "big-o", "murakkablik")),
    ("sortirov", ("sorting", "saralash", "quicksort", "mergesort")),
    ("konteyner", ("docker", "container", "dockerfile", "konteyner")),
    ("autentifik", ("authentication", "auth", "jwt", "token", "oauth")),
    ("avtorizats", ("authentication", "auth", "jwt", "token", "ownership")),
    ("validats", ("validation", "pydantic", "basemodel", "schema", "validatsiya")),
    ("zagolovk", ("headers", "header", "csp", "hsts", "cors")),
    ("parol", ("password", "parol", "hashing", "argon2", "bcrypt")),
    ("mikroservis", ("mikroservis", "microservice", "monolit", "arxitektura")),
    ("logirov", ("logging", "structured", "journalctl")),
    ("deykstr", ("dijkstra", "graf", "graph", "shortest")),
)


def lookup_russian_tech_synonyms(token: str) -> Tuple[str, ...]:
    """Looks up transliterated Russian technical/CS synonyms without mutating Uzbek stemming."""
    t = re.sub(r"[^a-z0-9]", "", (token or "").lower())
    if len(t) < 4:
        return ()
    exact = RUSSIAN_TECH_SYNONYMS.get(t)
    if exact:
        return exact
    if len(t) >= 5:
        for pref, syns in _RUSSIAN_SYNONYM_PREFIXES:
            if t.startswith(pref):
                return syns
    return ()

# Ordered longest-first within grammatical categories for iterative stripping
UZBEK_SUFFIXES = [
    # Compound & long suffixes
    "dagilardan", "dagilarga", "dagilarning", "dagilarni", "dagilar",
    "larimizdan", "larimizga", "larimizning", "larimizni", "larimiz",
    "laringizdan", "laringizga", "laringizning", "laringizni", "laringiz",
    "laridan", "lariga", "larining", "larini", "larida", "laridagi",
    "imizdan", "imizga", "imizning", "imizni", "imizda",
    "ingizdan", "ingizga", "ingizning", "ingizni", "ingizda",
    "ligidan", "ligiga", "ligining", "ligini", "ligida",
    "uvchilar", "uvchining", "uvchini", "uvchiga",
    "maslik", "moqdalar", "moqda", "yotgan", "ydigan", "adigan",
    "sining", "sidan", "siga", "sida", "sini",
    # Case + relational suffixes (Kelishik va munosabat qo'shimchalari)
    "ning", "niki", "dagi", "dan", "gan", "lar", "lik", "siz", "chan",
    "kor", "chil", "lash", "lan", "ish", "uvchi", "miz", "ngiz", "lari",
    "dir", "dek", "day", "cha", "lab",
    # Short case & possessive suffixes
    "ni", "ga", "ka", "qa", "da", "im", "ing", "si", "li", "mi", "chi", "ku", "gi", "ki",
    # 3rd-person singular possessive suffix (-i: jangi -> jang, hayoti -> hayot, vafoti -> vafot)
    "i",
]

# Known roots where stripping trailing "-i" or "-si" is valid even if 3 chars remain
KNOWN_3CHAR_ROOTS = {
    "ota", "ona", "aka", "uka", "opa", "bobo", "buvi", "yosh", "yil", "nom", "ism", "joy",
}

# Words ending with 'i' that are base roots and should NOT have 'i' stripped
PROTECTED_I_WORDS = {
    "amir", "temir", "navoiy", "beruniy", "xorazmiy", "farg'oniy", "buxoriy", "termiziy",
    "stiv", "bill", "uchun", "bilan", "keyin", "oldin", "qarshi", "yangi", "eski", "ichki",
    "tashqi", "milliy", "ilmiy", "harbiy", "siyosiy", "iqtisodiy", "madaniy", "tarixiy",
    "aholi", "oilaviy", "hayotiy", "amaliy", "nazariy", "sun'iy", "tabiiy", "asosiy",
}

POSSESSIVE_S_SUFFIXES = {"si", "sini", "siga", "sida", "sidan", "sining", "lari", "larining"}

CODING_INDICATORS = {
    "kod", "code", "dastur", "funksiya", "function", "class", "algoritm",
    "python", "javascript", "typescript", "sql", "react", "fastapi", "api",
    "implement", "script", "xato", "bug", "regex", "html", "css",
    "async", "asyncio", "loop", "array", "list", "dict", "btree", "index",
    "fts5", "sqlite", "dijkstra", "binary", "ikkilik", "semaphore",
}

FACTUAL_INDICATORS = {
    "nima", "qanday", "nega", "nimaga", "farqi", "farq", "qoida", "ta'rif", "tarif", "haqida",
    "ma'lumot", "malumot", "nechta", "qancha", "arxitektura", "tamoyil", "prinsip",
    "tushuntir", "izoh", "izohla", "sabab", "sababi", "tahlil", "foyda", "ishlaydi", "ishlash",
    "afzallik", "kamchilik", "xususiyat", "vazifa", "maqsad",
    "kim", "qachon", "qayerda", "tarix", "jang", "urush", "davlat", "shaxs",
    "ota", "ona", "oila", "tug'ilgan", "vafot", "asar", "kitob", "kashfiyot",
    "nechanchi", "nechan", "sana", "sanada", "sanasi", "yili", "yilda", "qaysi",
    "toji", "tojini", "chempion", "chempionati", "unvon", "unvoni", "g'olib", "golib", "mukofot",
}


CYRILLIC_TO_LATIN_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n",
    "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "x", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "'", "ы": "i",
    "ь": "", "э": "e", "ю": "yu", "я": "ya", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Ё": "Yo", "Ж": "J",
    "З": "Z", "И": "I", "Й": "Y", "К": "K", "Л": "L", "М": "M", "Н": "N",
    "О": "O", "П": "P", "Р": "R", "С": "S", "Т": "T", "У": "U", "Ф": "F",
    "Х": "X", "Ц": "Ts", "Ч": "Ch", "Ш": "Sh", "Щ": "Sh", "Ъ": "'", "Ы": "I",
    "Ь": "", "Э": "E", "Ю": "Yu", "Я": "Ya", "Ў": "O'", "Қ": "Q", "Ғ": "G'", "Ҳ": "H",
}

CYRILLIC_VOWELS = set("аеёиоуэюяўАЕЁИОУЭЮЯЎъьЪЬ")


def cyrillic_to_latin(text: str) -> str:
    """
    Converts Uzbek/Russian Cyrillic script into standard Uzbek Latin script,
    handling contextual 'е'/'Е' ('ye' at word start or after vowel, 'e' after consonant).
    """
    if not re.search(r"[\u0400-\u04FF]", text):
        return text
    out: List[str] = []
    for idx, ch in enumerate(text):
        if ch in ("е", "Е"):
            prev_ch = text[idx - 1] if idx > 0 else " "
            if idx == 0 or not prev_ch.isalpha() or prev_ch in CYRILLIC_VOWELS:
                out.append("Ye" if ch == "Е" else "ye")
            else:
                out.append("E" if ch == "Е" else "e")
        else:
            out.append(CYRILLIC_TO_LATIN_MAP.get(ch, ch))
    return "".join(out)


def normalize_uzbek_text(text: str) -> str:
    """
    Standardizes Cyrillic->Latin, Uzbek apostrophes (o', g'), whitespace, and casing
    so that different keyboard layouts and scripts produce identical tokens.
    """
    if not text:
        return ""
    result = cyrillic_to_latin(text.strip())
    for variant in APOSTROPHE_VARIANTS:
        result = result.replace(variant, "'")
    result = re.sub(r"\s+", " ", result)
    return result


@lru_cache(maxsize=1024)
def build_phonetic_key(text: str) -> str:
    """
    Builds a typo-tolerant phonetic key for Uzbek words and names:
    - Unifies o'/o/u/i vowel confusions (e.g., "temir" vs "temur", "stiv" vs "stev")
    - Unifies x/h, q/k, g'/g, ts/s
    - Strips duplicate consonants
    """
    s = normalize_uzbek_text(text).lower()
    s = s.replace("o'", "o").replace("g'", "g").replace("'", "")
    s = s.replace("sh", "S").replace("ch", "C")
    s = re.sub(r"[xh]", "h", s)
    s = re.sub(r"[qk]", "k", s)
    s = re.sub(r"[iuo]", "u", s)
    s = re.sub(r"[ey]", "i", s)
    # Collapse repeated letters (e.g., "muhammad" -> "muhamad")
    s = re.sub(r"(.)\1+", r"\1", s)
    return s.lower()


@lru_cache(maxsize=2048)
def _stem_uzbek_word_cached(word: str) -> Tuple[str, str, str, Tuple[str, ...]]:
    clean = normalize_uzbek_text(word).lower()
    clean = re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", clean)

    if len(clean) <= 3 or clean in PROTECTED_I_WORDS:
        return (word, clean, clean, ())

    stem = clean
    stripped_suffixes: List[str] = []

    for _ in range(3):
        if stem in PROTECTED_I_WORDS:
            break
        # Fonetik tovush almashuvchi o'zaklar (yurak+i -> yuragi, eshik+i -> eshigi):
        # "-gi" qo'shimchasi bilan adashtirmasdan avval "-i" egalik qo'shimchasini ajratamiz
        if (
            stem.endswith("i")
            and stem[:-1] in _UZBEK_VOICING_ROOTS
            and not any(s in POSSESSIVE_S_SUFFIXES for s in stripped_suffixes)
        ):
            stem = stem[:-1]
            stripped_suffixes.insert(0, "i")
            continue

        matched = False
        for suffix in UZBEK_SUFFIXES:
            if not stem.endswith(suffix):
                continue
            candidate = stem[: -len(suffix)]
            if not candidate:
                continue

            # Rule for single-letter possessive "-i" (e.g. jangi -> jang, hayoti -> hayot, vafoti -> vafot)
            if suffix == "i":
                if any(s in POSSESSIVE_S_SUFFIXES for s in stripped_suffixes):
                    continue
                if len(candidate) >= 4 and candidate[-1] not in "aeiou'" and not candidate.endswith("iy"):
                    stem = candidate
                    stripped_suffixes.insert(0, suffix)
                    matched = True
                    break
                continue

            # Rule for 2-letter suffixes (-si, -ni, -da, -ga)
            if len(suffix) <= 2:
                if len(candidate) >= 4 or candidate in KNOWN_3CHAR_ROOTS:
                    stem = candidate
                    stripped_suffixes.insert(0, suffix)
                    matched = True
                    break
                continue

            # Rule for 3+ letter suffixes (-ning, -dagi, -lari, -dan, etc.)
            if len(candidate) >= 3:
                stem = candidate
                stripped_suffixes.insert(0, suffix)
                matched = True
                break

        if not matched:
            break

    # Phonological Reconstruction (Fonetik tiklash):
    # Handles vowel loss (shahr -> shahar) and safe Uzbek voicing alternations (yurag -> yurak, qulog' -> quloq)
    stem = reconstruct_base_stem(stem, stripped_suffixes)
    return (word, clean, stem, tuple(stripped_suffixes))


def stem_uzbek_word(word: str) -> Dict[str, Any]:
    """
    Iteratively strips Uzbek agglutinative suffixes up to 3 layers deep
    while preserving a valid root stem.
    Correctly handles both 3-char core roots (ota+si -> ota) and 4+ char roots with -i (jang+i -> jang).
    """
    raw, clean, stem, suffixes = _stem_uzbek_word_cached(word)
    return {
        "raw": raw,
        "normalized": clean,
        "stem": stem,
        "suffixes": list(suffixes),
    }


_STAGE4_SUFFIXES: Tuple[str, ...] = (
    # Murakkab ko'p qatlamli qo'shimchalar (eng uzunidan boshlab)
    "dagilardan", "dagilarga", "dagilarning", "dagilarni", "dagilar",
    "larimizdan", "larimizga", "larimizning", "larimizni", "larimiz",
    "laringizdan", "laringizga", "laringizning", "laringizni", "laringiz",
    "laridan", "lariga", "larining", "larini", "larida", "laridagi", "lari",
    "imizdan", "imizga", "imizning", "imizni", "imizda", "imiz",
    "ingizdan", "ingizga", "ingizning", "ingizni", "ingizda", "ingiz",
    "sining", "sidan", "siga", "sida", "sini",
    # Kelishik, ko'plik, shaxs-son va qiyosiy qo'shimchalar
    "ning", "niki", "dagi", "dan", "lar", "cha", "dek", "day",
    "man", "san", "miz", "siz", "dir",
    # Qisqa kelishik, egalik va yuklama qo'shimchalari
    "ni", "ga", "ka", "qa", "da", "ta", "im", "ing", "si", "ku", "yu",
    "u", "i",
)

_STEM_TOKEN_PROTECTED = PROTECTED_I_WORDS | {
    "albatta", "boshqa", "intervyu", "prevyu", "revyu", "ubuntu",
    "tiramisu", "tokio", "kakao", "shovshu", "xulosa", "yagona",
    "hammasi", "ba'zi", "bazi", "hech", "mana", "qani", "hali",
}


@lru_cache(maxsize=8192)
def uzbek_stem_token(token: str) -> str:
    """
    Stage-4 o'zbekcha aglyutinativ stemmer va lotin normalizatori:
    - Kirill -> O'zbek Lotin transliteratsiyasi va tutuq belgilarini (') birxillashtirish.
    - Qo'shimchalarni zanjirli yechish (-dagilar, -lar, -ning, -ni, -ga, -da, -dan, -dagi, -niki,
      -cha, -dek, -day, -im, -ing, -i, -si, -imiz, -ingiz, -lari, -man, -san, -miz, -siz,
      -dir, -ku, -u, -yu, -ta).
    - Qat'iy o'zak himoyasi: qolgan o'zak uzunligi (tutuq belgisiz) kamida 4 belgi bo'lsagina kesadi
      ("xan", "suv", "yo'l" kabi qisqa o'zaklarni haddan tashqari kesishdan himoyalaydi).
    """
    clean = normalize_uzbek_text(token or "").lower()
    clean = re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", clean)
    if not clean or clean.isdigit():
        return clean
    if len(clean.replace("'", "")) <= 3 or clean in _STEM_TOKEN_PROTECTED:
        return clean

    stem = clean
    stripped: List[str] = []

    for _ in range(3):
        if stem in _STEM_TOKEN_PROTECTED:
            break

        # k/g, q/g' tovush almashinuvi + -i egalik qo'shimchasi (yuragi -> yurak)
        if (
            stem.endswith("i")
            and stem[:-1] in _UZBEK_VOICING_ROOTS
            and len(stem[:-1].replace("'", "")) >= 4
            and not any(s in POSSESSIVE_S_SUFFIXES for s in stripped)
        ):
            stem = stem[:-1]
            stripped.insert(0, "i")
            continue

        matched = False
        for suffix in _STAGE4_SUFFIXES:
            if not stem.endswith(suffix):
                continue
            candidate = stem[: -len(suffix)]
            cand_alpha_len = len(candidate.replace("'", ""))
            if cand_alpha_len < 4:
                continue

            if suffix == "i":
                if any(s in POSSESSIVE_S_SUFFIXES for s in stripped):
                    continue
                if candidate[-1] in "aeiou'" or candidate.endswith("iy"):
                    continue
            elif suffix == "u":
                if candidate[-1] in "aeiou'":
                    continue
            elif suffix == "yu":
                if candidate[-1] not in "aeiou":
                    continue

            stem = candidate
            stripped.insert(0, suffix)
            matched = True
            break

        if not matched:
            break

    reconstructed = reconstruct_base_stem(stem, stripped)
    if len(reconstructed.replace("'", "")) >= 4:
        return reconstructed
    return stem


def build_stemmed_text(text: str, *, max_tokens: int = 240) -> str:
    """
    Matnni SQLite FTS5 `stemmed_text` ustuni uchun normallashtirilgan so'z + o'zbekcha o'zak
    + tutuq belgisiz (o'zbek -> ozbek) shakllarda indeksga tayyorlaydi.
    """
    if not text:
        return ""
    norm = normalize_uzbek_text(text).lower()
    raw_tokens = re.findall(r"[a-z0-9']+", norm)
    seen = set()
    out: List[str] = []

    def _emit(tok: str) -> None:
        if tok and len(tok) >= 2 and tok not in seen:
            seen.add(tok)
            out.append(tok)

    for tok in raw_tokens:
        cleaned = tok.strip("'")
        if len(cleaned) < 2:
            continue
        stem = uzbek_stem_token(cleaned)
        _emit(cleaned.replace("'", ""))
        _emit(cleaned)
        if stem:
            _emit(stem.replace("'", ""))
            _emit(stem)
        if len(out) >= max_tokens:
            break

    return " ".join(out)


# Known Uzbek nouns with k/g or q/g' phonological alternation before vowel suffixes
_UZBEK_VOICING_ROOTS = {
    "yurag": "yurak",
    "kerag": "kerak",
    "bilag": "bilak",
    "tilag": "tilak",
    "istag": "istak",
    "etag": "etak",
    "o'rdag": "o'rdak",
    "ko'ylag": "ko'ylak",
    "eshig": "eshik",
    "kurag": "kurak",
    "elag": "elak",
    "terag": "terak",
    "chelag": "chelak",
    "qishlog'": "qishloq",
    "qulog'": "quloq",
    "oyog'": "oyoq",
    "barmog'": "barmoq",
    "so'rog'": "so'roq",
    "tarog'": "taroq",
    "o'rtog'": "o'rtoq",
    "boshog'": "boshoq",
    "chirog'": "chiroq",
    "pichog'": "pichoq",
    "qaymog'": "qaymoq",
    "tarmog'": "tarmoq",
    "bo'lag": "bo'lak",
    "yo'lag": "yo'lak",
}

# Bilingual Uzbek <-> English technical & factual concept map for high-precision retrieval
UZBEK_TECH_CONCEPTS: Dict[str, List[str]] = {
    "binary": ["ikkilik", "binary", "qidiruv"],
    "ikkilik": ["binary", "ikkilik", "search"],
    "linked": ["bog'langan", "linked", "list"],
    "bog'langan": ["linked", "list", "bog'langan"],
    "sqlite": ["sqlite", "fts5", "btree", "wal"],
    "fts5": ["sqlite", "fts5", "bm25"],
    "wal": ["sqlite", "wal", "journal"],
    "indeks": ["index", "btree", "sqlite", "postgresql"],
    "index": ["indeks", "btree", "sqlite"],
    "baza": ["database", "sqlite", "postgresql", "sql", "acid"],
    "tranzaksiya": ["transaction", "acid", "sql"],
    "acid": ["acid", "tranzaksiya", "transaction"],
    "asyncio": ["asyncio", "asinxron", "semaphore", "event", "loop"],
    "asinxron": ["asyncio", "async", "await", "promise", "event"],
    "sinxron": ["sync", "async", "event", "loop", "gil"],
    "gil": ["gil", "python", "threading", "multiprocessing"],
    "dijkstra": ["dijkstra", "graf", "shortest"],
    "graf": ["graph", "dijkstra", "bfs", "dfs"],
    "dinamik": ["dynamic", "dp", "memoization"],
    "debounce": ["debounce", "throttle"],
    "throttle": ["debounce", "throttle"],
    "memory": ["memory", "leak", "xotira", "garbage"],
    "xotira": ["memory", "leak", "xotira", "ram", "cache"],
    "closure": ["closure", "closures", "lexical", "yopiq"],
    "closures": ["closure", "closures", "lexical", "yopiq"],
    "yopiq": ["closure", "lexical", "scope"],
    "map": ["map", "filter", "reduce", "massiv"],
    "filter": ["map", "filter", "reduce", "massiv"],
    "reduce": ["map", "filter", "reduce", "massiv"],
    "hoisting": ["hoisting", "var", "let", "const", "tdz"],
    "promise": ["promise", "async", "await", "microtask", "event"],
    "microtask": ["microtask", "macrotask", "promise", "event"],
    "monolit": ["monolit", "monolith", "mikroservis", "microservice", "arxitektura"],
    "mikroservis": ["mikroservis", "microservice", "monolit", "arxitektura"],
    "microservice": ["mikroservis", "monolit", "arxitektura"],
    "solid": ["solid", "srp", "ocp", "dip", "clean"],
    "arxitektura": ["arxitektura", "solid", "monolit", "mikroservis", "clean"],
    "kesh": ["cache", "redis", "ttl", "kesh"],
    "cache": ["kesh", "redis", "ttl", "kv-cache"],
    "redis": ["redis", "cache", "kesh", "ttl"],
    "rest": ["rest", "graphql", "api", "http"],
    "graphql": ["graphql", "rest", "api"],
    "websocket": ["websocket", "sse", "realtime", "http"],
    "http": ["http", "status", "rest", "cors", "tls"],
    "cors": ["cors", "http", "xss", "csrf"],
    "injection": ["injection", "sql", "parametrized", "xavfsizlik"],
    "xss": ["xss", "csrf", "xavfsizlik", "sanitize"],
    "csrf": ["csrf", "xss", "cookie", "samesite"],
    "jwt": ["jwt", "session", "auth", "token", "oauth"],
    "parol": ["password", "bcrypt", "argon2", "hash", "xesh"],
    "xavfsizlik": ["security", "injection", "xss", "csrf", "jwt", "bcrypt"],
    "react": ["react", "useeffect", "usestate", "hooks", "render", "virtual"],
    "useeffect": ["useeffect", "react", "hooks", "render"],
    "typescript": ["typescript", "types", "generics", "interface", "unknown"],
    "html": ["html", "html5", "semantik", "aria", "landmark", "accessibility"],
    "html5": ["html", "html5", "semantik", "aria", "accessibility"],
    "css": ["css", "grid", "flexbox", "clamp", "responsive"],
    "flexbox": ["flexbox", "css", "grid", "layout"],
    "grid": ["grid", "css", "flexbox", "layout"],
    "tailwind": ["tailwind", "tailwindcss", "css", "utility"],
    "fastapi": ["fastapi", "pydantic", "sse", "streamingresponse", "python"],
    "pydantic": ["pydantic", "fastapi", "basemodel", "validatsiya"],
    "git": ["git", "merge", "rebase", "branch", "commit"],
    "rebase": ["git", "rebase", "merge"],
    "docker": ["docker", "container", "konteyner", "image"],
    "konteyner": ["docker", "container", "konteyner"],
    "rate": ["rate", "limit", "429", "sliding", "bucket"],
    "qwen": ["qwen", "qwen3.5", "gguf", "q5_k_m", "deltanet", "kv-cache", "llm"],
    "qwen3.5": ["qwen3.5", "qwen", "gguf", "q5_k_m", "deltanet"],
    "gguf": ["gguf", "qwen", "qwen3.5", "quantization", "q5_k_m"],
    "rag": ["rag", "fts5", "tfidf", "bm25", "retrieval"],
    "temur": ["temur", "amir", "temuriylar", "samarqand", "shahrisabz"],
    "navoiy": ["navoiy", "alisher", "xamsa", "hirot"],
    "xorazmiy": ["xorazmiy", "algoritm", "al-jabr", "algebra"],
    "beruniy": ["beruniy", "rayhon", "xorazm", "hindiston"],
    "ulug'bek": ["ulug'bek", "mirzo", "rasadxona", "zij", "samarqand"],
    "ulugbek": ["ulug'bek", "mirzo", "rasadxona", "zij", "samarqand"],
    "ibn": ["ibn", "sino", "tib", "qonun", "buxoro"],
    "sino": ["sino", "ibn", "tib", "qonun", "buxoro"],
    "bobur": ["bobur", "boburnoma", "andijon", "agra"],
    "farg'oniy": ["farg'oniy", "ahmad", "nilometr", "miqyos", "astronomiya"],
    "fargoniy": ["farg'oniy", "ahmad", "nilometr", "miqyos", "astronomiya"],
    "murakkablik": ["big-o", "complexity", "o(log", "dijkstra"],
    "saralash": ["sorting", "quicksort", "mergesort", "timsort"],
    "ttft": ["ttft", "prefill", "kv-cache", "batch", "tezlik"],
    "prefill": ["prefill", "ttft", "n_batch", "kv-cache"],
    "kvantlash": ["kvantlash", "quantization", "gguf", "q5_k_m"],
    "imlo": ["imlo", "apostrof", "lotin", "kirill", "tutuq", "o'zbek"],
    "grammatika": ["grammatika", "kelishik", "egalik", "ko'plik", "uslub", "imlo"],
    "kelishik": ["kelishik", "egalik", "grammatika", "tushum", "qaratqich"],
    "kalka": ["kalka", "uslub", "tarjima", "tabiiy", "grammatika"],
    "uslub": ["uslub", "kalka", "tabiiy", "grammatika", "imlo"],
    "terminologiya": ["terminologiya", "atamalar", "o'zbekcha", "imlo"],
}

# Precomputed phonetic lookup for 5+ char technical concepts (catches typos like monalit -> monolit, mikroserivs -> mikroservis)
_TECH_CONCEPT_PHONETIC_INDEX: Dict[str, List[str]] = {}
for _ckey in UZBEK_TECH_CONCEPTS:
    if len(_ckey) >= 5:
        _pkey = build_phonetic_key(_ckey)
        if len(_pkey) >= 4:
            _TECH_CONCEPT_PHONETIC_INDEX.setdefault(_pkey, []).append(_ckey)


def _is_close_typo(a: str, b: str) -> bool:
    """Fast 1-edit / adjacent-transposition check for 5+ char words."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or min(la, lb) < 5:
        return False
    # Adjacent transposition (e.g. mikroserivs <-> mikroservis)
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i, j = diffs
            return a[i] == b[j] and a[j] == b[i]
        return False
    # Single insertion/deletion
    shorter, longer = (a, b) if la < lb else (b, a)
    i = j = mismatches = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        else:
            mismatches += 1
            if mismatches > 1:
                return False
            j += 1
    return True


def expand_uzbek_search_terms(query: str) -> List[str]:
    """
    Expands Uzbek/Cyrillic/English query into clean bilingual search concepts
    with safe phonetic & 1-edit typo tolerance for 5+ char domain concepts.
    """
    norm = normalize_uzbek_text(query).lower()
    raw_tokens = re.findall(r"[a-z0-9']+", norm)
    concepts: List[str] = []
    seen = set()

    def _add_term(t: str) -> None:
        if t and t not in seen:
            seen.add(t)
            concepts.append(t)

    for tok in raw_tokens:
        if len(tok) < 2 or tok in MULTILINGUAL_STOPWORDS:
            continue
        info = stem_uzbek_word(tok)
        matched_exact = False
        for cand in (tok, info["stem"]):
            if len(cand) >= 2 and cand not in MULTILINGUAL_STOPWORDS:
                _add_term(cand)
                if cand in UZBEK_TECH_CONCEPTS:
                    matched_exact = True
                    for syn in UZBEK_TECH_CONCEPTS[cand]:
                        _add_term(syn)
                ru_syns = lookup_russian_tech_synonyms(cand)
                if ru_syns:
                    matched_exact = True
                    for syn in ru_syns:
                        _add_term(syn)

        # Typo-tolerant fallback ONLY when exact lookup missed and token is 5+ chars
        if not matched_exact and len(info["stem"]) >= 5:
            stem_c = info["stem"]
            pkey = build_phonetic_key(stem_c)
            for matched_key in _TECH_CONCEPT_PHONETIC_INDEX.get(pkey, ()):
                _add_term(matched_key)
                for syn in UZBEK_TECH_CONCEPTS[matched_key]:
                    _add_term(syn)
            if pkey not in _TECH_CONCEPT_PHONETIC_INDEX:
                for ckey in UZBEK_TECH_CONCEPTS:
                    if len(ckey) >= 5 and _is_close_typo(stem_c, ckey):
                        _add_term(ckey)
                        for syn in UZBEK_TECH_CONCEPTS[ckey]:
                            _add_term(syn)
                        break
    return concepts


def reconstruct_base_stem(stem: str, stripped_suffixes: List[str] | None = None) -> str:
    """
    Reconstructs the dictionary base root ONLY when Uzbek agglutination genuinely
    causes phonological alternation (tovush tushishi / almashishi):
    - Never corrupts technical loanwords like 'debug', 'config', 'dialog', 'flag', 'blog', 'catalog'.
    - Accurately restores Uzbek roots like yurag -> yurak, qulog' -> quloq, shahr -> shahar.
    """
    low = stem.lower()
    if low in _UZBEK_VOICING_ROOTS:
        return _UZBEK_VOICING_ROOTS[low]

    # Only apply generic g'->q or g->k if a vowel-initial suffix was actually stripped
    has_vowel_suffix = bool(
        stripped_suffixes
        and any(s and s[0] in ("i", "a", "u", "o", "e") for s in stripped_suffixes)
    )
    if has_vowel_suffix:
        if low.endswith("g'") and len(low) >= 4:
            return low[:-2] + "q"
        if low.endswith("g") and len(low) >= 4 and not low.endswith(("ng", "rg", "og", "ug", "ag", "ig")):
            return low[:-1] + "k"

    vowel_restorations = {
        "shahr": "shahar",
        "o'g'l": "o'g'il",
        "og'z": "og'iz",
        "burn": "burun",
        "bo'yn": "bo'yin",
        "qorn": "qorin",
        "o'rn": "o'rin",
        "ko'ngl": "ko'ngil",
        "singl": "singil",
        "fikr": "fikr",
        "ilm": "ilm",
        "ism": "ism",
        "hukm": "hukm",
        "rasm": "rasm",
        "kashf": "kashf",
        "fayz": "fayz",
        "nasl": "nasl",
        "asl": "asl",
        "xalq": "xalq",
        "vaqt": "vaqt",
        "baxt": "baxt",
        "ta'm": "ta'm",
        "qasr": "qasr",
        "she'r": "she'r",
    }
    return vowel_restorations.get(low, stem)


def analyze_uzbek_query(query: str) -> Dict[str, Any]:
    """
    Full linguistic pipeline for a user query:
    1. Orthography normalization
    2. Word tokenization & Uzbek suffix stemming
    3. Stopword removal for high-precision retrieval
    4. Query intent classification (coding, factual, hybrid_analysis, general_chat)
    """
    is_cyrillic = bool(re.search(r"[\u0400-\u04FF]", query or ""))
    normalized = normalize_uzbek_text(query)
    routing_text = normalized
    if "```" not in routing_text:
        typo_fixes = (
            (r"\bjavascrip(?:ot|to|t|o)?\b", "javascript"),
            (r"\bjavascrpt\b", "javascript"),
            (r"\bjvascript\b", "javascript"),
            (r"\bpyhton\b", "python"),
            (r"\bpytohn\b", "python"),
            (r"\btypscript\b", "typescript"),
            (r"\bbo'yihca\b", "bo'yicha"),
            (r"\bboyihca\b", "bo'yicha"),
            (r"\bmasalalr(ni|imni|ga|da|dan)?\b", r"masalalar\1"),
            (r"\balgoritim\b", "algoritm"),
            (r"\balgaritm\b", "algoritm"),
            (r"\bfunksya\b", "funksiya"),
            (r"\basinxorn\b", "asinxron"),
            (r"\bmikroservs\b", "mikroservis"),
            (r"\btushintir([a-z']*)\b", r"tushuntir\1"),
            (r"\bqandey\b", "qanday"),
            (r"\bqande\b", "qanday"),
            (r"\bnma\b", "nima"),
        )
        for pat, rep in typo_fixes:
            routing_text = re.sub(pat, rep, routing_text, flags=re.IGNORECASE)

    raw_words = re.findall(r"[A-Za-z0-9'\-\_]+", routing_text)

    token_details: List[Dict[str, Any]] = []
    meaningful_stems: List[str] = []
    seen_stems = set()

    for w in raw_words:
        if len(w) < 2:
            continue
        info = stem_uzbek_word(w)
        token_details.append(info)
        stem_val = info["stem"]
        norm_val = info["normalized"]
        if (
            norm_val not in MULTILINGUAL_STOPWORDS
            and stem_val not in MULTILINGUAL_STOPWORDS
            and len(stem_val) >= 2
        ):
            if stem_val not in seen_stems:
                seen_stems.add(stem_val)
                meaningful_stems.append(stem_val)

    all_terms = set(meaningful_stems) | {t["normalized"] for t in token_details}
    q_low = routing_text.lower()

    # Meta-so'rov yoki kod haqidagi e'tiroz (masalan: "nega kod yozyapsan", "kod so'ramadim", "kod kerak emas")
    is_code_complaint = any(
        phrase in q_low
        for phrase in [
            "nega kod", "kod so'ramadim", "kod soramadim", "kod so'raganmidim",
            "kod soraganmidim", "kod kerak emas", "nega darxol kod", "nega darhol kod",
            "nega birdan kod", "kod yozma", "shuni so'raganmidim", "shuni soraganmidim"
        ]
    )

    # Salomlashish, xayrlashish, minnatdorchilik yoki oddiy hol-ahvol so'rash
    greetings = {
        "salom", "assalom", "assalomu alaykum", "assalomualaykum", "salomlar",
        "xayrli tong", "hayrli tong", "xayrli kun", "hayrli kun", "xayrli kech", "hayrli kech",
        "qalesiz", "qalaysiz", "qandaysiz", "qalesan", "qalaysan", "yaxshimisiz", "yaxshimisan",
        "ishlar qalay", "ahvollar qalay", "nima gap", "nima gaplar", "tinchmisiz", "tinchmisan",
        "qanday ketayapti", "qalay", "privet", "zdravstvuy", "zdravstvuyte", "kak dela",
        "hello", "hi", "hey",
    }
    greeting_social_tokens = {
        "salom", "assalom", "assalomu", "alaykum", "assalomualaykum", "salomlar",
        "xayrli", "hayrli", "tong", "kun", "kech", "qalesiz", "qalaysiz", "qandaysiz",
        "qalesan", "qalaysan", "yaxshimisiz", "yaxshimisan", "ishlar", "ahvollar", "qalay",
        "nima", "gap", "gaplar", "tinchmisiz", "tinchmisan", "tinchmi", "bormisan", "bormisiz",
        "privet", "zdravstvuy", "zdravstvuyte", "dobriy", "dobryy", "dobroye", "dobroe",
        "den", "utro", "vecher", "kak", "dela", "hello", "hi", "hey",
        "do'stim", "dostim", "aka", "uka", "opa", "ustoz", "bro", "friend", "murod", "bot",
        "ai", "yordamchi", "aziz", "hurmatli", "men", "sen", "siz", "yaxshi",
    }
    casual_acks_or_smalltalk = {
        "rahmat", "raxmat", "katta rahmat", "tashakkur", "minnatdorman", "xayr", "hayr",
        "ko'rishguncha", "korishguncha", "yaxshi", "zo'r", "zor", "a'lo", "ajoyib", "qoyil",
        "tushundim", "tushunarli", "mayli", "xo'p", "xop", "hop", "gap yo'q", "gap yoq",
        "zerikdim", "charchadim", "suhbat", "gaplashamiz", "hazil", "xazil", "hazillashdim",
        "xazillashdim", "hazillashyapman", "xazillashyapman", "latifa", "kayfiyat",
        "spasibo", "poka",
    }
    cleaned_no_punct = re.sub(r"[?!.,:;\"()\[\]{}—–_+\-*/@#$%^&=]", " ", q_low)
    cleaned_no_punct = re.sub(r"\s+", " ", cleaned_no_punct).strip()
    cleaned_words = [w.strip("'") for w in cleaned_no_punct.split() if w.strip("'")]
    is_pure_greeting = cleaned_no_punct in greetings or (
        1 <= len(cleaned_words) <= 4
        and any(w in greetings or w in ("assalomu", "alaykum", "xayrli", "hayrli") for w in cleaned_words)
        and all(w in greeting_social_tokens for w in cleaned_words)
    )
    has_smalltalk_phrase = any(
        re.search(rf"(?<![a-z0-9']){re.escape(p)}(?![a-z0-9'])", cleaned_no_punct)
        for p in casual_acks_or_smalltalk
    )
    is_casual_smalltalk = (
        cleaned_no_punct in casual_acks_or_smalltalk
        or (
            len(raw_words) <= 8
            and has_smalltalk_phrase
            and not any(cw in q_low for cw in ["kod", "funksiya", "dastur", "algoritm", "xato", "bug", "loyiha", "http", "sql", "maslahat", "tavsiya", "arxitektura"])
        )
    )

    advice_arch_triggers = (
        "maslahat", "tavsiya", "arxitektura", "qay biri yaxshi", "qaysi biri yaxshi",
        "qaysi birini", "solishtir", "taqqosla", "farqi", "afzalligi", "kamchiligi",
        "optimallashtir", "xavfsiz", "zaiflik", "struktura", "strategiya", "yo'l xaritasi",
        "monolit", "mikroservis", "kesh", "cache", "indeks", "scale", "masshtab",
        "best practice", "clean code", "solid", "design pattern", "review",
    )
    wants_advice_or_arch = (
        not is_pure_greeting
        and not is_code_complaint
        and any(t in q_low for t in advice_arch_triggers)
    )

    has_question_mark = "?" in (query or "")
    has_coding = bool(all_terms & CODING_INDICATORS) and not is_code_complaint and not is_pure_greeting
    has_factual = (
        (
            bool(all_terms & FACTUAL_INDICATORS)
            or wants_advice_or_arch
            or (has_question_mark and len(meaningful_stems) >= 1)
            or (len(meaningful_stems) >= 3 and not is_pure_greeting and not is_casual_smalltalk)
        )
        and not is_pure_greeting
        and not is_casual_smalltalk
    )

    if is_code_complaint:
        intent = "code_complaint"
    elif is_pure_greeting:
        intent = "greeting"
    elif is_casual_smalltalk and not has_coding and not wants_advice_or_arch:
        intent = "general_chat"
    elif has_coding and has_factual:
        intent = "hybrid_analysis"
    elif has_coding:
        intent = "coding"
    elif has_factual:
        intent = "factual"
    else:
        intent = "general_chat"

    stemmed_query_str = " ".join(
        meaningful_stems if meaningful_stems else [t["stem"] for t in token_details]
    )
    expanded_concepts = expand_uzbek_search_terms(routing_text)

    return {
        "original_query": query,
        "normalized_query": normalized,
        "tokens": token_details,
        "stems": meaningful_stems,
        "stemmed_query_str": stemmed_query_str,
        "expanded_concepts": expanded_concepts,
        "has_coding": has_coding,
        "wants_advice_or_arch": wants_advice_or_arch,
        "is_cyrillic": is_cyrillic,
        "intent": intent,
    }


# O'zbek tilidagi savol iboralari va ko'rsatmalarining aniq ma'nosi (sof o'zbekcha)
UZBEK_DIRECTIVE_TRANSLATIONS = [
    (
        ("qisqa va sodda tushuntir", "sodda tushuntir", "qisqa tushuntir", "oddiy tilda tushuntir", "tushuntirib ber"),
        "Tushunchani tabiiy, ravon o'zbek tilida lo'nda va tushunarli izohla (buyruq so'zlarini qayta takrorlama).",
    ),
    (
        ("amaliyotda qanday foydasi bor", "qanday foydasi bor", "foydasi nima", "nega kerak", "nimaga kerak", "qayerda ishlatiladi"),
        "Amaliyotdagi real qo'llanilishi va aniq foydasini hayotiy misol bilan ko'rsat.",
    ),
    (
        ("kod misol", "misol keltir", "misol yoz", "namuna keltir"),
        "Qisqa, toza va ishlaydigan misol keltirib, ishlash prinsipini izohla.",
    ),
    (
        ("shu yozgan", "yuqoridagi kod", "shu kod", "shu funksiy", "yozgan misoling", "yozgan koding"),
        "Bevosita oldingi javobda yozilgan aniq kod va tushuntirishga tayanib javob ber.",
    ),
    (
        ("farqi nima", "qanday farqi bor", "farqini", "taqqosla", "solishtir"),
        "Asosiy farqlar, afzallik va kamchiliklarni aniq mezonlar bo'yicha to'g'ridan-to'g'ri solishtir.",
    ),
    (
        ("juft sonlar", "juft son"),
        "Eslatma: 'juft sonlar' — 2 ga qoldiqsiz bo'linadigan sonlar (n % 2 === 0).",
    ),
    (
        ("toq sonlar", "toq son"),
        "Eslatma: 'toq sonlar' — 2 ga qoldiqli bo'linadigan sonlar (n % 2 !== 0).",
    ),
    (
        ("ajratib", "saralab"),
        "Eslatma: 'ajratib olish' — shartga mos elementlarni yangi ro'yxat/massivga saralab olish (filter).",
    ),
]


def extract_uzbek_constraints(query: str) -> Dict[str, Any]:
    """
    Extracts logical constraints, negations, read-only guards, contrast clauses
    ('X o'zgarmasligi, aksincha Y'), and multi-part demands from Uzbek queries
    so Qwen3.5-4B models obey subtle user intent without missing half the instruction.
    """
    norm_std = normalize_colloquial_uzbek_spelling(normalize_uzbek_text(query or "")).lower()
    summary_lines: List[str] = []

    read_only_cues = (
        "bu hali savol", "hech narsa qilma", "hozircha tegma", "faylga tegma",
        "o'zgartirma", "ozgartirma", "kod yozma", "faqat savol", "hali hech narsa",
        "tahrirlama", "o'chirma", "ochirma",
    )
    is_question_only = any(c in norm_std for c in read_only_cues)
    if is_question_only:
        summary_lines.append("Faqat savolga javob ber/tushuntir: fayllarga tegma va ortiqcha kod yozma.")

    contrast_cues = (
        "aksincha", "emas, balki", "o'zgarmasligi", "ozgarmasligi",
        "buzmasdan", "buzib qo'yma", "buzib qoyma", "buzma", "saqlab qol",
        "pasaymasin", "tushmasin",
    )
    has_contrast_preservation = any(c in norm_std for c in contrast_cues)
    if has_contrast_preservation:
        summary_lines.append("Zidiyat/saqlash sharti bor: mavjud sifatni pasaytirmasdan har ikki talabni muvozanatda bajar.")

    negative_constraints: List[str] = []
    neg_map = [
        (("uzun yozma", "cho'zma", "chozma", "ortiqcha gap kerak emas", "qisqa bo'lsin"), "Javobni qisqa va lo'nda tut, ortiqcha cho'zma."),
        (("inglizcha yozma", "faqat o'zbekcha", "sof o'zbekcha"), "Faqat sof o'zbek tilida javob ber."),
        (("kutubxonasiz", "kutubxona ishlatma", "tashqi kutubxonasiz"), "Tashqi kutubxona ishlatmasdan sof yechim ber."),
        (("izohsiz", "tushuntirishsiz", "faqat kod"), "Ortiqcha matn yozmasdan faqat kodni ber."),
    ]
    for triggers, rule in neg_map:
        if any(t in norm_std for t in triggers):
            negative_constraints.append(rule)
            summary_lines.append(rule)

    format_constraint = ""
    m_sent = re.search(r"\b([1-5])\s*(?:ta\s+)?jumla", norm_std)
    if m_sent:
        format_constraint = f"Aynan {m_sent.group(1)} jumla atrofida qisqa javob ber."
    elif any(k in norm_std for k in ("jadval", "table qilib", "jadvalda")):
        format_constraint = "Javobni tushunarli Markdown jadval ko'rinishida taqdim et."
    elif any(k in norm_std for k in ("bandma-band", "punktma-punkt", "ro'yxat qilib", "royxat qilib")):
        format_constraint = "Javobni aniq raqamlangan bandlar ko'rinishida ber."
    if format_constraint:
        summary_lines.append(format_constraint)

    multipart_cues = ("hamda ", "shuningdek", "va yana", "ham ", "birga ")
    is_multipart = (
        len(norm_std.split()) >= 7
        and (
            "hamda" in norm_std
            or "shuningdek" in norm_std
            or "va yana" in norm_std
            or norm_std.count(" ham ") >= 2
            or (any(c in norm_std for c in multipart_cues) and has_contrast_preservation)
        )
    )
    if is_multipart:
        summary_lines.append("Savol ko'p qismli: barcha so'ralgan jihatlarning har biriga alohida javob ber.")

    return {
        "is_question_only": is_question_only,
        "has_contrast_preservation": has_contrast_preservation,
        "negative_constraints": negative_constraints,
        "is_multipart": is_multipart,
        "format_constraint": format_constraint,
        "summary_lines": summary_lines,
    }


def build_uzbek_intent_hint(
    query: str,
    prior_user_topic: str = "",
    prior_assistant_topic: str = "",
) -> str:
    """
    Foydalanuvchi savolidagi o'zbekcha buyruq, mantiqiy cheklov, inkor, zidiyat va olmoshlarni
    ("uni", "buni", "sifatini", "aksincha", "hech narsa qilma") model adashmasligi uchun
    ixcham sof o'zbekcha yo'nalish eslatmasiga aylantiradi.
    """
    q_low = normalize_colloquial_uzbek_spelling(normalize_uzbek_text(query)).lower()
    notes: List[str] = []

    anaphoric_starts = (
        "uning ", "buning ", "shuning ", "unda ", "ularning ", "uni ", "buni ", "shuni ",
        "o'shani ", "ikkinchi", "oxirgi", "nega shunday", "nega bunday",
        "bu haqda", "shu haqda", "batafsilroq", "yana misol", "davom et",
    )
    strong_anaphoric_inline = (
        "uning ", "buning ", "shuning ", "o'shani ", "nega shunday", "nega bunday",
        "oldingi ", "avvalgi ", "yuqoridagi ", "tezligini", "sifatini", "xatosini",
    )
    q_words = q_low.split()
    is_short_followup_fragment = (
        len(q_words) <= 4
        and "?" not in q_low
        and not any(m in q_low for m in ("nima", "qanday", "kim", "qachon", "qayerda", "farqi", "salom"))
    )
    anchor_topic = (prior_user_topic or prior_assistant_topic or "").strip()
    if anchor_topic and (
        q_low.startswith(anaphoric_starts)
        or any(f" {p}" in q_low for p in strong_anaphoric_inline)
        or is_short_followup_fragment
    ):
        notes.append(f"Kontekst davomiyligi: bu oldingi mavzu («{anchor_topic[:90]}») bo'yicha davomiy savol.")

    constraints = extract_uzbek_constraints(query)
    for cl in constraints["summary_lines"]:
        if cl not in notes:
            notes.append(cl)

    for triggers, instruction in UZBEK_DIRECTIVE_TRANSLATIONS:
        if any(t in q_low for t in triggers) and instruction not in notes:
            notes.append(instruction)

    if not notes:
        return ""

    return "\n\n[Savol yo'nalishi (javobda takrorlama):\n- " + "\n- ".join(notes[:3]) + "]"


def sanitize_uzbek_stream_token(text: str) -> str:
    """
    Cleans stray CJK characters in streaming output without mutating words or code tokens.
    """
    if not text:
        return ""
    return re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf]+", "", text)


_TRIVIAL_GREETING_TOKENS = {
    "salom", "salo", "salomlar", "assalom", "assalomu", "alaykum", "assalomualaykum",
    "qalaysan", "qalesan", "qalaysiz", "qalesiz", "qandaysan", "qandaysiz", "qalay",
    "privet", "zdravstvuy", "zdravstvuyte", "spasibo", "poka", "hello", "hi", "hey",
    "ok", "okay", "ha", "yoq", "yo'q", "xop", "xo'p",
    "hop", "mayli", "rahmat", "raxmat", "tashakkur", "xayr", "hayr", "zor", "zo'r",
    "yaxshi", "tushundim", "tushunarli", "xazil", "hazil", "xazillashdim", "hazillashdim",
}

_TRIVIAL_SOCIAL_FILLERS = _TRIVIAL_GREETING_TOKENS | {
    "do'stim", "dostim", "aka", "uka", "opa", "ustoz", "bro", "friend", "murod", "bot",
    "ai", "yordamchi", "ishlar", "ahvollar", "tinchmi", "tinchmisiz", "tinchmisan",
    "xayrli", "hayrli", "tong", "kun", "kech", "kak", "dela", "katta", "nima", "gap",
}


def is_trivial_greeting_or_noise(text: str) -> bool:
    """
    Returns True if text is a short greeting, acknowledgement, typo greeting ('salo'),
    or casual banter with no substantive topic worth storing in long-term session memory.
    """
    norm = normalize_uzbek_text(text or "").lower()
    cleaned = re.sub(r"[^a-z0-9'\s]+", " ", norm).strip()
    words = [w.strip("'") for w in cleaned.split() if w.strip("'")]
    if not words:
        return True
    if len(words) == 1 and (words[0] in _TRIVIAL_GREETING_TOKENS or len(words[0]) <= 3):
        return True
    if len(words) <= 4 and any(w in _TRIVIAL_GREETING_TOKENS for w in words):
        # Only treat as trivial greeting if every word is a social/greeting filler (not a real topic like 'SQLite' or 'Amir Temur')
        if all(w in _TRIVIAL_SOCIAL_FILLERS for w in words):
            return True
    return False


def _normalize_colloquial_prose_segment(segment: str) -> str:
    if not segment:
        return segment

    lines = segment.split("\n")
    norm_lines: List[str] = []
    replacements = (
        (r"\byogyapti\b", "yog'yapti"),
        (r"\byomgir\b", "yomg'ir"),
        (r"\braxmat\b", "rahmat"),
        (r"\bqalesan\b", "qalaysan"),
        (r"\bqalesiz\b", "qalaysiz"),
        (r"\bqandey\b", "qanday"),
        (r"\bqande\b", "qanday"),
        (r"\bqanaqa\b", "qanday"),
        (r"\bnma\b", "nima"),
        (r"\bnmaga\b", "nimaga"),
        (r"\bbo'masa\b", "bo'lmasa"),
        (r"\bbolmasa\b", "bo'lmasa"),
        (r"\bbomasa\b", "bo'lmasa"),
        (r"\bbn\b", "bilan"),
        (r"\bbln\b", "bilan"),
        (r"\bucn\b", "uchun"),
        (r"\buchn\b", "uchun"),
        (r"\blkn\b", "lekin"),
        (r"\bkk\b", "kerak"),
        (r"\bkere\b", "kerak"),
        (r"\bmkn\b", "mumkin"),
        (r"\bmknmi\b", "mumkinmi"),
        (r"\bqatta\b", "qayerda"),
        (r"\bqattan\b", "qayerdan"),
        (r"\bhozi\b", "hozir"),
        (r"\bxozir\b", "hozir"),
        (r"\bxam\b", "ham"),
        (r"\bxali\b", "hali"),
        (r"\bnechi\b", "necha"),
        (r"\bshunaqa\b", "shunday"),
        (r"\bwunaqa\b", "shunday"),
        (r"\bwunday\b", "shunday"),
        (r"\byaxwi\b", "yaxshi"),
        (r"\bbowqa\b", "boshqa"),
        (r"\biwlamayapti\b", "ishlamayapti"),
        (r"\biwlayapti\b", "ishlayapti"),
        (r"\btuwunmadim\b", "tushunmadim"),
        (r"\btuwuntir([a-z']*)\b", r"tushuntir\1"),
        (r"\btushintir([a-z']*)\b", r"tushuntir\1"),
        (r"\bqb\s+ber\b", "qilib ber"),
        (r"\bqber\b", "qilib ber"),
        (r"\baksinxha\b", "aksincha"),
        (r"\bbo'yihca\b", "bo'yicha"),
        (r"\bboyihca\b", "bo'yicha"),
        (r"\bboyicha\b", "bo'yicha"),
        (r"\bmasalalr([a-z']*)\b", r"masalalar\1"),
        (r"\boxshamayapti\b", "o'xshamayapti"),
        (r"\brivojlantr([a-z']*)\b", r"rivojlantir\1"),
    )

    for ln in lines:
        if not ln.strip():
            norm_lines.append("")
            continue
        out = cyrillic_to_latin(ln.strip())
        for variant in APOSTROPHE_VARIANTS:
            out = out.replace(variant, "'")
        out = re.sub(r"[ \t]+", " ", out)

        # 1. Present continuous & past colloquial suffixes:
        out = re.sub(r"\b([A-Za-z']{2,})ya(?:pd|bd)i\b", r"\1yapti", out, flags=re.IGNORECASE)
        out = re.sub(r"\b([A-Za-z']{2,})ya(?:pss|bss|bs|ps)an\b", r"\1yapsan", out, flags=re.IGNORECASE)
        out = re.sub(r"\b([A-Za-z']{2,})yabman\b", r"\1yapman", out, flags=re.IGNORECASE)
        out = re.sub(r"\b([A-Za-z']{2,})yabmiz\b", r"\1yapmiz", out, flags=re.IGNORECASE)
        out = re.sub(r"\b([A-Za-z']{2,})yabsiz\b", r"\1yapsiz", out, flags=re.IGNORECASE)
        out = re.sub(r"\b(tushunmad|qil|qild|yoz|ko'r|kord|bild|aytd|o'qid)m\b", r"\1im", out, flags=re.IGNORECASE)

        # 2. Chat-Uzbek 'w'->'sh' phonetic substitutions & common spoken/SMS shorthand
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.IGNORECASE)

        out = re.sub(r"\bxazil(lash[a-z']*)?\b", lambda m: "hazil" + (m.group(1) or ""), out, flags=re.IGNORECASE)
        out = re.sub(r"\bozbek(cha|iston|tili)?\b", lambda m: "o'zbek" + (m.group(1) or ""), out, flags=re.IGNORECASE)
        norm_lines.append(out)

    return "\n".join(norm_lines)


def normalize_colloquial_uzbek_spelling(text: str) -> str:
    """
    Normalizes common spoken/typed/chat Uzbek Latin spelling variants and typos to standard
    literary Uzbek so Qwen3.5-4B LLMs parse intent, verbs, and everyday words reliably without
    shattering them into noisy subwords. Never alters fenced code blocks or English code identifiers.
    """
    if not text:
        return text

    if "```" not in text:
        return _normalize_colloquial_prose_segment(normalize_uzbek_text(text))

    parts = re.split(r"(```[\s\S]*?(?:```|\Z))", text)
    rebuilt: List[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            rebuilt.append(part)
        else:
            rebuilt.append(_normalize_colloquial_prose_segment(part))
    return "".join(rebuilt)


def build_uzbek_colloquial_hint(query: str) -> str:
    """
    Returns a tiny internal spelling clarification note ONLY when the user's casual Uzbek
    contains real colloquial/SMS shorthand or typos (ignoring minor apostrophe/spacing diffs)
    and keeps the hint short so long prompts are never echoed in full.
    """
    base = normalize_uzbek_text(query or "")
    if not base or len(base) > 320:
        return ""
    std = normalize_colloquial_uzbek_spelling(base)
    if not std or std.lower() == base.lower():
        return ""
    base_letters = re.sub(r"\s+", " ", base.lower().replace("'", "")).strip()
    std_letters = re.sub(r"\s+", " ", std.lower().replace("'", "")).strip()
    if base_letters == std_letters:
        return ""
    snippet = std if len(std) <= 220 else (std[:217].rstrip() + "...")
    return f'\n\n[Adabiy imlo: "{snippet}"]'



