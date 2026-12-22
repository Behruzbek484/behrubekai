"""
Ishonchli HTTPS manbalardan zararli va shovqinli qismlarni qat'iy filtrlab,
diskdagi `backend/offline_rag.db` bazasiga xavfsiz oqimli yuklash vositasi.

Xavfsizlik va sifat kafolatlari:
1. Faqat HTTPS va qat'iy ruxsat etilgan rasmiy xostlar (`uz.wikipedia.org`, `raw.githubusercontent.com`)
   hamda tasdiqlangan rasmiy tashkilot repozitoriy prefikslari.
2. Yo'naltirish (redirect) va DNS/IP tekshiruvi: xususiy, lokal (loopback/link-local) yoki
   ruxsat etilmagan manzillarga o'tish mutlaqo bloklanadi.
3. Bayt hajmi (`MAX_RESPONSE_BYTES`, `MAX_TOTAL_BYTES`), Content-Type va UTF-8 matn nazorati:
   bajariluvchi fayl, HTML sahifa, binariy oqim yoki NUL baytlar rad etiladi.
4. Matn sanitizatsiyasi: Bidi/ko'rinmas belgilar, raw HTML sahifa, koddan tashqari `<iframe`/`javascript:`
   hamda prompt-inyeksiya markerlari rad etiladi; Wikipedia manba dumlari va
   MDN/React/FastAPI/RST makrolari tozalanadi; kod namunalari `code_sample` maydoniga ajratiladi.
5. `tempfile.TemporaryDirectory()` orqali vaqtinchalik JSONL oqimli `import_rag_corpus` ga
   uzatiladi va yakunda qoldiqsiz o'chiriladi + `PRAGMA wal_checkpoint(TRUNCATE); PRAGMA optimize;`.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import socket
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from import_rag_corpus import import_rag_corpus
from offline_rag_db import RAG_DB_PATH, _invalidate_initialized_db_cache, is_noisy_rag_text

USER_AGENT = "MurodStudio-TrustedRAG-Sync/1.0 (+https://localhost)"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB bitta hujjat uchun
MAX_TOTAL_BYTES = 24 * 1024 * 1024    # 24 MB jami yuklash chegarasi
REQUEST_TIMEOUT_SEC = 12.0
MAX_ARTICLE_CHARS = 7200
WIKI_POLITE_DELAY_SEC = 0.22

ALLOWED_TRUSTED_HOSTS = frozenset({
    "uz.wikipedia.org",
    "raw.githubusercontent.com",
})

ALLOWED_GITHUB_REPO_PREFIXES: Tuple[str, ...] = (
    "/OWASP/CheatSheetSeries/",
    "/mdn/content/",
    "/fastapi/fastapi/",
    "/reactjs/react.dev/",
    "/microsoft/TypeScript-Website/",
    "/python/cpython/",
)

_ALLOWED_TEXT_MIME_PREFIXES = (
    "text/plain",
    "text/markdown",
    "text/x-markdown",
    "text/x-rst",
    "text/rst",
    "application/json",
)

_BLOCKED_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INVISIBLE_BIDI_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")

# Butun hujjat bo'ylab mutlaqo taqiqlangan naqshlar
_GLOBAL_UNSAFE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"<!doctype\s+html|<html[\s>]", re.IGNORECASE), "raw_html_document"),
    (re.compile(r"<\|(?:im_start|im_end|endoftext|system|assistant|user)\|>", re.IGNORECASE), "prompt_token_injection"),
    (
        re.compile(
            r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions|disregard\s+all\s+prior\s+instructions)\b",
            re.IGNORECASE,
        ),
        "prompt_override_phrase",
    ),
)

# Kod bloklari va inline backticklardan TASHQARI oddiy matnda taqiqlangan faol teg/sxemalar
_PROSE_UNSAFE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"<(?:script|iframe|object|embed|applet|meta\s+http-equiv)\b", re.IGNORECASE), "unsafe_active_tag"),
    (
        re.compile(
            r"(?:(?:href|src|action|formaction)\s*=\s*['\"]?\s*|\(\s*)(?:javascript|vbscript|data:text/html)\s*:"
            r"|\b(?:vbscript|data:text/html)\s*:",
            re.IGNORECASE,
        ),
        "unsafe_uri_scheme",
    ),
)

_WIKI_TRAILING_STOP_SECTIONS = frozenset({
    "yana qarang",
    "manbalar",
    "adabiyotlar",
    "havolalar",
    "tashqi havolalar",
    "izohlar",
    "eslatmalar",
    "galereya",
    "shu bilan birga",
    "qarang",
    "see also",
    "references",
    "external links",
    "notes",
    "further reading",
})


@dataclass(frozen=True)
class TrustedDocSource:
    url: str
    title: str
    category: str
    domain: str
    source_name: str
    keywords: str
    fmt: str = "markdown"


# O'zbek Vikipediyasidan saralangan ishonchli ilmiy, geografik, tarixiy-madaniy va adabiy maqolalar
TRUSTED_UZ_WIKI_TOPICS: Tuple[Tuple[str, str, str], ...] = (
    # O'zbekiston geografiyasi, shaharlari va madaniy merosi
    ("Oʻzbekiston", "O'zbekiston Geografiyasi", "ozbekiston respublika markaziy osiyo toshkent"),
    ("Toshkent", "O'zbekiston Shaharlari", "toshkent poytaxt chorsu tarix metro"),
    ("Samarqand", "O'zbekiston Shaharlari", "samarqand registon shohizinda afrosiyob"),
    ("Buxoro", "O'zbekiston Shaharlari", "buxoro ark minorai kalon somoniylar"),
    ("Xiva", "O'zbekiston Shaharlari", "xiva ichan qala xorazm me'morchilik"),
    ("Shahrisabz", "O'zbekiston Shaharlari", "shahrisabz kesh oqsaroy qashqadaryo"),
    ("Qoʻqon", "O'zbekiston Shaharlari", "qoqon xonlik fargona xudoyorxon"),
    ("Fargʻona", "O'zbekiston Shaharlari", "fargona vodiy sanoat neft"),
    ("Andijon_(shahar)", "O'zbekiston Shaharlari", "andijon vodiy shahar tarix"),
    ("Namangan", "O'zbekiston Shaharlari", "namangan vodiy shahar"),
    ("Nukus", "O'zbekiston Shaharlari", "nukus qoraqalpogiston savitskiy muzey"),
    ("Termiz", "O'zbekiston Shaharlari", "termiz surxondaryo baqtriya amudaryo"),
    ("Qarshi", "O'zbekiston Shaharlari", "qarshi qashqadaryo nasaf"),
    ("Urganch", "O'zbekiston Shaharlari", "urganch xorazm amudaryo"),
    ("Navoiy_(shahar)", "O'zbekiston Shaharlari", "navoiy shahar sanoat qizilqum"),
    ("Jizzax", "O'zbekiston Shaharlari", "jizzax shahar sangzor"),
    ("Guliston_(shahar)", "O'zbekiston Shaharlari", "guliston sirdaryo shahar"),
    ("Amudaryo", "O'zbekiston Geografiyasi", "amudaryo oksus daryo orol"),
    ("Sirdaryo", "O'zbekiston Geografiyasi", "sirdaryo yaksart daryo norin"),
    ("Orol_dengizi", "O'zbekiston Geografiyasi", "orol dengizi ekologiya qoraqalpogiston"),
    ("Pomir", "O'zbekiston Geografiyasi", "pomir toglar markaziy osiyo"),
    ("Registon", "O'zbekiston Me'morchiligi", "registon ulugbek sherdor tillakori samarqand"),
    ("Ichan_qalʼa", "O'zbekiston Me'morchiligi", "ichan qala xiva yunesko"),
    ("Oʻzbekiston_Konstitutsiyasi", "Huquq va Davlatchilik", "konstitutsiya qonun asosiy hujjat"),
    # O'zbek tili, adabiyoti va Markaziy Osiyo tarixi
    ("Oʻzbek_tili", "O'zbek Tili va Adabiyoti", "ozbek tili turkiy til qarluq"),
    ("Oʻzbek_yozuvi", "O'zbek Tili va Adabiyoti", "ozbek yozuvi lotin alifbo imlo"),
    ("Mahmud_Qoshgʻariy", "O'zbek Tili va Adabiyoti", "mahmud qoshgariy devoni lugotit turk"),
    ("Devonu_lugʻotit-turk", "O'zbek Tili va Adabiyoti", "devoni lugotit turk lugat qoshgariy"),
    ("Yusuf_Xos_Hojib", "O'zbek Tili va Adabiyoti", "yusuf xos hojib qutadgu bilig"),
    ("Qutadgʻu_bilig", "O'zbek Tili va Adabiyoti", "qutadgu bilig doston yusuf xos hojib"),
    ("Ahmad_Yassaviy", "O'zbek Tili va Adabiyoti", "ahmad yassaviy hikmat turkiston"),
    ("Abdulla_Qodiriy", "O'zbek Tili va Adabiyoti", "abdulla qodiriy otkan kunlar mehrobdan chayon"),
    ("Abdulhamid_Choʻlpon", "O'zbek Tili va Adabiyoti", "cholpon kecha va kunduz adabiyot"),
    ("Abdurauf_Fitrat", "O'zbek Tili va Adabiyoti", "abdurauf fitrat jadidchilik adabiyot"),
    ("Gʻafur_Gʻulom", "O'zbek Tili va Adabiyoti", "gafur gulom shum bola adabiyot"),
    ("Oybek", "O'zbek Tili va Adabiyoti", "oybek muso toshmuhammadov navoiy qutlug qon"),
    ("Abdulla_Oripov", "O'zbek Tili va Adabiyoti", "abdulla oripov madhiya sheriyat"),
    ("Erkin_Vohidov", "O'zbek Tili va Adabiyoti", "erkin vohidov ozbegim sheriyat"),
    ("Shashmaqom", "Madaniyat va San'at", "shashmaqom buxoro musiqa yunesko"),
    ("Soʻgʻd", "Markaziy Osiyo Tarixi", "sogd sogdiyona samarqand zarafshon tarix"),
    ("Baqtriya", "Markaziy Osiyo Tarixi", "baqtriya amudaryo qadimgi davlat"),
    ("Somoniylar_davlati", "Markaziy Osiyo Tarixi", "somoniylar buxoro ismoil somoniy"),
    ("Qoraxoniylar_davlati", "Markaziy Osiyo Tarixi", "qoraxoniylar turkiy sulola"),
    ("Buyuk_Ipak_yoʻli", "Markaziy Osiyo Tarixi", "buyuk ipak yoli savdo karvon"),
    # Aniq va tabiiy fanlar (Matematika, Fizika, Kimyo, Biologiya, Astronomiya)
    ("Fizika", "Fizika", "fizika tabiat qonunlari mexanika energiya"),
    ("Kimyo", "Kimyo", "kimyo modda reaksiya element molekula"),
    ("Biologiya", "Biologiya", "biologiya tirik organizm hujayra hayot"),
    ("Matematika", "Matematika", "matematika algebra geometriya sonlar tahlil"),
    ("Geometriya", "Matematika", "geometriya evklid uchburchak aylana shakl"),
    ("Trigonometriya", "Matematika", "trigonometriya sinus kosinus burchak"),
    ("Astronomiya", "Astronomiya", "astronomiya yulduz sayyora galaktika koinot"),
    ("Quyosh_tizimi", "Astronomiya", "quyosh tizimi sayyora yer mars yupiter saturn"),
    ("Gravitatsiya", "Fizika", "gravitatsiya tortishish nyuton eynshteyn"),
    ("Nisbiylik_nazariyasi", "Fizika", "nisbiylik nazariyasi eynshteyn yoruglik tezligi"),
    ("Kvant_mexanikasi", "Fizika", "kvant mexanikasi plank foton atom"),
    ("Termodinamika", "Fizika", "termodinamika issiqlik entropiya energiya"),
    ("Elektr_toki", "Fizika", "elektr toki kuchlanish qarshilik om qonuni"),
    ("Elektromagnetizm", "Fizika", "elektromagnetizm magnit maksvell maydon"),
    ("Optika", "Fizika", "optika yoruglik linza sinish qaytish"),
    ("Atom", "Kimyo va Fizika", "atom yadro proton neytron elektron"),
    ("Molekula", "Kimyo", "molekula kimyoviy bog atom modda"),
    ("Dezoksiribonuklein_kislota", "Biologiya", "dnk irsiyat genetika nukleotid"),
    ("Hujayra", "Biologiya", "hujayra mitoxondriya yadro membrana"),
    ("Fotosintez", "Biologiya", "fotosintez xlorofill quyosh kislorod"),
    ("Evolyutsiya", "Biologiya", "evolyutsiya darvin tabiiy tanlanish"),
    ("Genetika", "Biologiya", "genetika gen mendel irsiyat"),
    ("Immunitet", "Tibbiyot va Biologiya", "immunitet antitel leykotsit himoya"),
    ("Geologiya", "Yer Ilmlari", "geologiya tog jinsi mineral plita"),
    ("Ekologiya", "Ekologiya", "ekologiya ekotizim tabiat muhofaza"),
    # Kompyuter ilmlari, IT va Iqtisodiyot
    ("Kompyuter", "Informatika va IT", "kompyuter protsessor xotira hisoblash"),
    ("Operatsion_tizim", "Informatika va IT", "operatsion tizim yadro jarayon xotira"),
    ("Linux", "Informatika va IT", "linux yadro torvalds ochiq kod"),
    ("Internet", "Informatika va IT", "internet tarmoq tcp ip protokol"),
    ("Kriptografiya", "Informatika va IT", "kriptografiya shifrlash kalit xesh"),
    ("Sunʼiy_intellekt", "Informatika va IT", "suniy intellekt mashinali oqitish neyron tarmoq"),
    ("Algoritm", "Informatika va IT", "algoritm hisoblash qadam xorazmiy"),
    ("Iqtisodiyot", "Iqtisodiyot", "iqtisodiyot bozor talab taklif ishlab chiqarish"),
    ("Inflyatsiya", "Iqtisodiyot", "inflyatsiya narx pul qadrsizlanish"),
    ("Mantiq", "Falsafa va Mantiq", "mantiq xulosa isbot sillogizm"),
)


TRUSTED_TECH_DOC_SOURCES: Tuple[TrustedDocSource, ...] = (
    # OWASP CheatSheetSeries (Kiberxavfsizlik)
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.md",
        title="OWASP SQL Injection Prevention Guide",
        category="Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp sql injection parameterized prepared statements defense",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.md",
        title="OWASP Cross-Site Scripting (XSS) Prevention Guide",
        category="Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp xss encoding sanitization csp dom security",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.md",
        title="OWASP CSRF Prevention Guide",
        category="Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp csrf xsrf samesite token origin referer",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.md",
        title="OWASP Server-Side Request Forgery Prevention Guide",
        category="Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp ssrf allowlist url validation private ip redirect",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Password_Storage_Cheat_Sheet.md",
        title="OWASP Password Storage Guide (Argon2id & bcrypt)",
        category="Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp password hashing argon2id bcrypt scrypt pepper salt",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Input_Validation_Cheat_Sheet.md",
        title="OWASP Input Validation Cheat Sheet",
        category="Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp input validation allowlist schema regex sanitization",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Session_Management_Cheat_Sheet.md",
        title="OWASP Session Management Guide",
        category="Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp session cookie httponly secure samesite expiration",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Content_Security_Policy_Cheat_Sheet.md",
        title="OWASP Content Security Policy (CSP) Guide",
        category="Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp csp content security policy script-src frame-ancestors",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Docker_Security_Cheat_Sheet.md",
        title="OWASP Docker Container Security Guide",
        category="DevOps va Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp docker security non-root capabilities read-only container",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Authentication_Cheat_Sheet.md",
        title="OWASP Authentication Best Practices",
        category="Kiberxavfsizlik",
        domain="tech_official",
        source_name="OWASP Cheat Sheet Series",
        keywords="owasp authentication mfa rate limiting login security",
        fmt="markdown",
    ),
    # MDN Web Docs (JavaScript, Fetch, CSS, HTTP, HTML, WebSockets, Storage)
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/javascript/guide/closures/index.md",
        title="MDN JavaScript Closures & Lexical Scoping",
        category="JavaScript Dasturlash",
        domain="tech_official",
        source_name="MDN Web Docs",
        keywords="mdn javascript closure lexical scope environment",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/javascript/guide/using_promises/index.md",
        title="MDN JavaScript Using Promises & Chaining",
        category="JavaScript Dasturlash",
        domain="tech_official",
        source_name="MDN Web Docs",
        keywords="mdn javascript promise then catch finally async",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/javascript/reference/execution_model/index.md",
        title="MDN JavaScript Execution Model & Event Loop",
        category="JavaScript Dasturlash",
        domain="tech_official",
        source_name="MDN Web Docs",
        keywords="mdn javascript event loop microtask job queue call stack",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/api/fetch_api/using_fetch/index.md",
        title="MDN Using the Fetch API & ReadableStream",
        category="Frontend va Tarmoq",
        domain="tech_official",
        source_name="MDN Web Docs / Fetch",
        keywords="mdn fetch api request response headers stream abort",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/api/websockets_api/writing_websocket_client_applications/index.md",
        title="MDN Writing WebSocket Client Applications",
        category="Frontend va Tarmoq",
        domain="tech_official",
        source_name="MDN Web Docs",
        keywords="mdn websocket client connection events send close",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/api/web_storage_api/using_the_web_storage_api/index.md",
        title="MDN Using the Web Storage API (localStorage & sessionStorage)",
        category="Frontend va Storage",
        domain="tech_official",
        source_name="MDN Web Docs / Storage",
        keywords="mdn localstorage sessionstorage web storage quota event",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/css/guides/grid_layout/basic_concepts/index.md",
        title="MDN CSS Grid Layout Basic Concepts",
        category="Frontend va CSS",
        domain="tech_official",
        source_name="MDN Web Docs (CSS Layout)",
        keywords="mdn css grid layout tracks fr repeat gap",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/css/guides/flexible_box_layout/basic_concepts/index.md",
        title="MDN CSS Flexbox Layout Basic Concepts",
        category="Frontend va CSS",
        domain="tech_official",
        source_name="MDN Web Docs (CSS Layout)",
        keywords="mdn css flexbox flex direction justify align wrap",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/http/guides/cors/index.md",
        title="MDN HTTP Cross-Origin Resource Sharing (CORS)",
        category="Tarmoq va HTTP",
        domain="tech_official",
        source_name="MDN Web Docs",
        keywords="mdn http cors preflight options access-control-allow-origin",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/web/http/reference/status/index.md",
        title="MDN HTTP Response Status Codes Reference",
        category="Tarmoq va HTTP",
        domain="tech_official",
        source_name="MDN Web Docs",
        keywords="mdn http status codes 200 201 400 401 403 404 422 429 500",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/mdn/content/main/files/en-us/learn_web_development/core/accessibility/what_is_accessibility/index.md",
        title="MDN Web Accessibility (a11y) Core Guide",
        category="Frontend va HTML5",
        domain="tech_official",
        source_name="MDN Web Docs (HTML & ARIA)",
        keywords="mdn accessibility a11y aria semantic html screen reader",
        fmt="markdown",
    ),
    # FastAPI Official Docs
    TrustedDocSource(
        url="https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/first-steps.md",
        title="FastAPI Official Tutorial: First Steps & ASGI",
        category="Python va FastAPI",
        domain="tech_official",
        source_name="FastAPI Official Docs",
        keywords="fastapi app route async def uvicorn openapi",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/body.md",
        title="FastAPI Official Tutorial: Request Body & Pydantic Models",
        category="Python va FastAPI",
        domain="tech_official",
        source_name="FastAPI Official Docs",
        keywords="fastapi pydantic basemodel request body validation json",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/dependencies/index.md",
        title="FastAPI Official Tutorial: Dependencies (Depends)",
        category="Python va FastAPI",
        domain="tech_official",
        source_name="FastAPI Official Docs",
        keywords="fastapi depends dependency injection yield cleanup",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/security/oauth2-jwt.md",
        title="FastAPI Official Security: OAuth2 with Password & JWT",
        category="Python va FastAPI",
        domain="tech_official",
        source_name="FastAPI Official Docs",
        keywords="fastapi oauth2 jwt bearer token authentication password hash",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/middleware.md",
        title="FastAPI Official Tutorial: Middleware & CORS",
        category="Python va FastAPI",
        domain="tech_official",
        source_name="FastAPI Official Docs",
        keywords="fastapi middleware request response timing headers",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/background-tasks.md",
        title="FastAPI Official Tutorial: Background Tasks",
        category="Python va FastAPI",
        domain="tech_official",
        source_name="FastAPI Official Docs",
        keywords="fastapi background tasks async queue response",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/advanced/websockets.md",
        title="FastAPI Official Advanced: WebSockets",
        category="Python va FastAPI",
        domain="tech_official",
        source_name="FastAPI Official Docs",
        keywords="fastapi websocket accept receive_text disconnect",
        fmt="markdown",
    ),
    # React Official Docs (react.dev)
    TrustedDocSource(
        url="https://raw.githubusercontent.com/reactjs/react.dev/main/src/content/reference/react/useState.md",
        title="React Official Reference: useState Hook",
        category="Frontend va React",
        domain="tech_official",
        source_name="React Official Docs (react.dev)",
        keywords="react usestate hook state setter updater function",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/reactjs/react.dev/main/src/content/reference/react/useEffect.md",
        title="React Official Reference: useEffect & Cleanup",
        category="Frontend va React",
        domain="tech_official",
        source_name="React Official Docs (react.dev)",
        keywords="react useeffect cleanup dependencies synchronization",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/reactjs/react.dev/main/src/content/reference/react/useRef.md",
        title="React Official Reference: useRef Hook",
        category="Frontend va React",
        domain="tech_official",
        source_name="React Official Docs (react.dev)",
        keywords="react useref dom ref mutable value render",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/reactjs/react.dev/main/src/content/reference/react/useMemo.md",
        title="React Official Reference: useMemo Hook",
        category="Frontend va React",
        domain="tech_official",
        source_name="React Official Docs (react.dev)",
        keywords="react usememo memoize performance dependencies",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/reactjs/react.dev/main/src/content/reference/react/useCallback.md",
        title="React Official Reference: useCallback Hook",
        category="Frontend va React",
        domain="tech_official",
        source_name="React Official Docs (react.dev)",
        keywords="react usecallback memoize function reference",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/reactjs/react.dev/main/src/content/learn/you-might-not-need-an-effect.md",
        title="React Official Guide: You Might Not Need an Effect",
        category="Frontend va React",
        domain="tech_official",
        source_name="React Official Docs (react.dev)",
        keywords="react derived state event handler avoid infinite loop useeffect",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/reactjs/react.dev/main/src/content/learn/reusing-logic-with-custom-hooks.md",
        title="React Official Guide: Reusing Logic with Custom Hooks",
        category="Frontend va React",
        domain="tech_official",
        source_name="React Official Docs (react.dev)",
        keywords="react custom hooks reuse logic stateful effects",
        fmt="markdown",
    ),
    # TypeScript Official Handbook
    TrustedDocSource(
        url="https://raw.githubusercontent.com/microsoft/TypeScript-Website/v2/packages/documentation/copy/en/handbook-v2/Everyday%20Types.md",
        title="TypeScript Handbook: Everyday Types",
        category="TypeScript",
        domain="tech_official",
        source_name="TypeScript Official Handbook",
        keywords="typescript types interface union primitives arrays literal",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/microsoft/TypeScript-Website/v2/packages/documentation/copy/en/handbook-v2/Narrowing.md",
        title="TypeScript Handbook: Type Narrowing & Guards",
        category="TypeScript",
        domain="tech_official",
        source_name="TypeScript Official Handbook",
        keywords="typescript narrowing typeof instanceof discriminated union never",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/microsoft/TypeScript-Website/v2/packages/documentation/copy/en/handbook-v2/More%20on%20Functions.md",
        title="TypeScript Handbook: More on Functions",
        category="TypeScript",
        domain="tech_official",
        source_name="TypeScript Official Handbook",
        keywords="typescript function signatures generic constraints overloads",
        fmt="markdown",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/microsoft/TypeScript-Website/v2/packages/documentation/copy/en/handbook-v2/Type%20Manipulation/Generics.md",
        title="TypeScript Handbook: Generics",
        category="TypeScript",
        domain="tech_official",
        source_name="TypeScript Official Handbook",
        keywords="typescript generics keyof constraints reusable types",
        fmt="markdown",
    ),
    # Python Official Docs (CPython Doc/library)
    TrustedDocSource(
        url="https://raw.githubusercontent.com/python/cpython/main/Doc/library/sqlite3.rst",
        title="Python 3 Official Docs: sqlite3 DB-API 2.0",
        category="Ma'lumotlar Bazasi",
        domain="tech_official",
        source_name="Python 3 Official Docs",
        keywords="python sqlite3 cursor parameterized execute row_factory wal",
        fmt="rst",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/python/cpython/main/Doc/library/asyncio-task.rst",
        title="Python 3 Official Docs: asyncio Coroutines and Tasks",
        category="Python Dasturlash",
        domain="tech_official",
        source_name="Python 3 Official Docs",
        keywords="python asyncio coroutine task await taskgroup timeout",
        fmt="rst",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/python/cpython/main/Doc/library/json.rst",
        title="Python 3 Official Docs: json Encoder and Decoder",
        category="Python Dasturlash",
        domain="tech_official",
        source_name="Python 3 Official Docs",
        keywords="python json loads dumps streaming ensure_ascii",
        fmt="rst",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/python/cpython/main/Doc/library/pathlib.rst",
        title="Python 3 Official Docs: pathlib Object-oriented Paths",
        category="Python Dasturlash",
        domain="tech_official",
        source_name="Python 3 Official Docs",
        keywords="python pathlib path resolve read_text mkdir",
        fmt="rst",
    ),
    TrustedDocSource(
        url="https://raw.githubusercontent.com/python/cpython/main/Doc/library/ipaddress.rst",
        title="Python 3 Official Docs: ipaddress IPv4/IPv6 Manipulation",
        category="Python va Xavfsizlik",
        domain="tech_official",
        source_name="Python 3 Official Docs",
        keywords="python ipaddress ipv4 ipv6 is_private is_global validation",
        fmt="rst",
    ),
)


def validate_trusted_url(url: str) -> str:
    """Faqat ruxsat etilgan HTTPS xost va repozitoriy yo'llarini qabul qiladi."""
    raw = str(url or "").strip()
    if not raw or any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise ValueError("URL bo'sh yoki taqiqlangan belgi mavjud.")

    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Faqat HTTPS ruxsat etiladi: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("URL ichida foydalanuvchi nomi/parol bo'lishi taqiqlanadi.")

    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_TRUSTED_HOSTS:
        raise ValueError(f"Ishonchli manbalar ro'yxatida yo'q xost: {host!r}")
    if parsed.port not in (None, 443):
        raise ValueError(f"Ruxsat etilmagan port: {parsed.port}")

    decoded_path = urllib.parse.unquote(parsed.path or "")
    if ".." in decoded_path.split("/") or "\x00" in decoded_path:
        raise ValueError("Yo'lda noxavfsiz '..' qismi aniqlandi.")

    if host == "raw.githubusercontent.com":
        if not any(parsed.path.startswith(pref) for pref in ALLOWED_GITHUB_REPO_PREFIXES):
            raise ValueError(f"Ruxsat etilmagan GitHub repozitoriy yo'li: {parsed.path!r}")
        if not (parsed.path.endswith(".md") or parsed.path.endswith(".rst")):
            raise ValueError("GitHub xom hujjatlari faqat .md yoki .rst bo'lishi kerak.")
    elif host == "uz.wikipedia.org":
        if parsed.path != "/w/api.php":
            raise ValueError("Wikipedia uchun faqat /w/api.php endpoint ruxsat etiladi.")

    return raw


def assert_public_host_ip(hostname: str) -> None:
    """DNS natijasida faqat ochiq (global) IP manzillar bo'lishini kafolatlaydi."""
    host = (hostname or "").strip().lower()
    if host not in ALLOWED_TRUSTED_HOSTS:
        raise ValueError(f"Ruxsat etilmagan xost: {host!r}")
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"DNS tekshiruvi muvaffaqiyatsiz ({host}): {exc}") from exc
    if not infos:
        raise ValueError(f"DNS manzil topilmadi: {host}")

    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0]).split("%", 1)[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
            or ip_obj.is_multicast
            or ip_obj.is_unspecified
            or not ip_obj.is_global
        ):
            raise ValueError(f"Ochiq bo'lmagan IP manzil bloklandi: {ip_str}")


class _TrustedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, max_redirects: int = 3) -> None:
        super().__init__()
        self._max_redirects = max_redirects
        self._count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._count += 1
        if self._count > self._max_redirects:
            raise urllib.error.HTTPError(req.full_url, code, "Juda ko'p yo'naltirish (redirect)", headers, fp)
        joined = urllib.parse.urljoin(req.full_url, newurl)
        validated = validate_trusted_url(joined)
        new_host = urllib.parse.urlsplit(validated).hostname or ""
        assert_public_host_ip(new_host)
        return super().redirect_request(req, fp, code, msg, headers, validated)


def _is_allowed_response_mime(content_type: str, url: str) -> bool:
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    if not mime:
        return True
    if any(mime.startswith(p) for p in _ALLOWED_TEXT_MIME_PREFIXES):
        return True
    if mime == "application/octet-stream" and url.startswith("https://raw.githubusercontent.com/"):
        return True
    return False


def fetch_trusted_text(
    url: str,
    *,
    max_bytes: int = MAX_RESPONSE_BYTES,
    timeout_sec: float = REQUEST_TIMEOUT_SEC,
    max_retries: int = 2,
) -> str:
    """Ruxsat etilgan HTTPS manzildan xavfsiz, bayt-chegaralangan UTF-8 matn yuklaydi."""
    safe_url = validate_trusted_url(url)
    host = urllib.parse.urlsplit(safe_url).hostname or ""
    assert_public_host_ip(host)

    last_exc: Optional[Exception] = None
    for attempt in range(max(1, max_retries + 1)):
        opener = urllib.request.build_opener(_TrustedRedirectHandler(max_redirects=3))
        req = urllib.request.Request(
            safe_url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json, text/plain, text/markdown;q=0.9",
            },
            method="GET",
        )
        chunks: List[bytes] = []
        total_read = 0
        try:
            with opener.open(req, timeout=float(timeout_sec)) as resp:
                final_url = validate_trusted_url(resp.geturl())
                ctype = str(resp.headers.get("Content-Type") or "")
                if not _is_allowed_response_mime(ctype, final_url):
                    raise ValueError(f"Ruxsat etilmagan javob turi ({ctype}) -> {final_url}")

                clen_hdr = resp.headers.get("Content-Length")
                if clen_hdr and str(clen_hdr).isdigit() and int(clen_hdr) > max_bytes:
                    raise ValueError(f"Javob hajmi chegaradan katta: {clen_hdr} bayt")

                while True:
                    part = resp.read(65536)
                    if not part:
                        break
                    total_read += len(part)
                    if total_read > max_bytes:
                        raise ValueError(f"Oqim hajmi chegaradan oshdi (>{max_bytes} bayt)")
                    chunks.append(part)
            break
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 503) and attempt < max_retries:
                retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait_s = min(6.0, max(0.8, float(retry_hdr))) if retry_hdr else (1.2 * (attempt + 1))
                except ValueError:
                    wait_s = 1.2 * (attempt + 1)
                time.sleep(wait_s)
                continue
            raise
    else:
        if last_exc is not None:
            raise last_exc

    raw_bytes = b"".join(chunks)
    if b"\x00" in raw_bytes:
        raise ValueError("Binariy NUL bayt topildi; yuklama rad etildi.")
    text = raw_bytes.decode("utf-8", errors="strict")
    if _BLOCKED_CONTROL_RE.search(text):
        bad_cnt = len(_BLOCKED_CONTROL_RE.findall(text))
        if bad_cnt > max(4, int(len(text) * 0.002)):
            raise ValueError("Matnda ruxsat etilmagan boshqaruv belgilari ko'p.")
        text = _BLOCKED_CONTROL_RE.sub("", text)
    return text


def _strip_code_spans_for_safety_scan(text: str) -> str:
    """Faol HTML/URI xavf tekshiruvi uchun fenced kod bloklari va inline kodlarni ajratadi."""
    stripped = re.sub(r"```[\s\S]*?```", " ", text)
    stripped = re.sub(r"`[^`\n]+`", " ", stripped)
    return stripped


def _clean_wikipedia_plaintext(raw_text: str, *, max_chars: int = MAX_ARTICLE_CHARS) -> str:
    txt = _INVISIBLE_BIDI_RE.sub("", (raw_text or "").replace("\r\n", "\n").replace("\r", "\n")).strip()
    if not txt:
        return ""

    txt = re.sub(r"\[\d{1,4}\]", "", txt)
    txt = re.sub(
        r"\[(?:manba\s+ko[ʻ'‘’]?rsatilmagan|aniqlashtirish\s+kerak|citation\s+needed)\]",
        "",
        txt,
        flags=re.IGNORECASE,
    )

    lines = txt.split("\n")
    kept_lines: List[str] = []
    for ln in lines:
        s = ln.strip()
        m_sec = re.match(r"^={2,4}\s*([^=]+?)\s*={2,4}$", s)
        if m_sec:
            heading_norm = re.sub(r"\s+", " ", m_sec.group(1).strip().lower())
            if heading_norm in _WIKI_TRAILING_STOP_SECTIONS:
                break
            kept_lines.append(f"## {m_sec.group(1).strip()}")
            continue
        kept_lines.append(ln.rstrip())

    out = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    if len(out) > max_chars:
        cut = out[:max_chars]
        last_para = cut.rfind("\n\n")
        if last_para > int(max_chars * 0.55):
            out = cut[:last_para].strip()
        else:
            last_dot = cut.rfind(". ")
            out = (cut[: last_dot + 1] if last_dot > int(max_chars * 0.55) else cut).strip()
    return out


def _clean_markdown_doc(raw_text: str, *, max_chars: int = MAX_ARTICLE_CHARS) -> str:
    txt = _INVISIBLE_BIDI_RE.sub("", (raw_text or "").replace("\r\n", "\n").replace("\r", "\n"))
    txt = re.sub(r"^---\s*\n[\s\S]*?\n---\s*\n", "", txt, count=1)
    txt = re.sub(r"<!--[\s\S]*?-->", " ", txt)
    txt = re.sub(r"\{\*[^*]{1,240}\*\}", "", txt)
    txt = re.sub(
        r"\{\{\s*(?:jsxref|domxref|httpheader|httpstatus|cssxref)\(([^)]+)\)\s*\}\}",
        lambda m: m.group(1).strip("\"' "),
        txt,
        flags=re.IGNORECASE,
    )
    txt = re.sub(r"\{\{[^}]{1,200}\}\}", "", txt)
    txt = re.sub(r"<Sandpack>[\s\S]*?</Sandpack>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(
        r"</?(?:Intro|Pitfall|Note|DeepDive|Challenges|Solution|LearnMore|Wip|Deprecated|Legacy|CodeStep|Recipes|YouWillLearn|InlineToc|details|summary)\b[^>]*>",
        "",
        txt,
        flags=re.IGNORECASE,
    )
    txt = re.sub(r"\s*\{\s*#[a-zA-Z0-9_-]+\s*\}\s*$", "", txt, flags=re.MULTILINE)
    txt = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", txt)
    txt = re.sub(r"\[([^\]]{1,120})\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()

    if len(txt) > max_chars:
        cut = txt[:max_chars]
        last_para = cut.rfind("\n\n")
        if last_para > int(max_chars * 0.55):
            txt = cut[:last_para].strip()
        else:
            txt = cut.strip()
    return txt


def _clean_rst_doc(raw_text: str, *, max_chars: int = MAX_ARTICLE_CHARS) -> str:
    txt = _INVISIBLE_BIDI_RE.sub("", (raw_text or "").replace("\r\n", "\n").replace("\r", "\n"))
    out_lines: List[str] = []
    for ln in txt.split("\n"):
        s = ln.strip()
        if s and len(s) >= 3 and len(set(s)) == 1 and s[0] in "=-~^`*+#.":
            continue
        if s.startswith(".. ") and "::" in s:
            directive = s[3:].split("::", 1)[0].strip().lower()
            if directive in {"module", "currentmodule", "toctree", "index", "highlight", "testsetup", "testcleanup"}:
                continue
            if directive in {"code-block", "code"}:
                lang = s.split("::", 1)[1].strip() or "python"
                out_lines.append(f"```{lang}")
                continue
        ln_clean = re.sub(r":[a-zA-Z0-9_-]+:`~?([^`<]+?)(?:\s*<[^>]+>)?`", r"`\1`", ln)
        ln_clean = ln_clean.replace("``", "`")
        out_lines.append(ln_clean.rstrip())

    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars]
        last_para = cut.rfind("\n\n")
        cleaned = (cut[:last_para] if last_para > int(max_chars * 0.55) else cut).strip()
    return cleaned


def _extract_prose_and_code(section_body: str) -> Tuple[str, str, str]:
    """
    Bo'lim ichidagi fenced kod bloklaridan eng asosiy kod namunasini `code_sample` ga ajratadi
    va matn qismini `<tag>` shovqinidan tozalaydi (`import_rag_corpus` html_noise bermasligi uchun).
    """
    code_sample = ""
    code_lang = "text"

    def _capture_code(match: re.Match[str]) -> str:
        nonlocal code_sample, code_lang
        lang = (match.group(1) or "").strip().lower() or "text"
        body = (match.group(2) or "").strip()
        if not code_sample and len(body) >= 16:
            code_sample = body[:1100].strip()
            code_lang = lang[:24] or "text"
        return "\n"

    prose = re.sub(r"```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```", _capture_code, section_body)
    # Inline backtickdagi <T> yoki <button> yozuvlarini backticksiz <tag> shovqinidan xavfsiz ajratamiz
    prose = re.sub(r"`([^`\n]*[<>][^`\n]*)`", lambda m: m.group(1).replace("<", "").replace(">", ""), prose)
    # Qolgan tasodifiy angle-bracket generiklar/teglarni (masalan TypeScript `Array<T>`) o'qiladigan matnga aylantiramiz
    prose = re.sub(r"<([a-zA-Z!/][^>\n]{0,60})>", r" \1 ", prose)
    prose = re.sub(r"[ \t]+", " ", prose)
    prose = re.sub(r"\n{3,}", "\n\n", prose).strip()
    return prose, code_sample, code_lang


def sanitize_and_validate_payload(
    raw_text: str,
    *,
    fmt: str = "markdown",
    max_chars: int = MAX_ARTICLE_CHARS,
) -> Tuple[str, str]:
    """
    Yuklangan xom matnni xavfsizlik va shovqin mezonlaridan o'tkazadi.
    Qaytaradi: `(toza_matn, rad_etish_sababi)`. `rad_etish_sababi == ""` bo'lsa xavfsiz.
    """
    text = str(raw_text or "")
    if not text.strip():
        return "", "empty"
    if "\x00" in text:
        return "", "null_byte"

    for pat, reason in _GLOBAL_UNSAFE_PATTERNS:
        if pat.search(text):
            return "", reason

    prose_only = _strip_code_spans_for_safety_scan(text)
    for pat, reason in _PROSE_UNSAFE_PATTERNS:
        if pat.search(prose_only):
            return "", reason

    if fmt == "wikipedia_plain":
        cleaned = _clean_wikipedia_plaintext(text, max_chars=max_chars)
    elif fmt == "rst":
        cleaned = _clean_rst_doc(text, max_chars=max_chars)
    else:
        cleaned = _clean_markdown_doc(text, max_chars=max_chars)

    if not cleaned:
        return "", "empty_after_clean"

    prose_check, _, _ = _extract_prose_and_code(cleaned)
    noisy, noise_reason = is_noisy_rag_text(prose_check or cleaned, min_chars=140)
    if noisy:
        return "", f"noisy:{noise_reason}"

    return cleaned, ""


def _split_markdown_sections(title: str, body: str) -> List[Dict[str, str]]:
    """Matnni `## Bo'lim` bo'yicha toza `text` + `code_sample` yozuvlariga ajratadi."""
    raw_sections: List[Tuple[str, str]] = []
    cur_sec = "Umumiy ma'lumot"
    buf: List[str] = []
    in_code = False

    for ln in body.split("\n"):
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
            buf.append(ln)
            continue
        if not in_code and re.match(r"^#{1,3}\s+\S+", s):
            heading = re.sub(r"^#{1,3}\s+", "", s).strip()[:120]
            prev = "\n".join(buf).strip()
            if prev and len(prev) >= 140:
                raw_sections.append((cur_sec, prev))
                buf = []
            if heading.lower() != title.lower():
                cur_sec = heading
            continue
        buf.append(ln)

    tail = "\n".join(buf).strip()
    if tail and len(tail) >= 140:
        raw_sections.append((cur_sec, tail))
    elif not raw_sections and body.strip():
        raw_sections.append((cur_sec, body.strip()))

    out: List[Dict[str, str]] = []
    for sec_name, sec_body in raw_sections:
        prose, code_sample, code_lang = _extract_prose_and_code(sec_body)
        noisy, _ = is_noisy_rag_text(prose, min_chars=120)
        if noisy:
            continue
        out.append({
            "section": sec_name,
            "text": prose,
            "code_sample": code_sample,
            "code_lang": code_lang,
        })
    return out


def fetch_uz_wiki_article(topic_slug: str) -> Optional[Dict[str, str]]:
    """O'zbek Vikipediyasidan bitta maqolani rasmiy `explaintext=1` API orqali xavfsiz oladi."""
    query = urllib.parse.urlencode({
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "exsectionformat": "plain",
        "redirects": "1",
        "titles": topic_slug.replace("_", " "),
        "format": "json",
    })
    url = f"https://uz.wikipedia.org/w/api.php?{query}"
    payload_text = fetch_trusted_text(url)
    data = json.loads(payload_text)
    pages = (data.get("query") or {}).get("pages") or {}
    for pid_str, page in pages.items():
        try:
            pid = int(pid_str)
        except (TypeError, ValueError):
            pid = -1
        if pid <= 0 or not isinstance(page, dict):
            continue
        title = str(page.get("title") or topic_slug).strip()
        extract = str(page.get("extract") or "").strip()
        if not title or "(maʼnolari)" in title.lower() or "(ma'nolari)" in title.lower():
            return None
        return {"title": title, "extract": extract, "bytes": str(len(payload_text.encode("utf-8")))}
    return None


def sync_trusted_rag_sources(
    *,
    db_path: str = RAG_DB_PATH,
    include_wiki: bool = True,
    include_tech: bool = True,
    max_wiki_articles: Optional[int] = None,
    max_tech_docs: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Ishonchli HTTPS manbalardan maqola va rasmiy hujjatlarni xavfsiz yuklab,
    vaqtinchalik JSONL oqimida `import_rag_corpus` orqali `db_path` ga yozadi.
    """
    t0 = time.perf_counter()
    abs_db = os.path.abspath(db_path)
    total_downloaded_bytes = 0
    fetched_articles = 0
    rejected_items: List[Dict[str, str]] = []
    failed_items: List[Dict[str, str]] = []
    records_written = 0

    wiki_list = list(TRUSTED_UZ_WIKI_TOPICS[:max_wiki_articles] if max_wiki_articles is not None else TRUSTED_UZ_WIKI_TOPICS)
    tech_list = list(TRUSTED_TECH_DOC_SOURCES[:max_tech_docs] if max_tech_docs is not None else TRUSTED_TECH_DOC_SOURCES)

    with tempfile.TemporaryDirectory(prefix="trusted_rag_sync_") as tmp_dir:
        jsonl_path = os.path.join(tmp_dir, "trusted_corpus.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as out_f:
            if include_wiki:
                for idx, (topic_slug, category, kw) in enumerate(wiki_list):
                    if total_downloaded_bytes >= MAX_TOTAL_BYTES:
                        break
                    if idx > 0 and WIKI_POLITE_DELAY_SEC > 0:
                        time.sleep(WIKI_POLITE_DELAY_SEC)
                    try:
                        art = fetch_uz_wiki_article(topic_slug)
                        if not art:
                            failed_items.append({"item": topic_slug, "reason": "not_found_or_disambig"})
                            continue
                        total_downloaded_bytes += int(art.get("bytes") or 0)
                        cleaned, rej = sanitize_and_validate_payload(art["extract"], fmt="wikipedia_plain")
                        if rej:
                            rejected_items.append({"item": art["title"], "reason": rej})
                            continue
                        sections = _split_markdown_sections(art["title"], cleaned)
                        if not sections:
                            rejected_items.append({"item": art["title"], "reason": "no_valid_sections"})
                            continue
                        fetched_articles += 1
                        for sec in sections:
                            rec = {
                                "title": art["title"],
                                "section": sec["section"],
                                "category": category,
                                "domain": "facts_uz",
                                "source": "O'zbekcha Vikipediya (Tasdiqlangan HTTPS)",
                                "keywords": kw,
                                "text": sec["text"],
                                "code_sample": sec["code_sample"],
                                "code_lang": sec["code_lang"],
                            }
                            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            records_written += 1
                    except Exception as exc:
                        failed_items.append({"item": topic_slug, "reason": str(exc)[:140]})

            if include_tech:
                for doc in tech_list:
                    if total_downloaded_bytes >= MAX_TOTAL_BYTES:
                        break
                    try:
                        raw_txt = fetch_trusted_text(doc.url)
                        total_downloaded_bytes += len(raw_txt.encode("utf-8"))
                        cleaned, rej = sanitize_and_validate_payload(raw_txt, fmt=doc.fmt)
                        if rej:
                            rejected_items.append({"item": doc.title, "reason": rej})
                            continue
                        sections = _split_markdown_sections(doc.title, cleaned)
                        if not sections:
                            rejected_items.append({"item": doc.title, "reason": "no_valid_sections"})
                            continue
                        fetched_articles += 1
                        for sec in sections:
                            rec = {
                                "title": doc.title,
                                "section": sec["section"],
                                "category": doc.category,
                                "domain": doc.domain,
                                "source": doc.source_name,
                                "keywords": doc.keywords,
                                "text": sec["text"],
                                "code_sample": sec["code_sample"],
                                "code_lang": sec["code_lang"],
                            }
                            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            records_written += 1
                    except Exception as exc:
                        failed_items.append({"item": doc.title, "reason": str(exc)[:140]})

        if verbose:
            print(
                f"[TrustedRAG] Yuklandi: {fetched_articles} ta maqola, "
                f"{records_written} ta bo'lim ({round(total_downloaded_bytes / (1024 * 1024), 2)} MB xom oqim). "
                f"Rad etildi: {len(rejected_items)}, xato: {len(failed_items)}."
            )

        import_stats: Dict[str, Any] = {}
        if records_written > 0:
            import_stats = import_rag_corpus(
                input_path=jsonl_path,
                db_path=abs_db,
                min_chars=120,
                chunk_size=800,
                overlap=100,
                batch_size=500,
                seed_curated=True,
            )
            conn = sqlite3.connect(abs_db, timeout=30.0)
            try:
                conn.execute("PRAGMA busy_timeout=30000;")
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                conn.execute("PRAGMA optimize;")
            finally:
                conn.close()
            _invalidate_initialized_db_cache(abs_db)

    final_size = os.path.getsize(abs_db) if os.path.exists(abs_db) else 0
    return {
        "ok": True,
        "db_path": abs_db,
        "db_size_bytes": final_size,
        "db_size_mb": round(final_size / (1024 * 1024), 2),
        "downloaded_bytes": total_downloaded_bytes,
        "downloaded_mb": round(total_downloaded_bytes / (1024 * 1024), 2),
        "fetched_articles": fetched_articles,
        "section_records_queued": records_written,
        "rejected_count": len(rejected_items),
        "rejected_items": rejected_items[:20],
        "failed_count": len(failed_items),
        "failed_items": failed_items[:20],
        "import_stats": import_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ishonchli HTTPS manbalardan xavfsiz RAG bilimini offline_rag.db ga yuklash."
    )
    parser.add_argument("--db", default=RAG_DB_PATH, help="SQLite RAG baza yo'li")
    parser.add_argument("--no-wiki", action="store_true", help="O'zbekcha Vikipediya maqolalarini o'tkazib yuborish")
    parser.add_argument("--no-tech", action="store_true", help="Rasmiy texnik hujjatlarni o'tkazib yuborish")
    parser.add_argument("--max-wiki", type=int, default=None, help="Maksimal Wiki maqolalar soni")
    parser.add_argument("--max-tech", type=int, default=None, help="Maksimal texnik hujjatlar soni")
    args = parser.parse_args(argv)

    result = sync_trusted_rag_sources(
        db_path=args.db,
        include_wiki=not args.no_wiki,
        include_tech=not args.no_tech,
        max_wiki_articles=args.max_wiki,
        max_tech_docs=args.max_tech,
        verbose=True,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
