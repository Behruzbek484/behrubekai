"""
Murod Studio — Texnik RAG (`tech_docs` + `tech_docs_fts`) Boshlang'ich Bilim Paketi.

Arxitektura:
- `offline_rag.db` ichida `uzvikipediya` (`rag_documents`/`rag_fts`) dan to'liq ajratilgan
  `tech_docs` va `tech_docs_fts` jadvallarini yuqori sifatli, ixcham texnik bilimlar bilan to'ldiradi.
- Har bir karta 4B lokal model kontekstini to'ldirmasligi uchun ~450–700 belgi oralig'ida
  (Top-2 karta <= 1400 belgi) va aniq amaliy qoidalar / "Zaif misol + Xavfsiz yechim" formatida tuzilgan.
- Kategoriyalar: `backend`, `frontend`, `security`, `devops`.
- Mustaqil ham ishga tushirilishi mumkin: `python3 backend/seed_tech_rag.py`
"""

from __future__ import annotations

from typing import Dict, List, Tuple

TECH_RAG_CATEGORIES: Tuple[str, ...] = ("backend", "frontend", "security", "devops")

# Format: (doc_key, category, title, tags, content, source)
TECH_RAG_SEED_DOCS: List[Tuple[str, str, str, str, str, str]] = [
    # =========================================================================
    # 1. BACKEND (FastAPI, Python, Pydantic, SQLite/SQL, JWT, CORS, REST, Async)
    # =========================================================================
    (
        "TECH-BE-01",
        "backend",
        "FastAPI va Python Arxitektura Qoidalari",
        "fastapi python backend api route depends dependency injection lifespan response_model status code",
        (
            "FastAPI best practices:\n"
            "1) Bloklovchi I/O (SQLite, sinxron DB, disk) ni `async def` ichida emas, oddiy `def` endpointda "
            "yoki `await asyncio.to_thread(...)` orqali bajaring — aks holda event loop muzlab qoladi.\n"
            "2) `Depends()` bilan DB sessiya va autentifikatsiyani ajrating, `response_model` orqali faqat ruxsat "
            "etilgan maydonlarni qaytaring (parol/hash hech qachon chiqmasin).\n"
            "3) Resurs ishga tushirish/yopish uchun `@asynccontextmanager async def lifespan(app)` ishlating.\n"
            "4) Mos HTTP kodlar qaytaring: 200 OK, 201 Created, 204 No Content, 400/422 Validatsiya, 401/403 Ruxsat, 404 Topilmadi."
        ),
        "FastAPI Official Docs",
    ),
    (
        "TECH-BE-02",
        "backend",
        "Pydantic v2 Validatsiya va Sxemalar",
        "pydantic v2 basemodel field validator schema validation model_dump extra forbid fastapi input",
        (
            "Pydantic v2 kiruvchi so'rovlarni qat'iy tekshirish uchun ishlatiladi:\n"
            "```python\n"
            "from pydantic import BaseModel, ConfigDict, Field, field_validator\n\n"
            "class UserCreate(BaseModel):\n"
            "    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)\n"
            "    email: str = Field(min_length=5, max_length=120)\n"
            "    age: int = Field(ge=13, le=120)\n"
            "    @field_validator('email')\n"
            "    @classmethod\n"
            "    def check_email(cls, v: str) -> str:\n"
            "        if '@' not in v: raise ValueError('Noto`g`ri email')\n"
            "        return v.lower()\n"
            "```\n"
            "`extra='forbid'` mass-assignment (masalan `is_admin=True`) hujumlarini bloklaydi."
        ),
        "Pydantic v2 Docs",
    ),
    (
        "TECH-BE-03",
        "backend",
        "SQLite va SQL Parametrlangan So'rovlar (WAL + FTS5)",
        "sqlite sql parameterized query wal busy_timeout transaction fts5 index database baza parametrlangan",
        (
            "SQLite/SQL ishlab chiqarish sozlamalari:\n"
            "1) Ulanishda avval `PRAGMA busy_timeout=15000;`, so'ng `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;`, "
            "`PRAGMA foreign_keys=ON;` o'rnating — o'qish va yozish bir-birini bloklamaydi.\n"
            "2) Barcha foydalanuvchi qiymatlarini faqat parametrlangan so'rov (`?` yoki `:name`) orqali uzating:\n"
            "```python\n"
            "cur.execute('SELECT id, name FROM users WHERE email = ? AND active = ?', (email, 1))\n"
            "```\n"
            "3) Ko'p bosqichli yozuvda `BEGIN IMMEDIATE` + `commit()`/`rollback()` ishlating; matn qidiruvda `FTS5` + `bm25()` eng tezkor (<5ms)."
        ),
        "SQLite Official Docs",
    ),
    (
        "TECH-BE-04",
        "backend",
        "JWT va Autentifikatsiya Arxitekturasi",
        "jwt auth authentication token access refresh httponly cookie hs256 rs256 bearer oauth login",
        (
            "Xavfsiz JWT autentifikatsiya qoidalari:\n"
            "1) Qisqa muddatli Access Token (15 daqiqa) + `HttpOnly; Secure; SameSite=Lax` cookie'da Refresh Token (7–14 kun) ishlating; "
            "Refresh Tokenni DB da hash qilib saqlang va har yangilashda almashtiring (rotation).\n"
            "2) JWT ni tekshirishda algoritmni qat'iy ro'yxatdan o'tkazing (`algorithms=['HS256']`), `alg: none` ni qabul qilmang.\n"
            "3) Maxfiy kalitni (`JWT_SECRET`, >=32 bayt) faqat `os.environ` dan oling; payload ichiga parol yoki maxfiy ma'lumot yozmang."
        ),
        "RFC 8725 / FastAPI Security",
    ),
    (
        "TECH-BE-05",
        "backend",
        "CORS Sozlash Qoidalari (FastAPI / Express)",
        "cors cross origin allow_origins allow_credentials preflight middleware browser header",
        (
            "CORS xavfsiz konfiguratsiyasi:\n"
            "1) `allow_credentials=True` bo'lganda hech qachon `allow_origins=['*']` yozmang — faqat aniq domenlar ro'yxatini bering "
            "(masalan `['http://localhost:3000', 'https://app.example.uz']`).\n"
            "2) Foydalanuvchi yuborgan `Origin` sarlavhasini tekshirmasdan ko'r-ko'rona aks ettirmang (Origin reflection zaifligi).\n"
            "3) Faqat kerakli metodlar (`GET, POST, PUT, DELETE`) va sarlavhalarni (`Authorization, Content-Type`) ruxsat eting; "
            "`max_age=600` bilan preflight OPTIONS so'rovlarini keshlang."
        ),
        "MDN / FastAPI CORS Docs",
    ),
    (
        "TECH-BE-06",
        "backend",
        "Backend Xatolarni Boshqarish (Error Handling)",
        "error handling exception handler httpexception logging traceback json response fastapi python",
        (
            "Toza xato boshqaruvi qoidalari:\n"
            "1) Kutilgan biznes xatolarida aniq `HTTPException(status_code=404, detail='Topilmadi')` qaytaring.\n"
            "2) Kutilmagan `Exception` larni global handlerda ushlab, to'liq traceback'ni faqat server logiga yozing — "
            "mijozga hech qachon ichki SQL matni, fayl yo'li yoki stack trace qaytarmang.\n"
            "3) Yagona JSON format ishlating: `{\"ok\": false, \"error\": {\"code\": \"NOT_FOUND\", \"message\": \"...\"}}`.\n"
            "4) Bo'sh `except: pass` yozmang; resurslarni `with` / `try...finally` da albatta yoping."
        ),
        "FastAPI / Python Best Practices",
    ),
    (
        "TECH-BE-07",
        "backend",
        "Python Async va Sync Konkurentlik",
        "async sync await asyncio event loop thread to_thread blocking lock concurrency performance",
        (
            "Python `async` vs `sync` tanlash qoidasi:\n"
            "1) `async def` ichida `time.sleep()`, `requests.get()` yoki og'ir CPU siklini chaqirmang — ular barcha parallel "
            "so'rovlarni to'xtatib qo'yadi. O'rniga `await asyncio.sleep()`, `httpx.AsyncClient` yoki `await asyncio.to_thread(fn)` ishlating.\n"
            "2) Tashqi HTTP so'rovlarga har doim qat'iy `timeout` bering va `asyncio.Semaphore` bilan parallel oqimlarni cheklang.\n"
            "3) `threading.Lock` ni `await` ustida ushlab turmang (deadlock); async kodda `asyncio.Lock` ishlating."
        ),
        "Python asyncio Docs",
    ),
    (
        "TECH-BE-08",
        "backend",
        "REST API Dizayn Standartlari",
        "rest api design endpoint pagination cursor idempotent http methods versioning json",
        (
            "Professional REST API dizayni:\n"
            "1) URL da fe'l emas, ko'plik ot ishlating: `GET /api/v1/projects`, `POST /api/v1/projects`, `DELETE /api/v1/projects/{id}`.\n"
            "2) `GET`, `PUT`, `DELETE` idempotent bo'lishi shart (`GET` hech qachon ma'lumotni o'zgartirmaydi).\n"
            "3) Ro'yxat endpointlarida doim sahifalash (`limit <= 100`, `offset` yoki `cursor`) va qat'iy saralash whitelistini qo'ying.\n"
            "4) Mos kodlar: 201 (yangi resurs), 400 (noto'g'ri so'rov), 401 (login yo'q), 403 (huquq yo'q), 409 (konflikt), 429 (limit oshdi)."
        ),
        "REST API Guidelines",
    ),
    # =========================================================================
    # 2. SECURITY (OWASP Top 10: Zaif misol + Xavfsiz yechim, Auth, Hashing, Headers)
    # =========================================================================
    (
        "TECH-SEC-01",
        "security",
        "OWASP A03: SQL Injection (SQLi) — Zaif Misol va Yechim",
        "owasp sqli sql injection inyeksiya database parameterized query audit security zaiflik",
        (
            "SQL Injection — foydalanuvchi matni SQL so'rovga to'g'ridan-to'g'ri qo'shilganda bazani egallash hujumi.\n"
            "Zaif misol:\n"
            "```python\n"
            "cur.execute(f\"SELECT * FROM users WHERE username = '{user}'\")  # XAVFLI: ' OR '1'='1\n"
            "```\n"
            "Xavfsiz yechim (parametrlangan so'rov + ustun nomi uchun qat'iy whitelist):\n"
            "```python\n"
            "cur.execute(\"SELECT id, username FROM users WHERE username = ?\", (user,))\n"
            "sort_col = req_sort if req_sort in {'created_at', 'title'} else 'created_at'\n"
            "```"
        ),
        "OWASP Top 10 / Cheat Sheet",
    ),
    (
        "TECH-SEC-02",
        "security",
        "OWASP A03: Cross-Site Scripting (XSS) — Zaif Misol va Yechim",
        "owasp xss cross site scripting innerhtml textcontent sanitize csp escape audit security zaiflik",
        (
            "XSS — zararli JavaScript foydalanuvchi brauzerida ishga tushib cookie/sessiyani o'g'irlashi.\n"
            "Zaif misol:\n"
            "```js\n"
            "box.innerHTML = `<p>${userComment}</p>`; // <img src=x onerror=alert(1)>\n"
            "```\n"
            "Xavfsiz yechim:\n"
            "```js\n"
            "const p = document.createElement('p');\n"
            "p.textContent = userComment; // HTML teg sifatida emas, oddiy matn sifatida chiqadi\n"
            "box.appendChild(p);\n"
            "```\n"
            "Serverda `html.escape()`, havolalarda faqat `http:`/`https:` protokol tekshiruvi va qat'iy `Content-Security-Policy` qo'ying."
        ),
        "OWASP XSS Prevention",
    ),
    (
        "TECH-SEC-03",
        "security",
        "OWASP A01: CSRF Himoyasi — Zaif Misol va Yechim",
        "owasp csrf xsrf cross site request forgery samesite origin token cookie audit security zaiflik",
        (
            "CSRF — begona sayt foydalanuvchi brauzeridagi cookie orqali nomidan o'zgartiruvchi so'rov yuborishi.\n"
            "Zaif misol:\n"
            "```python\n"
            "@app.get('/api/delete-account')  # GET bilan holat o'zgartirish va Origin/CSRF tekshirmaslik\n"
            "def delete_acc(user=Depends(get_cookie_user)): ...\n"
            "```\n"
            "Xavfsiz yechim:\n"
            "1) O'zgartiruvchi amallar faqat `POST`/`PUT`/`DELETE` da bo'lsin.\n"
            "2) Cookie'ga `SameSite=Lax` (yoki `Strict`), `HttpOnly`, `Secure` qo'ying.\n"
            "3) Serverda `Origin`/`Host` mosligini hamda `X-CSRF-Token` ni `hmac.compare_digest` bilan tekshiring."
        ),
        "OWASP CSRF Prevention",
    ),
    (
        "TECH-SEC-04",
        "security",
        "OWASP A01: Path Traversal — Zaif Misol va Yechim",
        "owasp path traversal directory traversal file upload realpath commonpath sandbox audit security zaiflik",
        (
            "Path Traversal — `../../etc/passwd` orqali ruxsat etilgan papkadan tashqari fayllarni o'qish/yozish.\n"
            "Zaif misol:\n"
            "```python\n"
            "full_path = os.path.join(UPLOAD_DIR, filename)  # filename='../../.env' -> sizib chiqish!\n"
            "return open(full_path).read()\n"
            "```\n"
            "Xavfsiz yechim:\n"
            "```python\n"
            "base = os.path.realpath(UPLOAD_DIR)\n"
            "target = os.path.realpath(os.path.join(base, filename))\n"
            "if os.path.commonpath([base, target]) != base:\n"
            "    raise HTTPException(status_code=403, detail='Ruxsat etilmagan fayl yo`li')\n"
            "```"
        ),
        "OWASP Path Traversal",
    ),
    (
        "TECH-SEC-05",
        "security",
        "OWASP A10: SSRF Himoyasi — Zaif Misol va Yechim",
        "owasp ssrf server side request forgery url allowlist ipaddress metadata 169.254.169.254 audit security zaiflik",
        (
            "SSRF — foydalanuvchi bergan URL orqali serverni ichki tarmoq (`127.0.0.1`, `169.254.169.254`) ga so'rov yuborishga majburlash.\n"
            "Zaif misol:\n"
            "```python\n"
            "resp = requests.get(req.url)  # XAVFLI: http://169.254.169.254/latest/meta-data/\n"
            "```\n"
            "Xavfsiz yechim:\n"
            "1) Faqat `https` sxemasi va qat'iy domen allowlistini tekshiring.\n"
            "2) DNS orqali IP manzilni yechib, `ipaddress.ip_address(ip)` bilan `is_private`, `is_loopback`, `is_link_local`, "
            "`is_reserved` manzillarni bloklang; redirectlarni qayta tekshiring va qisqa timeout qo'ying."
        ),
        "OWASP SSRF Prevention",
    ),
    (
        "TECH-SEC-06",
        "security",
        "OWASP A01/A07: Broken Auth va IDOR/BOLA — Zaif Misol va Yechim",
        "owasp broken auth idor bola access control rbac ownership authorization session audit security zaiflik",
        (
            "Broken Auth / IDOR — tizimga kirgan foydalanuvchi ID ni almashtirib boshqa odam ma'lumotini ko'rishi yoki tahrirlashi.\n"
            "Zaif misol:\n"
            "```python\n"
            "@app.get('/api/orders/{order_id}')\n"
            "def get_order(order_id: int): return db.fetch_one('SELECT * FROM orders WHERE id = ?', (order_id,))\n"
            "```\n"
            "Xavfsiz yechim (server tomonida egalik va rol tekshiruvi):\n"
            "```python\n"
            "@app.get('/api/orders/{order_id}')\n"
            "def get_order(order_id: int, user=Depends(require_auth)):\n"
            "    row = db.fetch_one('SELECT * FROM orders WHERE id = ? AND owner_id = ?', (order_id, user.id))\n"
            "    if not row: raise HTTPException(status_code=404)\n"
            "    return row\n"
            "```"
        ),
        "OWASP Access Control",
    ),
    (
        "TECH-SEC-07",
        "security",
        "OWASP A02/A05: Secret Leaks (Maxfiy Kalitlar Himoyasi)",
        "owasp secret leak api key hardcoded credentials env gitignore proxy audit security zaiflik",
        (
            "Secret Leak — API kalit, DB paroli yoki JWT kalitining kod, frontend bundle yoki loglarda qolib ketishi.\n"
            "Zaif misol:\n"
            "```python\n"
            "API_KEY = 'sk-live-123456789'  # Git tarixida va frontendda ochiq qoladi!\n"
            "print(f'Auth header: {req.headers}')\n"
            "```\n"
            "Xavfsiz yechim:\n"
            "1) Barcha maxfiy kalitlarni faqat serverda `os.environ['API_KEY']` orqali o'qing; `.env` ni `.gitignore` ga qo'shing, "
            "repoda faqat bo'sh `.env.example` saqlang.\n"
            "2) Frontenddan tashqi API ga to'g'ridan-to'g'ri kalit yubormang — `/api/*` backend proxy ishlating va loglarda tokenlarni yashiring."
        ),
        "OWASP Secrets Management",
    ),
    (
        "TECH-SEC-08",
        "security",
        "Parol Xeshlash (Argon2id / bcrypt / PBKDF2)",
        "password hashing parol xeshlash argon2 bcrypt pbkdf2 salt hmac compare_digest security auth",
        (
            "Parollarni saqlash qoidasi:\n"
            "Zaif misol:\n"
            "```python\n"
            "pw_hash = hashlib.sha256(password.encode()).hexdigest()  # Tez hash + salt yo'q -> GPU brute-force!\n"
            "```\n"
            "Xavfsiz yechim:\n"
            "1) `Argon2id` (eng tavsiya etilgan) yoki `bcrypt` (cost>=12) ishlating; stdlib zarur bo'lsa per-user 16 bayt `os.urandom(16)` salt "
            "bilan `hashlib.pbkdf2_hmac('sha256', pw.encode(), salt, 600_000)`.\n"
            "2) Tekshirishda timing hujumiga qarshi faqat `hmac.compare_digest(a, b)` ishlating."
        ),
        "OWASP Password Storage",
    ),
    (
        "TECH-SEC-09",
        "security",
        "Rate Limiting va Brute-Force Himoyasi",
        "rate limit limiting brute force throttling 429 retry-after ddos login security",
        (
            "Rate Limiting — login, OTP va qimmat API endpointlarni brute-force va DoS dan himoyalash.\n"
            "Zaif misol:\n"
            "- `/api/login` da urinish cheklovi yo'q: hujumchi sekundiga minglab parol sinab ko'radi.\n"
            "Xavfsiz yechim:\n"
            "1) IP + account kaliti bo'yicha sliding-window yoki token-bucket cheklovi qo'ying (masalan login uchun daqiqasiga 5–10 urinish).\n"
            "2) Limit oshganda `429 Too Many Requests` va `Retry-After` sarlavhasini qaytaring; login xatosida foydalanuvchi bor-yo'qligini oshkor qilmang."
        ),
        "OWASP Authentication / API4",
    ),
    (
        "TECH-SEC-10",
        "security",
        "HTTP Security Headers (Xavfsizlik Sarlavhalari)",
        "http security headers csp content-security-policy hsts nosniff referrer-policy permissions-policy x-frame-options",
        (
            "Asosiy HTTP xavfsizlik sarlavhalari:\n"
            "Zaif misol: sarlavhalarsiz javob -> MIME sniffing, clickjacking va inline skript XSS xavfi.\n"
            "Xavfsiz yechim (har javobda qo'shing):\n"
            "- `X-Content-Type-Options: nosniff`\n"
            "- `Content-Security-Policy: default-src 'self'; script-src 'self'; object-src 'none'`\n"
            "- `Strict-Transport-Security: max-age=31536000; includeSubDomains` (HTTPS da)\n"
            "- `Referrer-Policy: no-referrer` (yoki `strict-origin-when-cross-origin`)\n"
            "- `Permissions-Policy: camera=(), microphone=(), geolocation=()`."
        ),
        "OWASP Secure Headers",
    ),
    # =========================================================================
    # 3. FRONTEND (Vanilla JS DOM, Fetch/SSE, Tailwind, XSS-Safe Rendering)
    # =========================================================================
    (
        "TECH-FE-01",
        "frontend",
        "Vanilla JS DOM Boshqaruvi va Event Delegation",
        "vanilla js javascript dom queryselector addeventlistener event delegation documentfragment frontend",
        (
            "Samarali Vanilla JS DOM qoidalari:\n"
            "1) Ko'p elementli ro'yxatlarda har bir tugmaga alohida listener qo'yish o'rniga ota-konteynerda Event Delegation ishlating:\n"
            "```js\n"
            "listEl.addEventListener('click', (e) => {\n"
            "  const btn = e.target.closest('button[data-action]');\n"
            "  if (!btn) return;\n"
            "  handleAction(btn.dataset.action, btn.dataset.id);\n"
            "});\n"
            "```\n"
            "2) Ko'p tugun qo'shishda reflow ni kamaytirish uchun `DocumentFragment` ishlating; JS yozishdan oldin HTML dagi aniq `id` larni tekshiring."
        ),
        "MDN DOM Guide",
    ),
    (
        "TECH-FE-02",
        "frontend",
        "Fetch API va SSE (Server-Sent Events) Streaming",
        "fetch api sse server-sent events streaming readablestream textdecoder abortcontroller frontend javascript",
        (
            "Fetch + SSE streaming best practices:\n"
            "1) `fetch()` faqat tarmoq uzilganda reject qiladi (404/500 da emas) — har doim `if (!res.ok) throw new Error(...)` tekshiring.\n"
            "2) Eski so'rovlarni bekor qilish uchun `AbortController` ishlating.\n"
            "3) POST SSE oqimini o'qishda `res.body.getReader()` + `TextDecoder('utf-8')` bilan qatorlarni buferda yig'ing (`buffer.split('\\n\\n')`), "
            "`data: ` prefiksini ajrating va yarim qolgan chunk'ni keyingi iteratsiyaga olib o'ting."
        ),
        "MDN Fetch & Streams API",
    ),
    (
        "TECH-FE-03",
        "frontend",
        "Tailwind CSS Layout va Responsive Dizayn",
        "tailwind css responsive grid flexbox layout dark mode utility frontend styling",
        (
            "Tailwind CSS samarali yondashuv:\n"
            "1) Mobile-first yozing: asosiy klasslar mobil uchun, so'ng `sm:`, `md:`, `lg:` qo'shing (masalan `grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6`).\n"
            "2) Scroll va toshib ketishni oldini olish uchun flex ichida `min-w-0` va `min-h-0` qo'ying; to'liq ekran qobig'ida `min-h-dvh` ishlating.\n"
            "3) Rang va kontrast tizimini bir xil saqlang (WCAG AA >= 4.5:1), bir xil elementlar uchun qayta ishlatiluvchi komponentlarga ajrating."
        ),
        "Tailwind CSS Official Docs",
    ),
    (
        "TECH-FE-04",
        "frontend",
        "Frontend XSS-Safe Rendering va Havola Tekshiruvi",
        "frontend xss safe rendering textcontent createelement url validation javascript sanitize dom",
        (
            "Frontendda XSS-xavfsiz render qilish:\n"
            "1) Foydalanuvchi yoki API dan kelgan matnni `innerHTML` / `outerHTML` / `insertAdjacentHTML` ga bermang — doimo `textContent` "
            "va `document.createElement` ishlating.\n"
            "2) Dinamik `<a href>` yoki `<img src>` qo'yishdan oldin protokolni tekshiring:\n"
            "```js\n"
            "function safeUrl(raw) {\n"
            "  try { const u = new URL(raw, location.origin); return ['http:', 'https:'].includes(u.protocol) ? u.href : '#'; }\n"
            "  catch { return '#'; }\n"
            "}\n"
            "```\n"
            "3) `javascript:` va `data:text/html` havolalarini qat'iy bloklang."
        ),
        "MDN / OWASP DOM XSS",
    ),
    (
        "TECH-FE-05",
        "frontend",
        "Frontend Holat Boshqaruvi va Race-Condition Himoyasi",
        "frontend state debounce throttle race condition request id localstorage ux javascript",
        (
            "Asinxron UI barqarorligi qoidalari:\n"
            "1) Qidiruv inputida ortiqcha API chaqiruvini oldini olish uchun 250–350ms `debounce` ishlating.\n"
            "2) Ketma-ket so'rovlarda eski javob yangisini bosib ketmasligi (race condition) uchun `AbortController` yoki ortib boruvchi "
            "`const reqId = ++latestReqId; if (reqId !== latestReqId) return;` tekshiruvini qo'ying.\n"
            "3) `localStorage` da maxfiy JWT/parol saqlamang; JSON o'qishni `try/catch` bilan himoyalang."
        ),
        "Frontend Engineering Patterns",
    ),
    # =========================================================================
    # 4. DEVOPS (Docker, Env/Process, Reverse Proxy & SSE Buffering)
    # =========================================================================
    (
        "TECH-DO-01",
        "devops",
        "Docker Konteyner Xavfsizligi va Multi-Stage Build",
        "devops docker dockerfile container non-root multi-stage dockerignore slim image",
        (
            "Docker ishlab chiqarish qoidalari:\n"
            "1) Multi-stage build ishlating: build asboblarini yakuniy runtime image'ga o'tkazmang; `python:3.12-slim` kabi aniq versiyali tag qo'ying (`latest` emas).\n"
            "2) Konteynerni `root` emas, alohida `USER appuser` ostida ishga tushiring.\n"
            "3) `.dockerignore` ga `.git`, `.env`, `node_modules`, `.venv`, `*.db` ni qo'shing — maxfiy fayllar image qatlamiga tushmasin."
        ),
        "Docker Best Practices",
    ),
    (
        "TECH-DO-02",
        "devops",
        "Reverse Proxy (Nginx/Caddy) va SSE Buffering Sozlash",
        "devops nginx caddy reverse proxy sse x-accel-buffering https tls header",
        (
            "Nginx / Reverse Proxy da API va SSE sozlash:\n"
            "1) SSE (`/api/chat/stream`) tokenlari kechikmasdan borishi uchun `proxy_buffering off;`, `proxy_cache off;`, "
            "`proxy_http_version 1.1;`, `proxy_set_header Connection '';` va backenddan `X-Accel-Buffering: no` bering.\n"
            "2) `client_max_body_size` bilan yuklash hajmini cheklang va `X-Forwarded-For` / `X-Forwarded-Proto` sarlavhalarini faqat ishonchli proxydan qabul qiling."
        ),
        "Nginx / DevOps Guide",
    ),
    (
        "TECH-DO-03",
        "devops",
        "12-Factor Konfiguratsiya va Graceful Shutdown",
        "devops env environment variables sigterm graceful shutdown healthcheck systemd logging",
        (
            "Servis barqarorligi qoidalari:\n"
            "1) Barcha muhit sozlamalarini (port, DB yo'li, timeout, secret) environment o'zgaruvchilardan oling.\n"
            "2) `SIGTERM`/`SIGINT` kelganda yangi so'rovlarni to'xtatib, faol so'rov va DB ulanishlarini xavfsiz yoping (graceful shutdown).\n"
            "3) Yengil `/health` endpointi va maxfiy ma'lumotlarsiz strukturali loglash ishlating."
        ),
        "12-Factor App / SRE",
    ),
    # =========================================================================
    # P1 KENGAYTIRILGAN TEXNIK BILIM KARTALARI (Backend, Frontend, Security, DevOps)
    # =========================================================================
    (
        "TECH-BE-09",
        "backend",
        "SQLite/SQL Indekslash, N+1 Muammosi va EXPLAIN QUERY PLAN",
        "sqlite sql index composite index n+1 join explain query plan performance optimization backend",
        (
            "SQL unumdorligi qoidalari:\n"
            "1) Sikl ichida `SELECT` chaqirmang (N+1 muammosi) — `JOIN` yoki `WHERE id IN (...)` ishlating.\n"
            "2) Ko'p filtrli so'rovlar uchun kompozit indeks yarating (tenglik ustuni oldin, diapazon keyin): "
            "`CREATE INDEX idx_orders_user_date ON orders(user_id, created_at DESC);`.\n"
            "3) Sekin so'rovni `EXPLAIN QUERY PLAN SELECT ...` bilan tekshiring (`SCAN` o'rniga `SEARCH USING INDEX` bo'lsin)."
        ),
        "SQLite Query Planner Guide",
    ),
    (
        "TECH-BE-10",
        "backend",
        "Python Testlash: unittest / pytest, Mock va Izolyatsiya",
        "python testing unittest pytest mock patch temporary directory fixture isolation backend",
        (
            "Ishonchli Python test qoidalari:\n"
            "1) Har bir test toza `tempfile.TemporaryDirectory()` va alohida `:memory:` yoki vaqtinchalik SQLite DB da ishlasin.\n"
            "2) Tashqi tarmoq/LLM chaqiruvlarini `unittest.mock.patch` yoki fake sinf bilan almashtiring (`setUp`/`tearDown` da asl qiymatni tiklang).\n"
            "3) Oddiy happy-path bilan cheklanmang: bo'sh kiritma, chegara qiymatlar (`0`, `-1`) va `assertRaises` xatolarini ham tekshiring."
        ),
        "Python unittest / pytest Docs",
    ),
    (
        "TECH-BE-11",
        "backend",
        "WebSocket Real-Time Arxitektura, Heartbeat va Backpressure",
        "websocket realtime fastapi ws heartbeat ping pong reconnect backpressure backend",
        (
            "Barqaror WebSocket xizmati:\n"
            "1) Har ulanishda `accept()` dan oldin token/sessiyani tekshiring (`close(code=1008)` ruxsatsizga).\n"
            "2) Uzilib qolgan mijozlarni aniqlash uchun davriy `ping/pong` heartbeat va `WebSocketDisconnect` bilan resurs tozalash qo'ying.\n"
            "3) Mijozda exponential backoff bilan qayta ulanish, serverda esa navbat (`asyncio.Queue(maxsize=...)`) bilan backpressure cheklovini saqlang."
        ),
        "FastAPI WebSockets / RFC 6455",
    ),
    (
        "TECH-BE-12",
        "backend",
        "Node.js ESM, Event Loop va Stream Pipeline",
        "node nodejs esm module event loop stream pipeline async backpressure backend javascript",
        (
            "Node.js backend amaliyoti:\n"
            "1) `package.json` da `\"type\": \"module\"` va aniq nisbiy import (`import { x } from './mod.js'`) ishlating.\n"
            "2) Event loopni og'ir sinxron `fs.readFileSync` yoki katta JSON parse bilan to'xtatmang — `fs/promises` va `stream/promises` (`await pipeline(...)`) ishlating.\n"
            "3) Barcha `uncaughtException`/`unhandledRejection` hodisalarini loglab, jarayonni toza yoping."
        ),
        "Node.js Official Docs",
    ),
    (
        "TECH-FE-06",
        "frontend",
        "TypeScript Type Narrowing, unknown va Generics",
        "typescript ts type narrowing unknown any generic interface union discriminated frontend",
        (
            "Xavfsiz TypeScript qoidalari:\n"
            "1) `any` o'rniga `unknown` ishlating va `typeof`, `in` yoki maxsus type guard (`x is User`) bilan toraytiring (narrowing).\n"
            "2) API holatlari uchun discriminated union yarating: `type State<T> = { status: 'loading' } | { status: 'ok'; data: T } | { status: 'err'; msg: string }`.\n"
            "3) `strict: true` va `noUncheckedIndexedAccess` bilan `undefined` xatolarini kompilyatsiyada tuting."
        ),
        "TypeScript Handbook",
    ),
    (
        "TECH-FE-07",
        "frontend",
        "React Hooks: useEffect, Stale Closure va Cleanup",
        "react hooks useeffect usestate stale closure cleanup dependency array abort frontend",
        (
            "React Hooks xavfsiz naqshlari:\n"
            "1) `useEffect` da ishlatilgan barcha state/propsni dependency arrayga kiriting; oldingi qiymatga tayanadigan yangilashda functional update `setCount(c => c + 1)` ishlating (stale closure chiqmaydi).\n"
            "2) Timer, listener va `fetch` uchun har doim cleanup qaytaring: `return () => controller.abort();`.\n"
            "3) Hisoblanadigan qiymatni alohida `useState` da dublikat saqlamang — bevosita renderda hisoblang."
        ),
        "React Official Docs",
    ),
    (
        "TECH-FE-08",
        "frontend",
        "Canvas 2D HiDPI (devicePixelRatio) va requestAnimationFrame",
        "canvas 2d hidpi devicepixelratio requestanimationframe delta time game animation frontend",
        (
            "Aniq va silliq Canvas 2D animatsiya:\n"
            "1) Retina ekranlarda xiralashmasligi uchun `dpr = window.devicePixelRatio || 1`, `canvas.width = w * dpr`, `canvas.height = h * dpr`, so'ng `ctx.setTransform(dpr, 0, 0, dpr, 0, 0)` qo'ying.\n"
            "2) O'yin fizikasi tezligi monitor Hz ga bog'lanmasligi uchun `requestAnimationFrame(ts)` da `dt = Math.min((ts - last) / 1000, 0.05)` ishlating.\n"
            "3) Har kadr boshida `ctx.clearRect(0, 0, w, h)` bajaring."
        ),
        "MDN Canvas & Game Loops",
    ),
    (
        "TECH-FE-09",
        "frontend",
        "ES Modules (ESM) va Skript Yuklash Tartibi",
        "es module esm import export defer script lifecycle domcontentloaded frontend javascript",
        (
            "Brauzerda modulli JavaScript qoidalari:\n"
            "1) Ko'p faylli brauzer ilovada `<script type=\"module\" src=\"./app.js\"></script>` ishlating — u avtomatik `defer` bo'ladi va izolyatsiyalangan scope beradi.\n"
            "2) `export`/`import` nomlari bir-biriga aniq mos bo'lsin; nisbiy yo'llarda `.js` kengaytmasini tushirib qoldirmang.\n"
            "3) Inline `onclick=\"fn()\"` ishlatsangiz, module funksiyasi global emas — `addEventListener` dan foydalaning."
        ),
        "MDN JavaScript Modules",
    ),
    (
        "TECH-FE-10",
        "frontend",
        "Accessibility (ARIA, Klaviatura Navigatsiya va WCAG)",
        "accessibility a11y aria tabindex keyboard wcag focus contrast frontend html",
        (
            "Amaliy Accessibility (a11y) qoidalari:\n"
            "1) Tugma uchun `div` emas, semantik `<button type=\"button\">` va `<a href>` ishlating (Enter/Space va Tab avtomatik ishlaydi).\n"
            "2) Faqat ikonkali tugmalarga `aria-label=\"...\"`, dinamik xabarlarga `aria-live=\"polite\"`, forma inputlariga `<label for=\"...\">` bog'lang.\n"
            "3) Modallar ochilganda fokusni ichkariga olib, `Escape` bilan yoping; `:focus-visible` konturini o'chirmang."
        ),
        "WAI-ARIA / WCAG 2.2",
    ),
    (
        "TECH-SEC-11",
        "security",
        "Xavfsiz Fayl Yuklash (MIME, Magic Bytes, Size Limit)",
        "file upload security mime magic bytes extension uuid size limit owasp zaiflik",
        (
            "Fayl yuklashda RCE va XSS ni bloklash qoidalari.\n"
            "Zaif misol:\n"
            "```python\n"
            "path = os.path.join('uploads', file.filename)  # Content-Type soxtalashtirilsa HTML/shell yuklanadi!\n"
            "```\n"
            "Xavfsiz yechim:\n"
            "1) Hajm limitini streamda tekshiring (masalan <= 5 MB) va nomni `uuid4().hex + safe_ext` qilib almashtiring.\n"
            "2) Faqat ruxsat etilgan kengaytma + magic bytes (`PNG`, `JPEG`, `PDF`) ni tekshiring.\n"
            "3) Yuklangan fayllarni `Content-Disposition: attachment` va `X-Content-Type-Options: nosniff` bilan uzating."
        ),
        "OWASP File Upload Cheat Sheet",
    ),
    (
        "TECH-SEC-12",
        "security",
        "Session va Token Revocation (jti, Rotation, Replay)",
        "token revocation session invalidate jti refresh rotation replay attack logout security zaiflik",
        (
            "Logout va token o'g'irlanganda sessiyani haqiqatan bekor qilish.\n"
            "Zaif misol:\n"
            "- Logout da faqat brauzerdagi cookie o'chiriladi; server JWT ni muddati tugaguncha qabul qilaveradi.\n"
            "Xavfsiz yechim:\n"
            "1) Har refresh/access tokenga unikal `jti` bering; logout yoki parol o'zgarganda DB/keshda `revoked_jti` ga qo'shing.\n"
            "2) Refresh token bir marta ishlatilgach darhol almashtirilsin (rotation); eski token qayta kelsa (replay) barcha oila sessiyasini bekor qiling."
        ),
        "OWASP Session Management",
    ),
    (
        "TECH-DO-04",
        "devops",
        "Structured Logging, Exponential Backoff va Health Probes",
        "devops structured logging json backoff jitter retry circuit breaker health probe readiness",
        (
            "Ishlab chiqarish kuzatuvi va chidamliligi:\n"
            "1) Loglarni JSON qator shaklida (`ts`, `level`, `request_id`, `latency_ms`) yozing; parol, JWT va API kalitlarni logga chiqarmang.\n"
            "2) Tashqi servis xatosida oddiy qayta urinish o'rniga `exponential backoff + jitter` (`min(cap, base * 2**n) + rand`) va qisqa timeout qo'ying.\n"
            "3) `/health/live` (jarayon tirik) va `/health/ready` (DB tayyor) endpointlarini ajrating."
        ),
        "SRE / Cloud Native Patterns",
    ),
    # =========================================================================
    # P2 CODER & FULL-STACK CHEAT-CARDS (Amaliy Dasturlash, Preview SPA, DB, Algo)
    # =========================================================================
    (
        "TECH-FE-11",
        "frontend",
        "Mustaqil Brauzer SPA va Preview (localStorage, /api siz)",
        "spa preview standalone html css js localstorage state persistence client-side offline app frontend",
        (
            "Brauzer Preview uchun mustaqil web-ilova qoidalari:\n"
            "1) Foydalanuvchi alohida backend server so'ramasa, `/api/...` ga `fetch()` qilmang — jonli previewda server yo'q va `Failed to fetch` xatosi chiqadi.\n"
            "2) Barcha ma'lumotni (`todos`, `notes`, `cart`, `settings`) `localStorage` + boshlang'ich demo seed bilan saqlang:\n"
            "```js\n"
            "function loadStore(key, fallback) {\n"
            "  try { return JSON.parse(localStorage.getItem(key) || 'null') ?? fallback; }\n"
            "  catch { return fallback; }\n"
            "}\n"
            "```\n"
            "3) Har o'zgarishda `localStorage.setItem` chaqirib, DOMni bir yagona `render()` funksiyadan yangilang."
        ),
        "Murod Studio Frontend Preview Guide",
    ),
    (
        "TECH-FE-12",
        "frontend",
        "CSS Grid, Flexbox va Gorizontal Toshish (Overflow) Himoyasi",
        "css grid flexbox overflow-x min-w-0 max-w-full clamp responsive mobile layout sidebar frontend",
        (
            "Layout buzilishi va gorizontal scrollni oldini olish:\n"
            "1) `*, *::before, *::after { box-sizing: border-box; }` va `img, svg, canvas, video { max-width: 100%; height: auto; }` qo'ying.\n"
            "2) Flex/Grid ichidagi torayishi kerak bo'lgan ustun va matn kartalariga `min-width: 0` (`min-w-0`) va `overflow-wrap: anywhere` bering.\n"
            "3) Moslashuvchan panjara uchun `grid-template-columns: repeat(auto-fit, minmax(min(260px, 100%), 1fr))` va fluid shrift uchun `clamp(1rem, 2.2vw, 1.5rem)` ishlating."
        ),
        "MDN CSS Grid & Flexbox",
    ),
    (
        "TECH-FE-13",
        "frontend",
        "React State Immutability, Key va Unumdorlik",
        "react usestate immutability map filter key usememo usecallback useref rerender performance frontend",
        (
            "React holat va render aniqligi:\n"
            "1) Massiv/obyektni joyida o'zgartirmang (`arr.push` emas, `setItems(prev => [...prev, item])`; o'chirishda `prev.filter(x => x.id !== id)`).\n"
            "2) Ro'yxatda tartib o'zgarsa `index` emas, barqaror `item.id` ni `key` qilib bering.\n"
            "3) `requestAnimationFrame`, timer ID yoki DOM o'lchamini `useRef` da saqlang; 60Hz animatsiyada har kadr `setState` chaqirmang."
        ),
        "React Official Docs",
    ),
    (
        "TECH-FE-14",
        "frontend",
        "HTML5 Formalar, Validatsiya va Boshqariluvchi Inputlar",
        "html form validation formdata preventdefault controlled input submit loading ux frontend",
        (
            "Ishonchli forma boshqaruvi:\n"
            "1) `form.addEventListener('submit', e => { e.preventDefault(); ... })` ishlating; tugmada `<button type=\"submit\">` va boshqa tugmalarda `type=\"button\"` yozing.\n"
            "2) Ma'lumotni `new FormData(form)` bilan o'qib, bo'sh satr (`trim()`), son (`Number.isFinite`) va diapazonni aniq tekshiring.\n"
            "3) Yuborish paytida tugmani `disabled` qiling, xato xabarini maydon yonida `role=\"alert\"` bilan ko'rsating."
        ),
        "MDN HTML Forms Guide",
    ),
    (
        "TECH-FE-15",
        "frontend",
        "SVG Grafiklar va Kutubxonasiz Data Visualization",
        "svg chart graph bar line viewbox data visualization dashboard tooltip responsive frontend",
        (
            "Tashqi kutubxonasiz toza SVG grafiklar:\n"
            "1) `<svg viewBox=\"0 0 600 240\" role=\"img\" aria-label=\"...\">` ishlating — istalgan ekranda tiniq masshtablanadi.\n"
            "2) Koordinatalarni `scaleX`/`scaleY` yordamchi funksiyasi bilan hisoblang; nolga bo'linmasligi uchun `maxVal = Math.max(1, ...vals)` oling.\n"
            "3) Dinamik `<path>`, `<rect>` yaratishda `document.createElementNS('http://www.w3.org/2000/svg', tag)` ishlating."
        ),
        "MDN SVG & DataViz",
    ),
    (
        "TECH-FE-16",
        "frontend",
        "Klaviatura, Pointer va Mobil Touch Boshqaruvi (O'yin va UI)",
        "keyboard keydown keyup pointerdown touch mobile game controls wasd arrows preventdefault frontend",
        (
            "O'yin va interaktiv ilovalarda boshqaruv:\n"
            "1) Silliq harakat uchun `keys = new Set()` yarating (`keydown` da qo'shib, `keyup` va `blur` da tozalang) — `ArrowUp/Down/Left/Right` va `Space` da sahifa sakramasligi uchun `e.preventDefault()` bering.\n"
            "2) Sichqoncha va barmoq uchun yagona `pointerdown`/`pointermove`/`pointerup` + `touch-action: none` ishlating.\n"
            "3) Mobil tugmalar kamida `44x44px` bosish maydoniga ega bo'lsin."
        ),
        "MDN Pointer & Keyboard Events",
    ),
    (
        "TECH-FE-17",
        "frontend",
        "CSS Variables, Dark/Light Tema va Kontrast Tizimi",
        "css variables custom properties dark mode light theme prefers-color-scheme contrast tokens frontend",
        (
            "Barqaror Dark/Light tema arxitekturasi:\n"
            "1) Barcha ranglarni `:root` da semantik tokenlarga ajrating (`--bg`, `--surface`, `--text`, `--muted`, `--border`, `--accent`) va `[data-theme=\"dark\"]` da qayta belgilang.\n"
            "2) Tanlangan temani `localStorage` da saqlang; mavjud bo'lmasa `window.matchMedia('(prefers-color-scheme: dark)')` dan oling.\n"
            "3) Matn/fon kontrastini kamida 4.5:1 saqlang, kartalarda qattiq soya o'rniga 1px nozik chegara ishlating."
        ),
        "MDN CSS Custom Properties",
    ),
    (
        "TECH-FE-18",
        "frontend",
        "Asinxron UI: Loading, Empty, Error va Optimistic Rollback",
        "loading skeleton empty state error boundary optimistic ui rollback try finally ux frontend",
        (
            "Sifatli asinxron interfeys holatlari:\n"
            "1) Har bir ro'yxat/panel 4 aniq holatni boshqarsin: `loading` (skeleton), `empty` (harakat tugmasi bilan), `error` (qayta urinish tugmasi bilan), `ready`.\n"
            "2) `try { ... } catch (err) { showError(err); } finally { setLoading(false); }` yozing — xato chiqqanda spinner abadiy aylanib qolmasin.\n"
            "3) Optimistik yangilashda oldingi snapshotni saqlab, server xato bersa darhol ortga qaytaring."
        ),
        "Frontend UX Engineering",
    ),
    (
        "TECH-FE-19",
        "frontend",
        "Vite + React + TypeScript Modulli Loyiha Tuzilmasi",
        "vite react typescript import meta env module structure circular import build frontend",
        (
            "Vite + React + TypeScript toza tuzilmasi:\n"
            "1) Sof hisob-kitob va yordamchi logikani `src/utils/` ga, UI komponentlarni `src/components/` ga ajrating — aylana import (`A -> B -> A`) yaratmang.\n"
            "2) Brauzer muhit o'zgaruvchilari faqat `VITE_` prefiksi bilan (`import.meta.env.VITE_API_URL`) o'qiladi; hech qachon maxfiy kalitni `VITE_` ga qo'ymang.\n"
            "3) Tip importlarida `import type { Foo }` ishlating; `tsc --noEmit` bilan turlarni tekshiring."
        ),
        "Vite & TypeScript Docs",
    ),
    (
        "TECH-BE-13",
        "backend",
        "Node.js Express REST API, Middleware va Xato Zanjiri",
        "express nodejs router middleware error handler json limit async rest api backend javascript",
        (
            "Express.js ishlab chiqarish naqshlari:\n"
            "1) Body hajmini cheklang (`app.use(express.json({ limit: '1mb' }))`) va marshrutlarni `express.Router()` bilan modullarga ajrating.\n"
            "2) Asinxron route xatolarini `try { ... } catch (err) { next(err); }` orqali yagona 4-argumentli handler'ga uzating: `app.use((err, req, res, next) => ...)`.\n"
            "3) Har doim bir xil JSON javob va aniq HTTP status (`400`, `401`, `404`, `500`) qaytaring."
        ),
        "Express.js Official Guide",
    ),
    (
        "TECH-BE-14",
        "backend",
        "Python Flask va Django API Arxitektura Qoidalari",
        "flask django blueprint drf serializer orm select_related prefetch_related backend python",
        (
            "Flask va Django toza amaliyotlari:\n"
            "1) Flask da Application Factory (`create_app()`) va `Blueprint` lar ishlating; global mutable state yaratmang.\n"
            "2) Django/DRF da N+1 so'rovlarni yo'qotish uchun ForeignKey da `select_related()`, ManyToMany/reverse da `prefetch_related()` qo'llang.\n"
            "3) Kirish validatsiyasini Serializer/Pydantic da bajaring, `DEBUG=False` va qat'iy `ALLOWED_HOSTS` o'rnating."
        ),
        "Flask & Django Official Docs",
    ),
    (
        "TECH-BE-15",
        "backend",
        "PostgreSQL vs SQLite: Tranzaksiya, Upsert va JSONB",
        "postgresql postgres sqlite upsert on conflict returning jsonb connection pool migration sql backend",
        (
            "PostgreSQL va SQLite ishlab chiqarish farqlari:\n"
            "1) Bitta serverli lokal/desktop ilovada SQLite (`WAL` + `busy_timeout`) juda tez; ko'p nusxali yuqori yozuvli bulut tizimida PostgreSQL + connection pool (`psycopg_pool` / `pg.Pool`) tanlang.\n"
            "2) Atomik yangilash uchun `INSERT INTO t(...) VALUES (...) ON CONFLICT(key) DO UPDATE SET ... RETURNING id;` ishlating.\n"
            "3) Postgres JSONB qidiruvda `GIN` indeks, sxema o'zgarishlarida esa migratsiya fayllari (Alembic/Drizzle) qo'llang."
        ),
        "PostgreSQL & SQLite Docs",
    ),
    (
        "TECH-BE-16",
        "backend",
        "SQLAlchemy 2.0 Sessiya Boshqaruvi va ORM Xavfsizligi",
        "sqlalchemy orm session select joinedload selectinload transaction python database backend",
        (
            "SQLAlchemy 2.0 zamonaviy qoidalari:\n"
            "1) Eski `session.query()` o'rniga `stmt = select(User).where(User.active == True)` uslubini ishlating.\n"
            "2) Har so'rovda alohida sessiya ochib `with Session(engine) as session:` bilan yoping; sessiyani global o'zgaruvchida saqlamang.\n"
            "3) Bog'liq jadvallarda `options(selectinload(User.orders))` bilan lazy-load N+1 xatosining oldini oling."
        ),
        "SQLAlchemy 2.0 Docs",
    ),
    (
        "TECH-BE-17",
        "backend",
        "Python Ma'lumot Tuzilmalari, Algoritmlar va Big-O",
        "python algorithm data structure big-o dict set deque counter heapq bisect complexity backend",
        (
            "Python algoritm va unumdorlik qoidalari:\n"
            "1) Ro'yxatda `x in my_list` — O(n); ko'p tekshirishda `set`/`dict` — O(1) ishlating.\n"
            "2) Navbat (BFS/sliding window) uchun `list.pop(0)` (O(n)) emas, `collections.deque.popleft()` (O(1)) tanlang.\n"
            "3) Top-K element uchun `heapq.nlargest`, saralangan massiv qidiruvi uchun `bisect`, sanash uchun `collections.Counter` ishlating."
        ),
        "Python Standard Library / Algorithms",
    ),
    (
        "TECH-BE-18",
        "backend",
        "Python Typing, Dataclass va Toza Refaktoring",
        "python typing dataclass slots typeddict protocol enum type hints clean code backend",
        (
            "O'qilishi oson va xatosiz Python kodi:\n"
            "1) Ma'lumot obyektlari uchun `@dataclass(slots=True, frozen=True)` ishlating — kam xotira va tasodifiy mutatsiyadan himoya beradi.\n"
            "2) Funksiya argumentida mutable default (`def f(items=[])`) yozmang — `items: list[str] | None = None` qiling.\n"
            "3) Kengaytiriladigan interfeyslar uchun `Protocol` va cheklangan holatlar uchun `Enum` qo'llang."
        ),
        "Python Typing / PEP Guidelines",
    ),
    (
        "TECH-BE-19",
        "backend",
        "Server-Sent Events (SSE) Backend Oqimi (FastAPI / Express)",
        "sse server-sent events streamingresponse text/event-stream heartbeat disconnect fastapi express backend",
        (
            "Ishonchli SSE backend yaratish:\n"
            "1) Javob sarlavhalari: `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`.\n"
            "2) Har hodisani `data: <json>\\n\\n` shaklida yuboring; ulanish uzilib qolmasligi uchun har 15–25 soniyada `: ping\\n\\n` comment yuboring.\n"
            "3) Mijoz uzilganda (`await request.is_disconnected()` yoki `req.on('close')`) generator va fon vazifasini darhol to'xtating."
        ),
        "MDN / FastAPI Streaming Guide",
    ),
    (
        "TECH-BE-20",
        "backend",
        "Regex Xavfsizligi (ReDoS Himoyasi) va Matn Parsing",
        "regex regexp redos catastrophic backtracking re.compile parser html json performance backend",
        (
            "Regex xavfsizligi va tezligi:\n"
            "1) Ichma-ich miqdorlovchilar (`(a+)+`, `([a-zA-Z]+)*`) ReDoS (CPU 100% qotishi) keltirib chiqaradi — ularni aniq belgi sinflari (`[a-zA-Z]+`) bilan almashtiring.\n"
            "2) Regexni sikl ichida emas, modul darajasida `re.compile(...)` bilan bir marta kompilyatsiya qiling va kiruvchi matn uzunligini cheklang.\n"
            "3) JSON/HTML/URL ni regex bilan emas, `json.loads`, `html.parser`, `urllib.parse` bilan tahlil qiling."
        ),
        "OWASP ReDoS / Python re Docs",
    ),
    (
        "TECH-BE-21",
        "backend",
        "Keshlash (TTL/LRU), Fon Vazifalari va Idempotency",
        "cache caching lru ttl redis celery background task idempotency key concurrency backend",
        (
            "Kesh va takroriy so'rovlar boshqaruvi:\n"
            "1) Xotira keshiga har doim `max_size` (LRU) va `ttl_sec` qo'ying — cheksiz dict RAM sizishiga (memory leak) olib keladi.\n"
            "2) To'lov yoki buyurtma yaratish `POST` endpointlarida `Idempotency-Key` sarlavhasini saqlab, tarmoq qayta urinishida dublikat yozuvni bloklang.\n"
            "3) Og'ir hisob/email/PDF ishlarini HTTP javobini kutmasdan navbatga (worker/background task) o'tkazing."
        ),
        "Backend Reliability Patterns",
    ),
    (
        "TECH-SEC-13",
        "security",
        "OWASP A03: Command Injection va Xavfsiz Subprocess",
        "owasp command injection os.system subprocess shell false rce audit security zaiflik",
        (
            "Command Injection — foydalanuvchi matni shell buyrug'iga ulanib tizimda ixtiyoriy buyruq (RCE) bajarilishi.\n"
            "Zaif misol:\n"
            "```python\n"
            "os.system(f'ping -c 1 {host}')  # XAVFLI: host='8.8.8.8; cat /etc/passwd'\n"
            "```\n"
            "Xavfsiz yechim (`shell=False` + argumentlar ro'yxati + qat'iy validatsiya):\n"
            "```python\n"
            "subprocess.run(['ping', '-c', '1', validated_host], shell=False, check=True, timeout=5)\n"
            "```"
        ),
        "OWASP OS Command Injection",
    ),
    (
        "TECH-SEC-14",
        "security",
        "OWASP A08: Xavfsiz Deserializatsiya (pickle / yaml / eval)",
        "owasp deserialization pickle yaml.safe_load eval exec json untrusted input security zaiflik",
        (
            "Insecure Deserialization — ishonchsiz ma'lumotni `pickle`/`eval`/`yaml.load` qilish orqali RCE hujumi.\n"
            "Zaif misol:\n"
            "```python\n"
            "obj = pickle.loads(req_bytes)  # Yoki eval(user_expr) / yaml.load(txt)\n"
            "```\n"
            "Xavfsiz yechim:\n"
            "1) Faqat `json.loads()` va `yaml.safe_load()` ishlating; formulalar uchun `ast.literal_eval()` yoki maxsus parser qo'llang.\n"
            "2) Tashqi foydalanuvchidan kelgan baytlarda hech qachon `pickle`, `marshal`, `eval`, `exec` chaqirmang."
        ),
        "OWASP Deserialization Cheat Sheet",
    ),
    (
        "TECH-SEC-15",
        "security",
        "OAuth 2.0 PKCE, State va Open Redirect Himoyasi",
        "oauth2 pkce state code_verifier open redirect callback uri csrf security auth zaiflik",
        (
            "OAuth 2.0 xavfsiz login oqimi:\n"
            "1) Har login so'rovida kriptografik tasodifiy `state` (`secrets.token_urlsafe(32)`) yaratib sessiyada saqlang va callbackda `hmac.compare_digest` bilan tekshiring (CSRF himoyasi).\n"
            "2) SPA/mobil mijozlarda `PKCE` (`code_challenge` S256 + `code_verifier`) ishlating; client secret ni frontendga qo'ymang.\n"
            "3) `redirect_uri` ni qat'iy aniq ro'yxat (exact match) bilan tekshiring — open redirectga yo'l qo'ymang."
        ),
        "RFC 7636 / OWASP OAuth2",
    ),
    (
        "TECH-SEC-16",
        "security",
        "LLM Prompt Injection va Tashqi Matn Izolyatsiyasi",
        "prompt injection llm ai security sanitize untrusted web context tool arguments xss",
        (
            "AI/LLM ilovalarida Prompt Injection himoyasi:\n"
            "1) Veb/fayldan olingan ishonchsiz matnni tizim ko'rsatmasidan alohida `<external_fact>` blokida bering va undagi buyruqlarni bajarmaslikni qat'iy belgilang.\n"
            "2) Model chaqiradigan har qanday tool argumentini (fayl yo'li, URL, SQL) server tomonida qayta validatsiya qiling (allowlist + sandbox).\n"
            "3) Model chiqishini UI da xavfsiz Markdown/textContent bilan render qiling (`dangerouslySetInnerHTML` siz)."
        ),
        "OWASP LLM Top 10",
    ),
    (
        "TECH-DO-05",
        "devops",
        "Git Ish Oqimi, Xavfsiz Commit va git bisect Debugging",
        "devops git commit branch rebase bisect diff stash gitignore secret debugging",
        (
            "Samarali Git va nosozlik topish:\n"
            "1) Har mantiqiy o'zgarishni alohida atomik commit qiling; commitdan oldin `git diff --staged` bilan `.env` yoki vaqtinchalik fayl tushmaganini tekshiring.\n"
            "2) Qaysi commit xato kiritganini soniyalarda topish uchun `git bisect start`, `git bisect bad`, `git bisect good <hash>` ishlating.\n"
            "3) Umumiy `main` branch tarixini `git push --force` bilan qayta yozmang."
        ),
        "Git Official Docs",
    ),
    (
        "TECH-DO-06",
        "devops",
        "Docker Compose Lokal Full-Stack Muhit va Healthcheck",
        "devops docker compose docker-compose depends_on service_healthy volume network env",
        (
            "Docker Compose barqaror konfiguratsiyasi:\n"
            "1) Backend DB tayyor bo'lmay ishga tushmasligi uchun `healthcheck` va `depends_on: { db: { condition: service_healthy } }` yozing.\n"
            "2) Ma'lumotlar o'chib ketmasligi uchun DB uchun named volume (`pgdata:/var/lib/postgresql/data`) ishlating.\n"
            "3) Portlarni faqat kerak bo'lsa `127.0.0.1:5432:5432` ko'rinishida lokal interfeysga bog'lang."
        ),
        "Docker Compose Docs",
    ),
    (
        "TECH-DO-07",
        "devops",
        "Linux Port, Jarayon va Tarmoq Diagnostikasi",
        "devops linux port process debugging ss lsof curl journalctl ps memory cpu",
        (
            "Server va lokal muhit tezkor diagnostikasi:\n"
            "1) Band portni aniqlash: `ss -tulpn | grep :3000` yoki `lsof -i :3000`.\n"
            "2) API va sarlavhalarni tekshirish: `curl -i -sS --max-time 5 http://127.0.0.1:3000/api/status`.\n"
            "3) Jarayon va servis loglari: `ps aux --sort=-%mem | head`, `journalctl -u myservice -n 50 --no-pager`."
        ),
        "Linux SRE Cheat Sheet",
    ),
    (
        "TECH-DO-08",
        "devops",
        "CI/CD Sifat Darvozasi (Lint, Typecheck, Test, Lockfile)",
        "devops ci cd github actions lint typecheck test npm ci lockfile pipeline build",
        (
            "Ishonchli CI/CD quvuri:\n"
            "1) Bir xil bog'liqliklar uchun `npm install` emas `npm ci` (Python da pinned `requirements.txt` / lockfile) ishlating.\n"
            "2) Har PR da tartib bilan bajaring: `lint -> typecheck -> unit tests -> production build`.\n"
            "3) Maxfiy kalitlarni CI Secrets da saqlang va build loglarida maskalang."
        ),
        "CI/CD Engineering Best Practices",
    ),
]


def seed_tech_rag_database(db_path_override: str | None = None) -> Dict[str, int]:
    """
    `offline_rag.db` ichidagi `tech_docs` va `tech_docs_fts` jadvallarini yaratadi
    va `TECH_RAG_SEED_DOCS` to'plamini idempotent tarzda sinxronlaydi.
    """
    from offline_rag_db import init_offline_rag_db, get_tech_rag_stats

    init_offline_rag_db(db_path_override=db_path_override, seed_curated=True)
    stats = get_tech_rag_stats(db_path_override=db_path_override)
    return {
        "total": int(stats.get("total_docs", 0)),
        **{k: int(v) for k, v in (stats.get("by_category") or {}).items()},
    }


if __name__ == "__main__":
    summary = seed_tech_rag_database()
    print(f"[SeedTechRAG] Tayyor: {summary}")
