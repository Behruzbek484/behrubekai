# Qwen2.5-7B Shaxsiy AI va Real Dasturchi Studiyasi — Rivojlantirish Rejasi

Ushbu reja mavjud lokal **Qwen2.5-7B-Instruct** muhitini sun'iy cheklovlar va demo elementlarsiz, o'zaro to'liq bog'langan **real Dasturchi Studiyasiga** aylantirishni maqsad qiladi. Reja uchta muvozanatli bosqichga bo'lingan: model sifatini xalaqitsiz oshirish va bosqichli tekshiruv tizimi, real kod muharriri bilan fayl daraxti hamda diff ko'rish, va oxirgi bosqichda birlashtirilgan sinov, diagnostika va tezlik optimallashtirishi.

> [!IMPORTANT]
> **Tasdiqlangan Asosiy Qarorlar**
> 1. **Ustuvorlik va sur'at:** Hammasi bosqichma-bosqich va muvozanatli amalga oshiriladi (model/kod sifati + real IDE + tezlik).
> 2. **Lokal model:** `Qwen2.5-7B-Instruct` saqlanib qoladi — faqat kod yozish emas, balki mutaxassis kabi tushunarli tushuntirish, mantiqiy tahlil va o'qitish qobiliyati ustuvor.
> 3. **Tekshiruv siyosati:** Model ishlayotganda unga xalaqit berilmaydi. Tekshiruv bosqichga qarab ishlaydi: chat tushuntirishlarida majburiy aralashuv yo'q, loyiha fayllari saqlanganda yengil fon diagnostikasi, chuqur sinov va tuzatish esa VS Code uslubida qo'lda boshqariladi.
> 4. **Real IDE tamoyili:** Hech qanday demo tugma, soxta ko'rsatkich yoki yuzaki dizayn bo'lmaydi — fayl daraxti, sintaksisli muharrir, diff taqqoslash va test paneli to'liq backend, SQLite loyiha xotirasi va real V8/Python ijro dvigateli bilan bog'lanadi.

---

## 1. Umumiy Maqsad va Bosqichma-Bosqich Yo'l Xaritasi

Hozirgi tizimda lokal model barqaror ishlaydi va asosiy JavaScript/V8 xatolari tuzatilgan, biroq chat bilan kod muharriri o'rtasidagi aloqa hali sodda: muharrir oddiy matn maydonidan iborat, fayllar tekis ro'yxatda turibdi, o'zgarishlar farqini (diff) ko'rish imkoni yo'q, muammolar (Problems) va testlarni to'g'ridan-to'g'ri IDE ichida boshqarish mavjud emas.

Quyidagi 3 bosqich bir-birining ustiga qurilib, yakunida yaxlit va ishonchli ish muhitini yaratadi:

### A-Bosqich: Xalaqitsiz Model va Bosqichli Tekshiruv Tizimi (VS Code uslubida)
- **Model erkinligi va toza kontekst:** Modelga chalg'ituvchi shablonlar, ortiqcha RAG konteksti yoki tushuntirishni buzuvchi majburiy qayta yozishlar kiritilmaydi. `Qwen2.5-7B-Instruct` savol turiga qarab (tushuntirish, algoritm tahlili, murakkab JS/Python masalasi yoki ko'p faylli loyiha) toza va aniq javob beradi.
- **Bosqichli tekshiruv rejimlari:** Foydalanuvchi tekshiruv darajasini o'zi boshqara oladi:
  - **Chatda tushuntirish va savol-javob:** Majburiy qayta generatsiya yo'q. Faqat aniq chiqish (output) tekshirilishi kerak bo'lgan kodlarda jimgina V8 faktik natijasi bilan muvofiqlik ta'minlanadi, xohlaganda kod blokidagi **Sinab ko'rish** tugmasi bilan qo'lda ishga tushiriladi.
  - **Loyiha fayli saqlanganda / AI yangilaganda (Yengil avtomatik bosqich):** Model javobini to'xtatmasdan va o'zgartirmasdan, fonda tezkor sintaksis, JSON tuzilmasi va HTML–JS DOM element ID mosligi tekshiriladi hamda natija **Muammolar (Problems)** ro'yxatiga yoziladi.
  - **Qo'lda chuqur tekshiruv va tuzatish (VS Code uslubi):** Foydalanuvchi istalgan payt **Tekshirish**, **Faylni ishga tushirish** yoki aniq xato qatori yonidagi **AI bilan tuzatish** tugmasini bosadi; shunda faqat muammoli qator, xato xabari va faol fayl konteksti modelga aniq topshiriq sifatida uzatiladi.
- **Kengaytirilgan real ijro dvigateli:** Mavjud Node.js (V8) va Python 3 ijrochisiga TypeScript (tezkor transpilatsiya + V8) qo'shiladi, hamda har bir xatodan **fayl nomi, qator raqami, ustun va aniq diagnostika xabari** ajratib olinadi.

### B-Bosqich: Real Dasturchi Studiyasi — Fayl Daraxti, Sintaksisli Muharrir va Live Diff
- **Real Fayl Daraxti (Explorer):** Tekis tablar o'rniga ichma-ich papkalarni qo'llab-quvvatlovchi (masalan, `src/`, `styles/`, `tests/`) haqiqiy fayl daraxti quriladi. Har bir amal (yangi fayl/papka yaratish, nomini o'zgartirish, o'chirish, qidirish) SQLite loyiha bazasi va aktiv loyiha holati bilan real sinxronlanadi.
- **Sintaksisli va Qator Raqamli Kod Muharriri:** Oddiy matn maydoni o'rniga yengil, oflayn va tezkor real kod muharriri joriy etiladi:
  - JavaScript, TypeScript, HTML, CSS, JSON va Python uchun rangli sintaksis ajratish.
  - Qator raqamlari ustuni (`tabular-nums`), faol qator belgisi va xato chiqqan qatorlarga to'g'ridan-to'g'ri o'tish hamda qizil/sariq ta'kidlash.
  - Real klaviatura tezkor tugmalari: `Tab` / `Shift+Tab` (surish), `Ctrl/Cmd + S` (saqlash va yengil diagnostika), `Ctrl/Cmd + Shift + F` (kodni tartiblash), `Ctrl/Cmd + Enter` (faol JS/TS/PY faylni ishga tushirish).
- **Haqiqiy Qatorma-Qator Diff Ko'ruvchi:**
  - Loyiha tarixidagi istalgan saqlangan versiya (snapshot) yoki AI kiritgan oxirgi o'zgarish bilan hozirgi faylni haqiqiy LCS (Longest Common Subsequence) algoritmi orqali qatorma-qator solishtiradi.
  - Qo'shilgan (`+`) va o'chirilgan (`-`) qatorlar aniq rang va qator raqamlari bilan ko'rinadi.
  - Har bir fayl bo'yicha real boshqaruv mavjud: **O'zgarishni qabul qilish** yoki **Oldingi holatga qaytarish** (bitta faylni yoki butun snapshotni qaytarish).

### C-Bosqich: Birlashtirilgan Test/Konsol, Muammolar Paneli va Tezlik Muvozanati
- **Pastki Diagnostika va Sinov Paneli (3 ta real bo'lim):**
  1. **Muammolar (Problems):** Yengil tekshiruv va V8/Python/HTML-DOM tahlilidan chiqqan haqiqiy xatolar ro'yxati. Xatoga bosilsa, muharrir o'sha fayl va qatorga sakraydi; yonidagi **AI bilan tuzatish** tugmasi esa aynan shu xatoni chatga aniq kontekst bilan yuboradi.
  2. **Test va Ijro (Run / Output):** Faol JavaScript, TypeScript yoki Python faylni (yoki maxsus `*.test.js` / `*.test.py` fayllarini) real server ijrochisida yurgizib, `stdout`, `stderr`, qaytgan qiymat va real bajarilish vaqtini (ms) ko'rsatadi.
  3. **Brauzer Konsoli:** Jonli ko'rinish (Preview iframe) ichidagi real `console.log`, `warn` va `error` xabarlarini toza filtrlar bilan chiqaradi.
- **CPU Tezligi va Resurs Muvozanati:**
  - Prompt keshini (KV-cache / RAM cache) maksimal samarali saqlash uchun tizim promptining o'zgarmas qismi barqaror ushlanadi, faqat kerakli faol fayl va aniq tanlangan qismlar kontekstga yuboriladi.
  - Katta loyihalarda butun kod bazasini har safar modelga tiqish o'rniga, faol fayl + qisqa fayl daraxti xaritasi yuboriladi — bu CPU da birinchi token chiqish (TTFT) vaqtini sezilarli qisqartiradi va model diqqatini saqlaydi.

---

## 2. Foydalanuvchi Tajribasi va Vizual Dizayn

### Asosiy Foydalanuvchi Oqimlari
1. **Savol-javob va chuqur tushuntirish oqimi:** Foydalanuvchi murakkab JS/Python masalasini yoki arxitektura savolini beradi -> `Qwen2.5-7B-Instruct` uzilishsiz va ortiqcha aralashuvsiz tushuntiradi -> foydalanuvchi xohlasa javob ichidagi kod blokida **Sinab ko'rish** tugmasini bosib real V8/Python natijasini darhol ko'radi.
2. **Kodni yozish, ko'rish va solishtirish oqimi:** AI loyiha fayllarini yangilaganda, Fayl Daraxtida o'zgargan fayllar yonida kichik o'zgarish belgisi paydo bo'ladi -> foydalanuvchi **Diff** rejimiga o'tib nima o'zgarganini qatorma-qator ko'radi -> ma'qul bo'lsa qoldiradi, yoqmasa 1 bosishda eski holatiga qaytaradi.
3. **VS Code uslubida xato topish va tuzatish oqimi:** Foydalanuvchi faylni saqlaydi (`Ctrl+S`) yoki **Tekshirish** / **Ishga tushirish** tugmasini bosadi -> agar xato bo'lsa, pastki **Muammolar** panelida aniq qator bilan chiqadi -> bosilganda kursor o'sha qatorga o'tadi -> xohlasa o'zi to'g'rilaydi, xohlasa **AI bilan tuzatish** orqali modelga yuboradi.

### Vizual Dizayn va Dasturchi Studiyasi Estetikasi
- **Uslub va yuza ierarxiyasi:** Professional, sokin qorong'i dasturchi studiyasi (tungi rejimda chuqur slate `#0B0F17` asosiy fon, `#111827` ishchi panel, `#1E293B` aniq 1px chegaralar; yorug' rejimda esa toza `#FFFFFF` / `#F8FAFC` yuzalar). Kartochka ichida kartochka va ortiqcha soyalarsiz, bitta tekislikdagi aniq bo'linishlar.
- **Tipografiya:** Interfeys va navigatsiya uchun mavjud **Plus Jakarta Sans**, kod muharriri, qator raqamlari, diff ko'rsatkichlari va ijro vaqti uchun esa **JetBrains Mono** hamda qat'iy `tabular-nums` (raqamlar siljimasligi uchun).
- **Ma'noli ranglar (faqat real holat uchun):**
  - Yashil (`#16A34A`): Muvaffaqiyatli tekshiruv / qo'shilgan diff qatori.
  - Sariq (`#D97706`): Ogohlantirish / o'zgartirilgan fayl holati.
  - Qizil (`#DC2626`): Sintaksis yoki ijro xatosi / o'chirilgan diff qatori.
  - Ko'k/Indigo aksent: Faol fayl, tanlangan tab va asosiy harakat tugmasi.
- **Toza interfeys intizomi:**
  - Hech qanday dekorativ pulsatsiyalanuvchi nuqta, soxta tizim metrikalari, o'ylab topilgan reytinglar yoki ortiqcha "pill" teglar bo'lmaydi.
  - Yuqori panelda ixcham kontekst yo'li (masalan, `Loyiha / src / app.js`), rejim almashtirgich (`Kod`, `Diff`, `Ko'rinish`) va asosiy amallar bitta qatorda (`whitespace-nowrap`) joylashadi.
  - Bo'sh holatlar (masalan, xatolar yo'qligi yoki diffda o'zgarish yo'qligi) foydalanuvchiga aniq va foydali keyingi harakat bilan ko'rsatiladi.
  - Panel ochilishlari va o'tishlar tezkor va silliq (`150ms–200ms`).

---

## 3. Asosiy Mahsulot Qarorlari va Texnik Muvozanatlar

| Qaror | Tanlangan Yechim | Nega aynan shu yechim? |
|---|---|---|
| **Lokal AI modeli** | `Qwen2.5-7B-Instruct` saqlanadi | Kod yozish bilan birga murakkab dasturlash tushunchalarini o'zbek tilida mutaxassis darajasida tushuntirish qobiliyatini yo'qotmaslik uchun. |
| **Tekshiruv strategiyasi** | Bosqichli (Chatda xalaqitsiz + saqlashda yengil diagnostika + qo'lda VS Code tekshiruvi) | Agresiv avtomatik qayta yozish modelni sekinlashtiradi va to'g'ri tushuntirishlarni buzishi mumkin; bosqichli yondashuv nazoratni foydalanuvchida qoldiradi. |
| **Kod muharriri arxitekturasi** | Yengil, sinxronlangan sintaksis qatlamli real muharrir (tashqi og'ir CDN siz) | Tashqi Monaco kabi og'ir kutubxonalar oflayn muhitda sekin yuklanadi va build hajmini keskin oshiradi; ichki yengil muharrir bir zumda ochiladi, to'liq boshqariladi va barcha VS Code tezkor tugmalarini qo'llab-quvvatlaydi. |
| **Diff taqqoslash manbasi** | SQLite snapshotlar va AI tahriridan oldingi real fayl nusxalari (LCS algoritmi) | Hech qanday sun'iy misol emas — foydalanuvchi haqiqatan ham AI yoki o'zi kiritgan real o'zgarishlarni ko'radi va istalgan faylni aniq qaytara oladi. |
| **Kontekst yuborish optimizatsiyasi** | Faol fayl + ixcham fayl daraxti xaritasi + aniq xato qatori | CPU muhitida 4096 token chegarasini tejaydi, javob tezligini oshiradi va model diqqatini keraksiz fayllarga sochmaydi. |

---

## 4. Texnik Arxitektura va Ma'lumotlar Oqimi

### Tizim Arxitekturasi

```
┌───────────────────────────────────────────────────────────────────────────┐
│                      FOYDALANUVCHI INTERFEYSI (React)                     │
│  ┌──────────────────────┐   ┌──────────────────────────────────────────┐  │
│  │  Chat va Tushuntirish│   │         DASTURCHI STUDIYASI (IDE)        │  │
│  │  • Savol-javob oqimi │◄─►│  ┌──────────┐  ┌──────────────────────┐  │  │
│  │  • Kod blokini       │   │  │  Fayl    │  │  Kod Muharriri /     │  │  │
│  │    qo'lda sinash     │   │  │  Daraxti │  │  Live Diff / Preview │  │  │
│  │  • AI tuzatish       │   │  └──────────┘  └──────────────────────┘  │  │
│  │    konteksti         │   │  ┌────────────────────────────────────┐  │  │
│  │                      │   │  │ Muammolar │ Test & Ijro │ Konsol   │  │  │
│  └──────────┬───────────┘   └──┴──────────────────┬─────────────────┴──┘  │
└─────────────┼─────────────────────────────────────┼───────────────────────┘
              │ HTTP / SSE (Proksi :3000)           │ REST API
              ▼                                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                     PYTHON FASTAPI BACKEND (:8765)                        │
│  ┌───────────────────────────┐   ┌─────────────────────────────────────┐  │
│  │  Lokal LLM Dvigateli      │   │  Real Tekshiruv va Ijro Dvigateli   │  │
│  │  • Qwen2.5-7B-Instruct    │   │  • Node.js V8 (JS + TS transpile)   │  │
│  │  • RAM KV-Cache           │   │  • Python 3 xavfsiz jarayon         │  │
│  │  • Toza kontekst yig'ish  │   │  • HTML/JS DOM ID & JSON diagnostika│  │
│  └─────────────┬─────────────┘   └──────────────────┬──────────────────┘  │
│                └─────────────────┬──────────────────┘                     │
│                                  ▼                                        │
│                 ┌────────────────────────────────────┐                    │
│                 │     SQLite Loyiha Xotirasi         │                    │
│                 │  • Suhbatlar va xabarlar           │                    │
│                 │  • Ko'p faylli loyihalar           │                    │
│                 │  • Versiya snapshotlari (Diff)     │                    │
│                 └────────────────────────────────────┘                    │
└───────────────────────────────────────────────────────────────────────────┘
```

### Ma'lumotlar Modeli va Holat Boshqaruvi
- **Loyiha Fayllari Daraxti:** Har bir loyiha ichidagi fayllar nisbiy yo'l ko'rinishida (masalan, `index.html`, `src/main.js`, `src/utils.test.js`) saqlanadi va frontendda avtomatik ravishda ierarxik papka daraxtiga aylantiriladi.
- **Taqqoslash (Baseline) Holati:** Loyiha yuklanganda yoki AI yangi kod kiritishidan darhol oldin joriy fayllarning avtomatik snapshot nusxasi olinadi. Diff ko'ruvchi joriy fayllarni shu baseline yoki tarixdagi foydalanuvchi tanlagan istalgan snapshot bilan solishtiradi.
- **Tuzilgan Diagnostika (Problems) Obyekti:** Har bir tekshiruv natijasi yagona standart formatda qaytadi: `fayl nomi`, `qator`, `ustun`, `daraja (error | warning)`, `manba (V8 | Python | DOM | JSON)` va `xabar`.
- **Tekshiruv Rejimi Sozlamasi:** Foydalanuvchi tanlovi (`Qo'lda` yoki `Saqlashda yengil avto`) lokal saqlanadi va chat hamda IDE bo'ylab bir xil ishlaydi.

### Interaktiv Amallar Xaritasi
- **Fayl Daraxti amallari:** Papkani ochish/yopish, fayl tanlash, yangi fayl yaratish (papka yo'li bilan), nomini o'zgartirish, o'chirish va tezkor qidirish — barchasi darhol loyiha bazasiga yoziladi.
- **Kod Muharriri amallari:** Jonli tahrirlash, sintaksis ranglash, xato qatoriga sakrash, `Ctrl+S` bilan saqlash (+ ixtiyoriy yengil diagnostika), `Ctrl+Shift+F` bilan formatlash, `Ctrl+Enter` bilan faol faylni ishga tushirish.
- **Diff Ko'ruvchi amallari:** Solishtirish manbasini tanlash (Oxirgi AI o'zgarishi yoki istalgan snapshot), o'zgargan fayllar bo'yicha o'tish, alohida faylni oldingi holatiga qaytarish yoki o'zgarishni qabul qilib yangi tayanch nuqta (snapshot) saqlash.
- **Muammolar va Test Paneli amallari:**
  - **Tekshirish:** Butun loyiha bo'yicha sintaksis, DOM bog'liqligi va JSON tekshiruvini ishga tushirib, natijalarni **Muammolar** paneliga chiqaradi.
  - **Faylni ishga tushirish / Test:** Faol JS/TS/Python faylni real server ijrochisida yurgizib, natija, xato va bajarilish vaqtini ko'rsatadi.
  - **AI bilan tuzatish:** Tanlangan aniq diagnostika xatosi, fayl nomi va muammoli qator atrofidagi kodni to'g'ridan-to'g'ri chat oynasiga tayyor aniq so'rov sifatida yuboradi.
