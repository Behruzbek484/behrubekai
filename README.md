# BehrubekAi — Qwen3.5-2B Local AI, Uzbek Hybrid RAG & Workspace IDE

Ushbu loyiha **100% lokal serverda (CPU va RAM yordamida)** ishlovchi, tashqi API kalitlarisiz mustaqil **Full-Stack Sun'iy Intellekt va Kod Studiyasi** tizimidir.

---

## Asosiy Imkoniyatlar

1. **Qwen3.5-2B (GGUF Q5_K_M):**
   - `llama-cpp-python` orqali CPU muhitida (`batch=256, ctx=4096`, Q8_0 KV-kesh, AVX-512) barqaror ishlaydi.
   - Birinchi ishga tushishda GGUF modeli avtomatik yuklanadi yoki Sozlamalardan lokal `.gguf` fayl yo'lini ko'rsatish mumkin.
2. **Alohida Oflayn Hybrid RAG (`backend/offline_rag.db` & `backend/uzbek_nlp.py`):**
   - O'zbekcha agglyutinativ morfologiya (stemming, tutuq normallashtirish, kirill-lotin qo'llab-quvvatlash).
   - SQLite FTS5 + TF-IDF gibrid qidiruvi (ensiklopedik faktlar, adabiy imlo va texnik RAG kartalari).
3. **Kod Studiyasi, Jonli Preview va Xavfsiz Sandbox:**
   - Loyiha fayllarini tahrirlash, `.ZIP` eksport/import qilish, snapshotlar, va ajratilgan Python/Node sandbox tekshiruvi.
   - Oflayn rasm OCR tahlili (`rapidocr-onnxruntime` + `Pillow`).

---

## Lokal Kompyuterda Ishga Tushirish

### Tezkor Ishga Tushirish (Tavsiya etiladi)

- **Linux / macOS:** `./start_notebook.sh`
- **Windows:** `start_windows.bat`

Gateway (`server.ts`, port `3000`) avtomatik ravishda `.venv` va Python kutubxonalarini tekshirib, FastAPI AI serverini (`127.0.0.1:8765`) fonda ishga tushiradi.

### Qo'lda O'rnatish

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows uchun: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

npm install
npm run build
NODE_ENV=production npm start
```

Brauzerda `http://localhost:3000` manzilini oching. *(Alohida Python backend hujjatlari uchun: `python backend/app.py` -> `http://127.0.0.1:8765/docs`)*
