#!/usr/bin/env bash
set -e

echo "==================================================="
echo "  Qwen3.5-2B Shaxsiy AI Yordamchisi Ishga Tushmoqda"
echo "  Noutbuk Resurslari Himoyasi (Smart Governor): FAOL"
echo "==================================================="

if [ ! -d "node_modules" ]; then
    echo "[0/2] Node.js paketlari o'rnatilmoqda..."
    npm install
fi

if [ ! -f "dist/index.html" ]; then
    echo "[1/2] Frontend ishlab chiqarish uchun yig'ilmoqda..."
    npm run build
fi

if [ ! -f "backend/model_qwen35_2b_q5_k_m.gguf" ] && [ ! -f "backend/model_qwen35_4b_q5_k_m.gguf" ] && [ ! -f "backend/model.gguf" ] && [ ! -f "backend/runtime_settings.json" ]; then
    echo "[MA'LUMOT] Lokal GGUF modeli hali topilmadi."
    echo "Backend ishga tushgach modelni avtomatik yuklaydi yoki Sozlamalardan lokal .gguf yo'lini ko'rsating."
fi

echo "[2/2] Web Interfeys va Python Backend ishga tushirilmoqda (http://localhost:3000)..."
NODE_ENV=production npm start
