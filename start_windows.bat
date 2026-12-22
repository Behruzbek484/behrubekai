@echo off
setlocal
title Qwen3.5-2B Local AI Studio (Windows Edition)
echo ===================================================
echo   Qwen3.5-2B Shaxsiy AI Yordamchisi Ishga Tushmoqda
echo   Noutbuk Resurslari Himoyasi (Smart Governor): FAOL
echo ===================================================

if not exist "node_modules" (
    echo [0/2] Node.js paketlari o'rnatilmoqda...
    call npm install
    if errorlevel 1 exit /b 1
)

if not exist "dist\index.html" (
    echo [1/2] Frontend ishlab chiqarish uchun yig'ilmoqda...
    call npm run build
    if errorlevel 1 exit /b 1
)

if not exist "backend\model_qwen35_2b_q5_k_m.gguf" if not exist "backend\model_qwen35_4b_q5_k_m.gguf" if not exist "backend\model.gguf" if not exist "backend\runtime_settings.json" (
    echo [MA'LUMOT] Lokal GGUF modeli hali topilmadi.
    echo Backend ishga tushgach modelni avtomatik yuklaydi yoki Sozlamalar oynasidan lokal .gguf yo'lini ko'rsatishingiz mumkin.
)

set NODE_ENV=production
echo [2/2] Web Interfeys va Python AI Backend ishga tushirilmoqda (http://localhost:3000)...
npm start
