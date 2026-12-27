@echo off
chcp 65001 >nul
title llama.cpp - Qwen4 35B A3B (128K, CUDA)
setlocal
set "HTTP_PROXY="
set "HTTPS_PROXY="
set "http_proxy="
set "https_proxy="
cd /d "C:\Users\wesley\AppData\Local\llama.cpp\bin"
echo Starting llama-server (128K context) on http://127.0.0.1:8080 ...
llama-server.exe ^
  -m "C:\Users\wesley\AppData\Local\llama.cpp\models\Qwen4-35B-A3B-Q4_K_M.gguf" ^
  --mmproj "C:\Users\wesley\AppData\Local\llama.cpp\models\mmproj-Qwen4-35B-A3B-Q8_0.gguf" ^
  --alias "qwen4:35b-a3b-16k,qwen4:35b-a3b-128k" ^
  -ngl 99 -ncmoe 5 -np 1 -c 131072 -fa on -ctk q8_0 -ctv q8_0 ^
  --lazy-mode off ^
  --spec-type draft-mtp --spec-draft-n-max 3 ^
  --host 127.0.0.1 --port 8080 --jinja
endlocal
