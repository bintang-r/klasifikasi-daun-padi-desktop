@echo off
setlocal
set "PATH=C:\msys64\ucrt64\bin;%LOCALAPPDATA%\Programs\Rust-GNU\bin;%PATH%"
cd /d "%~dp0"
echo Menjalankan Aplikasi Desktop OryzaLab (Tauri v2 + Rust)...
echo Gunakan jendela aplikasi OryzaLab yang muncul (jangan buka localhost:1420 di browser biasa).
pnpm tauri dev
pause
