@echo off
chcp 65001 >nul 2>&1
echo 正在运行图片同步脚本...
echo.
node "%~dp0sync_images.js"
echo.
pause
