@echo off
chcp 65001 > nul
echo 正在启动机械图纸OBB检测系统...
echo.

:: 激活你的conda环境
call conda activate streamlit

:: 启动你的Tkinter程序（不用浏览器，直接桌面窗口）
python app_standalone.py

pause