@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal enabledelayedexpansion
set "PY="
for %%C in ("py -3" "python" "D:\DSH-NEXT-HOME\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe") do (
  if not defined PY (
    %%~C -c "import pandas, numpy" >nul 2>&1 && set "PY=%%~C"
  )
)
if not defined PY (
  echo 没找到带 pandas / numpy 的 Python。
  echo 请执行一次: pip install -r requirements.txt，或把 PY 改成你的 python 路径。
  pause
  exit /b 1
)
echo 使用解释器: %PY%
echo.
netstat -an | find "8787" >nul
if not errorlevel 1 goto :openonly
echo 控制台地址: http://127.0.0.1:8787
echo 关闭本窗口 = 停止服务
echo.
start "" http://127.0.0.1:8787
%PY% -m quantlab serve --port 8787
goto :eof
:openonly
start "" http://127.0.0.1:8787
