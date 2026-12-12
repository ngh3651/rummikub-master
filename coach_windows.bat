@echo off
rem Rummikub coach on Windows: double-click. The first run installs what it needs.
rem Needs: Python 3.10+ from python.org ("Add to PATH" ticked), scrcpy for Windows
rem unzipped in Downloads, on the Desktop or in this folder, and the phone connected
rem by USB with USB debugging on. Use it in practice games against the computer.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"

rem ---- adb (comes with scrcpy; "Extract All" may nest its folder twice) ------
set "SCRCPY="
where adb >nul 2>nul
if errorlevel 1 for /d %%D in ("%~dp0scrcpy*" "%USERPROFILE%\Downloads\scrcpy*" "%USERPROFILE%\Desktop\scrcpy*") do if exist "%%~D\adb.exe" set "SCRCPY=%%~D"
if not defined SCRCPY for /d %%D in ("%USERPROFILE%\Downloads\scrcpy*" "%USERPROFILE%\Desktop\scrcpy*" "%~dp0scrcpy*") do if exist "%%~D\%%~nxD\adb.exe" set "SCRCPY=%%~D\%%~nxD"
if defined SCRCPY set "PATH=%SCRCPY%;%PATH%"
where adb >nul 2>nul
if errorlevel 1 (
    echo [X] scrcpy 폴더를 찾지 못했어요.
    echo     https://github.com/Genymobile/scrcpy/releases 에서 scrcpy-win64 zip 파일을 받아
    echo     다운로드 폴더나 바탕화면, 또는 이 폴더에 압축을 풀고 다시 실행해 주세요.
    pause
    exit /b 1
)

rem ---- phone ------------------------------------------------------------------
adb get-state >nul 2>nul
if errorlevel 1 (
    echo [X] 폰이 연결되지 않았어요.
    echo     폰에서 USB 디버깅을 켜고 USB로 연결한 뒤, 폰에 뜨는 USB 디버깅 허용을 눌러 주세요.
    pause
    exit /b 1
)

rem ---- Python packages, first run only -----------------------------------
if not exist "venv\coach_ready.txt" (
    echo 처음 실행이라 필요한 패키지를 설치해요. 몇 분 걸려요...
    if not exist "venv\Scripts\python.exe" py -3 -m venv venv 2>nul
    if not exist "venv\Scripts\python.exe" python -m venv venv
    if not exist "venv\Scripts\python.exe" (
        echo [X] Python을 찾지 못했어요. python.org에서 Python 3.12를 설치할 때 Add to PATH를 체크해 주세요.
        pause
        exit /b 1
    )
    "venv\Scripts\python.exe" -m pip install --upgrade pip
    "venv\Scripts\python.exe" -m pip install -e ".[coach]"
    if errorlevel 1 (
        echo [X] 설치에 실패했어요. 위에 나온 메시지를 그대로 보내 주세요.
        pause
        exit /b 1
    )
    echo ok> "venv\coach_ready.txt"
)

rem ---- phone screen on the PC: play with the mouse, coach text beside it -----
tasklist /fi "imagename eq scrcpy.exe" | find /i "scrcpy.exe" >nul
if errorlevel 1 (
    where scrcpy >nul 2>nul
    if not errorlevel 1 start "" scrcpy --no-audio --stay-awake --window-title Rummikub
)

rem ---- game settings ------------------------------------------------------
set "PLAYERS=2"
set /p "PLAYERS=몇 명 게임인가요? 2~4, 그냥 Enter = 2: "
set "SECS=60"
set /p "SECS=턴 제한은 몇 초인가요? 그냥 Enter = 60: "
if not exist runs mkdir runs
set "STAMP="
for /f %%T in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%T"
if not defined STAMP set "STAMP=game"

echo.
echo 게임을 시작하기 전에 켜 두세요. 끝낼 때는 이 창에서 Ctrl+C 를 누르세요.
echo 차례 기록은 runs\turns_%STAMP%.jsonl 에 남아요.
echo.
"venv\Scripts\python.exe" scripts\coach_live.py --profile profiles\rummikub_app_2340x1080.json --players %PLAYERS% --turn-seconds %SECS% --source adb --turns runs\turns_%STAMP%.jsonl
pause
