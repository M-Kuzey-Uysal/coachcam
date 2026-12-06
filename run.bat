@echo off
REM CoachCAM UI. First run: creates .venv with Python 3.12 and installs everything (takes a few minutes).
REM   run.bat              real camera + Focoos + gemma4:e2b (Ollama)
REM   run.bat --flip       camera mounted upside down (rotate 180 degrees)
REM   run.bat --fake       test image with fake detections, no camera/models needed
REM   run.bat --camera 1   USB camera
REM Keys in the app: F = autofocus then lock, Ctrl+R = reset demo
cd /d %~dp0

REM uv if available (no system Python 3.12 needed), else the py launcher
where uv >nul 2>nul
if %errorlevel%==0 (
  set "PIP=uv pip"
  set "REINSTALL=--reinstall"
) else (
  set "PIP=python -m pip"
  set "REINSTALL=--force-reinstall"
)

if not exist .venv (
  if "%PIP%"=="uv pip" (
    uv venv --python 3.12 .venv
  ) else (
    py -3.12 -m venv .venv
  )
  if errorlevel 1 (
    echo Python 3.12 not found. Install uv ^(winget install astral-sh.uv^) or Python 3.12 from python.org.
    echo Focoos needs Python 3.10-3.12.
    pause
    exit /b 1
  )
  call .venv\Scripts\activate.bat
  if not "%PIP%"=="uv pip" python -m pip install --upgrade pip
  REM Focoos first: it pins numpy/opencv/torch. GitHub zip = no git needed.
  %PIP% install https://github.com/FocoosAI/focoos/archive/refs/heads/main.zip
  %PIP% install -r requirements.txt
  call :fix_cuda
) else (
  call .venv\Scripts\activate.bat
)
python app.py %*
if errorlevel 1 pause
exit /b

:fix_cuda
REM On Windows pip installs the CPU-only torch. With an NVIDIA GPU, swap in the CUDA build of the SAME version.
where nvidia-smi >nul 2>nul
if errorlevel 1 goto :eof
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>nul
if not errorlevel 1 goto :eof
for /f "delims=" %%v in ('python -c "import torch; print(torch.__version__.partition(chr(43))[0])"') do set "TV=%%v"
for /f "delims=" %%v in ('python -c "import torchvision; print(torchvision.__version__.partition(chr(43))[0])"') do set "TVV=%%v"
echo Installing the CUDA build of torch %TV% / torchvision %TVV% ...
%PIP% install %REINSTALL% --no-deps torch==%TV%+cu128 torchvision==%TVV%+cu128 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())"
goto :eof
