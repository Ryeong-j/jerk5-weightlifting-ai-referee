@echo off
REM === jerk5-service + gsplat CUDA JIT build environment (CUDA 11.8 / MSVC 14.39) ===
REM Usage: env.bat <script.py> [args...]
REM Path overrides (optional):
REM   JERK5_CONDA_ROOT  Miniconda/Anaconda install dir (default: %USERPROFILE%\miniconda3)
REM   JERK5_VCVARS      vcvars64.bat of VS 2022 Build Tools (default: standard install path)
if not defined JERK5_CONDA_ROOT set "JERK5_CONDA_ROOT=%USERPROFILE%\miniconda3"
if not defined JERK5_VCVARS set "JERK5_VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%JERK5_CONDA_ROOT%\Scripts\activate.bat" jerk5-service
call "%JERK5_VCVARS%" -vcvars_ver=14.39 >nul
set "CUDA_HOME=%JERK5_CONDA_ROOT%\envs\jerk5-service"
set "CUDA_PATH=%CUDA_HOME%"
set "NVCC_PREPEND_FLAGS=-DWIN32_LEAN_AND_MEAN -DNOMINMAX"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "TORCH_CUDA_ARCH_LIST=8.9"
set "TORCH_EXTENSIONS_DIR=%~dp0.torch_ext"
python %*
