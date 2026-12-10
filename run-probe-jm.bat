@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul
cd /d E:\ALIA-src
icx-cl -fsycl -fsycl-targets=spir64_gen -Xs "-device dg2" -O2 -std:c++17 probe_jm_min.cpp -o probe_jm_min.exe > build-probe-jm.log 2>&1
if errorlevel 1 (
  echo COMPILE_FAIL
  exit /b 1
)
echo COMPILE_OK
probe_jm_min.exe
exit /b %ERRORLEVEL%
