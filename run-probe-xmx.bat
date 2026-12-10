@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul
cd /d E:\ALIA-src
icx-cl -fsycl -fsycl-targets=spir64_gen -Xs "-device dg2" -O2 -std:c++17 probe_xmx_gemm.cpp -o probe_xmx_gemm.exe > build-probe-xmx.log 2>&1
if errorlevel 1 (
  echo COMPILE_FAIL
  exit /b 1
)
echo COMPILE_OK
probe_xmx_gemm.exe 1024 1024 1024 20
exit /b %ERRORLEVEL%
