@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul
cd /d E:\ALIA-src
set DNNL_ROOT=C:\Program Files (x86)\Intel\oneAPI\dnnl\latest
icx-cl -fsycl -std:c++17 -O2 probe_dnnl_mm.cpp -I"%DNNL_ROOT%\include" "%DNNL_ROOT%\lib\dnnl.lib" -o probe_dnnl_mm.exe > build-probe-dnnl.log 2>&1
if errorlevel 1 (
  echo COMPILE_FAIL
  exit /b 1
)
echo COMPILE_OK
probe_dnnl_mm.exe 1024 1024 1024 20
exit /b %ERRORLEVEL%
