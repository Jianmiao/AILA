@echo off
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul
cd /d E:\ALIA-src
probe_dnnl_mm.exe 4096 256 2048 20
probe_dnnl_mm.exe 4096 1024 128 20
probe_dnnl_mm.exe 8192 512 256 20
exit /b 0
