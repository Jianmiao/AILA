@echo off
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul
cd /d E:\ALIA-src
probe_dnnl_mm.exe 1024 2048 128 30
probe_dnnl_mm.exe 512 512 256 30
probe_dnnl_mm.exe 4096 4096 4096 5
exit /b 0
