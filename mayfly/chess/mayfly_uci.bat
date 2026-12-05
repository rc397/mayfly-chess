@echo off
rem the bridge runs an executable, not a script, thats the only reason this file exists
rem nothing here may print to stdout, stdout is the protocol
rem
rem this file needs CRLF line endings. with unix endings cmd.exe misparses it, echo stays on,
rem python never starts and cmd reads the UCI commands off stdin as shell commands
rem
rem VERSION picks the frozen version, VISITS is only used when the caller gives no clock,
rem PYTHON is the interpreter (default python on PATH)

set "VERSION=mayfly_v3.pt"
set "VISITS=400"
set "LOG="
if "%PYTHON%"=="" set "PYTHON=python"

"%PYTHON%" "%~dp0uci.py"
