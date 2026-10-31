@echo off
chcp 1251
cd %~dp0
set "testsDir=TeacherTests/"
set "logFname=runs.log"

cd %testsDir%
del *_SOLVED.txt
cd %~dp0

echo.>%testsDir%%logFname%
for /r "%testsDir%" %%t in (*.txt) do (
    echo ------------------------------------------------------------------------------>> %testsDir%%logFname%
    echo                          vvv Решение %%~nxt vvv>> %testsDir%%logFname%
    echo.>> %testsDir%%logFname%
    python main.py "%%~ft" --cpu --force >> %testsDir%%logFname%
)