@echo off
chcp 65001
set "PYTHONIOENCODING=utf-8"
cd %~dp0
set "testsDir=benchmarks\test2_boards/"
set "logFname=runs.log"
set "prev_logFname=runs_prev.log"

cd %testsDir%
del *_SOLVED.txt
ren %logFname% %prev_logFname%
cd %~dp0

echo.>%testsDir%%logFname%
for /r "%testsDir%" %%t in (*.txt) do (
    echo Решение "%%~nxt" ...
    echo ------------------------------------------------------------------------------>> %testsDir%%logFname%
    echo                          vvv Решение %%~nxt vvv>> %testsDir%%logFname%
    echo.>> %testsDir%%logFname%
    python tools/methods.py "%%~ft" --force -t 4300 >> %testsDir%%logFname%
)