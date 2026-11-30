@echo off
rem Learned-model pipeline: collect real-simulator data -> surrogate + world model -> PPO practising inside each
rem -> every policy validated and evaluated on the REAL simulator, plus the surrogate-screening baseline.
rem Usage:  train-grain-learned.cmd [seed] [family]     (run check-grain.cmd --with-learned first)
rem Needs results\targets_<family>.npz (made by train-grain.cmd, or built here).
setlocal enabledelayedexpansion
cd /d "%~dp0"

set PY=.venv\Scripts\python.exe
set OM=vendor\openMotor
set FIX=%OM%\test\data\regression\simple\motor.ric
set SEED=%1
if "%SEED%"=="" set SEED=0
set FAMILY=%2
if "%FAMILY%"=="" set FAMILY=bates
set LIB=results\targets_%FAMILY%.npz
set DATA=results\data_%FAMILY%.npz
set SURR=results\surrogate-%FAMILY%
set WM=results\worldmodel-%FAMILY%
set WORKERS=14
set STEPS=300000
set BLUR=0.02
set DEV=cuda

if not exist "%LIB%" (
  echo [0/6] building target library
  "%PY%" scripts\make_targets.py --source-root %OM% --fixture %FIX% --family %FAMILY% --n 3000 --workers %WORKERS% --out %LIB%
  if errorlevel 1 exit /b 1
)
if not exist "%DATA%" (
  echo [1/6] collecting data with the real simulator
  "%PY%" scripts\collect_data.py --source-root %OM% --fixture %FIX% --family %FAMILY% --n-designs 20000 --n-trajectories 600 --library %LIB% --workers %WORKERS% --out %DATA%
  if errorlevel 1 exit /b 1
) else ( echo [1/6] reusing %DATA% )

echo [2/6] training the surrogate
"%PY%" scripts\train_surrogate.py --data %DATA% --out %SURR% --device %DEV%
if errorlevel 1 exit /b 1
echo [3/6] training the world model
"%PY%" scripts\train_worldmodel.py --data %DATA% --out %WM% --surrogate %SURR% --device %DEV%
if errorlevel 1 exit /b 1

for %%K in (surrogate worldmodel) do (
  if "%%K"=="surrogate" (set MODEL=%SURR%) else (set MODEL=%WM%)
  echo [4/6] PPO practising in the %%K environment, seed %SEED%
  "%PY%" scripts\train_ppo.py --source-root %OM% --fixture %FIX% --library %LIB% --family %FAMILY% --train-env %%K --model !MODEL! --n-envs 8 --total-steps %STEPS% --eval-every 30000 --blur %BLUR% --seed %SEED% --out-dir results\learned-%%K
  if errorlevel 1 exit /b 1
  set RUN=
  for /f "delims=" %%d in ('dir /b /ad /o-d "results\learned-%%K\ppo-*-s%SEED%" 2^>nul') do if not defined RUN set "RUN=results\learned-%%K\%%d"
  if not defined RUN (
    echo no training run folder found for %%K
    exit /b 1
  )
  echo [5/6] evaluating !RUN! on the REAL simulator, with the surrogate-screening baseline
  "%PY%" scripts\evaluate.py --run-dir !RUN! --which best --n-test 64 --workers %WORKERS% --reference-budget 600 --surrogate %SURR%
  if errorlevel 1 exit /b 1
  "%PY%" scripts\plot_training.py --run-dir !RUN!
  if errorlevel 1 exit /b 1
  echo   evaluated: !RUN!\eval-best
)
echo.
echo [6/6] done. Send back: %SURR%\meta.json, %WM%\meta.json, and from both results\learned-* runs:
echo   eval-best\summary.json, eval-best\per_target.csv, val_log.csv, train_log.csv, config.json and the PNG files.
exit /b 0
