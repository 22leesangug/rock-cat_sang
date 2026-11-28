@echo off
rem Grain RL pipeline: target library -> PPO training -> evaluation -> plots.
rem Usage:  train-grain.cmd [seed]        (default seed 0; run again with 1, 2 for more seeds)
rem Edit the settings below; everything is written to a new folder under results\.
setlocal
cd /d "%~dp0"

set PY=.venv\Scripts\python.exe
set OM=vendor\openMotor
set FIX=%OM%\test\data\regression\simple\motor.ric
set LIB=results\targets_l1.npz

set SEED=%1
if "%SEED%"=="" set SEED=0

rem Parallel simulator processes: leave a few cores free (9950X = 16 cores / 32 threads).
set WORKERS=14
set STEPS=300000
rem Gaussian blur of the training/selection metric in progress units; 0 = official metric only.
rem scripts\evaluate.py always reports the official (no blur) numbers as well.
set BLUR=0.02
set LIBN=3000

if not exist "%LIB%" (
  echo [1/4] building the L1 target library with the real simulator
  "%PY%" scripts\make_targets.py --source-root %OM% --fixture %FIX% --n %LIBN% --workers %WORKERS% --out %LIB%
  if errorlevel 1 exit /b 1
) else (
  echo [1/4] reusing %LIB%
)

echo [2/4] training PPO, seed %SEED%
"%PY%" scripts\train_ppo.py --source-root %OM% --fixture %FIX% --library %LIB% --n-envs %WORKERS% --total-steps %STEPS% --eval-every 30000 --blur %BLUR% --seed %SEED%
if errorlevel 1 exit /b 1

set RUN=
for /f "delims=" %%d in ('dir /b /ad /o-d "results\ppo-*-s%SEED%" 2^>nul') do if not defined RUN set "RUN=results\%%d"
if not defined RUN (
  echo no training run folder found for seed %SEED%
  exit /b 1
)
echo run folder: %RUN%

echo [3/4] evaluating on unseen test targets (64 per level) with baselines and reachability reference
"%PY%" scripts\evaluate.py --run-dir %RUN% --which best --n-test 64 --workers %WORKERS% --reference-budget 600
if errorlevel 1 exit /b 1

echo [4/4] plotting training curves
"%PY%" scripts\plot_training.py --run-dir %RUN%

echo.
echo Done. Send these files back for analysis:
echo   %RUN%\eval-best\summary.json
echo   %RUN%\eval-best\per_target.csv
echo   %RUN%\val_log.csv
echo   %RUN%\config.json
echo and the pictures %RUN%\training_curves.png, %RUN%\eval-best\improvement_traces.png, %RUN%\eval-best\examples.png
exit /b 0
