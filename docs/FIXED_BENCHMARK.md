# 고정 입력 벤치마크

## 실제 openMotor 실행 경로

- 공식 저장소: https://github.com/reilleya/openMotor
- 고정한 커밋: dcc7fd62045d55036451b833f60e16a786f4685d
- 사용한 공식 회귀 테스트 파일: test/data/regression/simple/motor.ric
- 라이선스: GPL-3.0. 해당 소스와 사례를 이 저장소에 복사하지 않고 별도 체크아웃합니다.

실행 흐름: 공식 .ric 데이터 로딩 → 매번 동일 데이터 복사 → Motor 객체 구성 → Motor.runSimulation() 호출 → 결과 배열 추출 → 시간 기록.

두 방식 비교:
- **direct**: 같은 Python 프로세스 내부에서 직접 호출. 파일을 한 번 읽고 동일한 입력으로 반복 계산.
- **ipc**: 상주 Python 프로세스에 **고정된 전체 입력**을 전송하고 **전체 결과 배열**을 반환받음. 계산 시간과 왕복 시간을 각각 측정.

두 방식 모두 **실제 openMotor 계산을 수행**합니다. 별도 프로세스 방식의 왕복 시간에서 내부 계산 시간을 뺀 값은 직렬화·파이프·OS 스케줄링까지 포함하며 **순수 네트워크 지연이 아닙니다**.

## Windows PowerShell 설치

Python 3.10 권장. 아래 명령은 rock-cat 프로젝트 루트에서 실행합니다.

~~~powershell
New-Item -Path vendor -ItemType Directory -Force | Out-Null
git clone https://github.com/reilleya/openMotor.git vendor/openMotor
git -C vendor/openMotor checkout dcc7fd62045d55036451b833f60e16a786f4685d

py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel setuptools
pip install numpy==1.24.3 Cython==3.0.11 scipy==1.10.1 scikit-image==0.21.0 scikit-fmm==2023.4.2 PyYAML==6.0.2

Push-Location vendor/openMotor
python setup.py build_ext --inplace
Pop-Location
~~~

설치가 실패한다면 Python 3.10 여부와 C++ 컴파일 환경/라이브러리 설치 로그를 확인합니다.

## 1차: 실제 해석 및 데이터 왕복 시간 측정

~~~powershell
python benchmark_openmotor_fixed.py --source-root vendor/openMotor --fixture vendor/openMotor/test/data/regression/simple/motor.ric --mode both --warmup 1 --repeats 10 --output results/openmotor_fixed.json
~~~

주요 JSON 항목:

| 구간 | 의미 |
| --- | --- |
| direct.measurements_ms.input_copy | 고정 입력 복사 |
| direct.measurements_ms.object_build | 새 Motor 객체 구성 |
| direct.measurements_ms.simulation | 실제 openMotor 해석 |
| direct.measurements_ms.result_extract | 결과 배열 추출 |
| direct.measurements_ms.total | Python 직접 호출 전체 처리 |
| ipc.measurements_ms.roundtrip | 전체 입력 전송 및 결과 수신·파싱 왕복 |
| ipc.measurements_ms.roundtrip_minus_compute | 파이프, 직렬화, 스케줄링 등을 포함한 왕복 부가 비용 추정 |
| ipc.worker_startup_s | 상주 프로세스 최초 시작 비용 |

평균·중앙값(p50)·p95·최대값을 기록합니다. 입력이 동일할 때 결과가 반복적으로 일치하는지도 검사합니다.

## 2차: PPO 학습 루프에서 실제 시뮬레이터 처리량 측정

~~~powershell
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install gymnasium==1.0.0 stable-baselines3==2.4.1

python probe_openmotor_ppo.py --source-root vendor/openMotor --fixture vendor/openMotor/test/data/regression/simple/motor.ric --steps 128 --output results/openmotor_ppo_probe.json
~~~

매 Gymnasium 스텝에서 실제 openMotor를 호출하고, PPO의 rollout·정책 업데이트 및 시뮬레이터의 데이터 처리 비용을 기록합니다.

**주의:** 에이전트 행동을 의도적으로 무시하는 고정 사례이므로 학습 성능이나 수렴에 대한 근거는 아닙니다. 계산 시간이 어느 단계에서 발생하는지만 검사할 수 있습니다.
