# rock-cat — 실제 openMotor 학습 시간 검증

## 목적

이번 브랜치의 중심 실험은 **실제 openMotor 계산을 Python에서 호출해 학습 루프의 처리 시간을 실측**하는 것입니다. 가상의 지연시간은 실제 openMotor 벤치마크에 사용하지 않습니다.

이 프로젝트에는 두 가지 종류의 실험이 있습니다.

| 실험 | 실제 openMotor 사용 | 의미 |
| --- | --- | --- |
| 고정 사례 직접 호출 | 예 | Motor 객체 생성, 시뮬레이션 실행, 결과 추출 시간 |
| 고정 사례 별도 프로세스 왕복 | 예 | 고정 입력 JSON 전달, 결과 배열 JSON 반환의 전체 시간 |
| PPO + Gymnasium 고정 사례 | 예 | PPO 정책 실행 + 각 스텝의 실제 시뮬레이션 처리량 |
| 종전 Pendulum PPO/월드모델 | 아니요 | 신경망 학습 비용을 별도로 참고 |
| 인위적 지연 시험 | 아니요 | 과거 참고용이며 실제 성능 검증에서 제외 |

**중요:** 실제 openMotor를 사용하는 계측은 공식 테스트 사례의 **입력을 변경하지 않습니다**. PPO 에이전트 행동도 모터 설정에 반영하지 않습니다. 따라서 이 작업은 연동 및 **실행 시간 검증**이며, 형상 최적화나 PPO 학습 수렴 검증은 아닙니다.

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
git switch world-model-poc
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

## 종전 PPO/월드모델 실험 (참고용)

기존 world_model_poc.py, benchmark_training.py는 Gymnasium의 Pendulum-v1 환경입니다. 별도의 모델 학습 비용을 참고할 수 있지만 실제 openMotor에 연결된 월드모델은 아닙니다.

~~~powershell
pip install -r requirements.txt
python benchmark_training.py --collect-steps 1000 --model-epochs 10 --ppo-steps 1024 --eval-episodes 3 --repeats 2 --out results/timing
~~~

인위적 지연 옵션(synthetic-delay-ms)은 **openMotor 측정값으로 보고하지 않습니다**.

## GitHub Actions

https://github.com/Gyashu5622/rock-cat/actions

- smoke-test: 일반 PPO/월드모델 기초 검사
- openmotor-fixed-timing: 공식 openMotor를 별도로 체크아웃, Cython 빌드, 실제 고정 해석과 IPC·PPO 처리량 측정
- 완료 후 아티팩트: rock-cat-openmotor-real-timing (openmotor_fixed.json, openmotor_ppo_probe.json)

GitHub Linux CPU 측정값은 Windows PC의 실제 성능과 다릅니다. 각 시스템의 결과를 별도로 기록하세요.

**남은 검증:** 실제 목표 프로파일에 대한 정책 학습·수렴과 월드모델 정확도, 일반화 성능은 현재 계측만으로 증명되지 않습니다.

## 그레인 형상 강화학습 (시뮬레이션 전용)

openMotor 안에서 BATES 스택의 형상 변수를 편집해 목표 추력 곡선에 맞추는 PPO 파이프라인은 [docs/GRAIN_RL.md](docs/GRAIN_RL.md)에 있다.
처음에는 `check-grain.cmd`로 설치·실행을 점검하고, 이어서 `train-grain.cmd`로 본 실행을 한다.
