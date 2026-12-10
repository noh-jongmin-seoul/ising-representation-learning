# Ising 표현학습 연구 작업 계획

**기준 문서** — [research_design_specification.md](research_design_specification.md) v1.3 (2026-12-09)

**현재 위치** — [원본 데이터 기본 감사](data/metadata/dataset_audit.json), 작업 01–22, 보충실험 S01–S04 완료. 작업 23의 [연구보고서](docs/research_report.md)와 저장 결과 재현 검증까지 완료했다.

## 명세와의 정합성 유지 원칙

**이 문서와 모든 구현·설정·실험·분석은 항상 최신 연구 설계 명세와 일치해야 한다.** 연구 조건과 판단 기준은 명세를 우선하며, 이 문서는 실행 순서와 완료 기준을 관리한다.

1. 작업을 시작할 때 명세의 버전, 해당 절과 §16 체크리스트를 읽는다. 아래 작업 번호와 선행 조건을 확인한다.
2. 차이가 있으면 해당 실험을 실행하기 전에 명세에 맞춰 계획·코드·설정·테스트를 수정한다. 명세 자체가 모호하면 관련 결정을 기록하고 영향을 받지 않는 작업부터 진행한다.
3. 연구 설계를 바꾸려면 명세의 개정 절차를 먼저 따른다. 같은 변경 작업에서 이 문서의 기준 버전, 관련 단계, 표본 수, 실행 횟수, 평가 규칙과 영향받는 산출물을 함께 갱신한다. 제안값이나 목표값을 검증된 결과로 기록하지 않는다.
4. 작업을 마칠 때 테스트 결과와 산출물을 확인하고 아래 체크리스트와 명세 §16의 해당 상태를 맞춘다. 이전 실행의 설정과 결과는 보존하고 재실행 필요 여부를 기록한다.
5. 명세 원본은 현재 Git 제외 대상이다. 명세가 없는 환경에서는 최신본을 확보한 뒤 정합성을 확인한다. 본 실험 전에 확정한 설정과 분석 기준은 Git 관리 대상인 `configs/`와 `docs/experiment_protocol.md`에 기록한다.
6. 각 작업 전후 [이슈 로그](docs/issue_log.md)를 확인한다. 발견한 문제와 대응 이력을 같은 작업에서 기록하고, 실험에 영향을 준 경우 실행 기록에 이슈 ID를 연결한다.
7. 구현 작업을 마칠 때마다 아래 항목을 완료 보고에 포함한다.
   - 해당 명세와 워크플로의 완료 기준별 결과를 통과·실패·미실행·미확인으로 표시하고, 실행한 검사나 산출물을 근거로 연결한다.
   - 새로 발견한 이슈가 있는지 명시하고, 해당 단계에 영향을 주는 기존 이슈도 ID와 함께 적는다.
   - 다음 단계의 선행 조건을 충족했는지 밝히고, 남은 검증이나 이슈가 어느 단계에 영향을 주는지 적는다.
   - 다음에 수행할 작업 번호와 내용을 안내한다. 함께 시작할 수 있는 작업과 앞선 작업의 결과가 필요한 작업을 구분하고, 모두 순차 진행이면 순서와 이유를 적는다.

### 현재 이슈가 진행에 미치는 영향

- **05 분할** — 기존 감사의 원본 4개 SHA-256을 먼저 대조한다. 일치하면 진행하고, 변경되면 기존 분할·전처리 결과의 재사용을 멈춘다. 저장 온도별 무작위 분할 700/300과 원본 행 번호의 중복 배정·누락 0건을 검증한다. 동일 배열은 허용한다. 세 분할 쌍의 중복을 각각 기록한다(ISS-001, 003, 004).
- **16 프로토콜 확정 및 19 본 실험** — 작업 16에서 출처·이용 조건과 생성 관련 미확인 사항을 다시 검토한다. 작업 19 전에 원본 4개의 SHA-256을 기존 감사 및 분할 기록과 대조한다. 파일 누락·해시 변경 시 중단한다. 현재 압축본의 공개 MD5 차이는 경고로만 남긴다.
- **20 최종 평가 및 23 보고** — Test 51,000개 전체를 평가한다. 중복 여부별 성능 평가는 생략한다. 중복과 생성상 독립성의 한계를 보고한다(ISS-004, 005).

## 1. 단계별 진행 순서

Phase는 작업 영역이고, 번호 01–23은 한 번에 하나씩 진행할 때의 권장 순서다. 독립적인 구현은 아래 병렬 계획에 따라 앞당길 수 있다.

| Phase | 명세 | 작업 및 완료 기준 |
|---|---|---|
| 0. 환경 구축 | §13 | 폴더, Python 환경, 의존성, 장비, 공통 설정, 난수 관리와 Git 제외 범위를 확인한다. |
| 1. 데이터 검증 | §§3, 7 | 기존 감사를 검토하고 출처·압축 MD5·이용 조건·라벨 불일치·생성 방식·chain·경계조건을 조사한다. 미확인 사항과 중복 대응 정책을 기록한다. |
| 2. 물리량 | §4 | 0/1을 float32 ±1로 변환하고 m, abs(m), C(1,2,4,8)을 계산한다. 두 경계조건에서 균일 배열, checkerboard, 전체 부호 반전, 독립 loop와 벡터화 결과를 검증한다. |
| 3. AE 모델 | §§5–6 | MLP와 CNN 각각 d=4/16/64에서 입출력, 초기화, 파라미터 수, forward/backward 및 유한 gradient를 검사한다. |
| 4. 평가 모듈 | §§10–11 | 합성 데이터로 자화 baseline, latent-only 및 controlled OLS, 표준화, 지표와 가설 집계 함수를 검증한다. |
| 5. 분할·전처리 | §§3–4, 7, 12 | Phase 1의 정책과 Phase 2의 검증을 마친 뒤 공통 인덱스를 생성한다. 소스·해시·실제 개수·분할 간 중복을 기록하고 제공 Train의 물리량을 탐색한다. |
| 6. 데이터 로딩 | §§7–8 | 동일 분할과 배치 순서, 마지막 배치 포함, 학습 외 shuffle 비활성화를 확인한다. |
| 7. 학습·통합 | §§8, 13 | 학습과 검증, 로그, 최적 체크포인트, 중단 복구, 설정 기반 실행을 구현한다. 데이터부터 probe까지 통합 테스트한다. |
| 8. 파일럿 | §12.1, §16 | 두 모델의 시간·메모리·안정성·복구·probe 적합을 확인하고 공통 학습 예산과 분석 규칙을 확정한다. |
| 9. LR 탐색 | §9 | 6조건 × LR 3개를 독립 학습한다. Validation 복원 MSE로 조건별 LR 6개를 선정하고 근거를 저장한다. |
| 10. 본 실험 | §12.2 | 선정된 LR로 6조건 × 학습 seed 3개를 처음부터 학습하고 최적 체크포인트 18개를 고정한다. |
| 11. 최종 평가 | §§7, 10–11 | 고정된 encoder에서 latent를 추출한다. Train에서만 표준화와 회귀를 적합하고 본 실험 18개에 한해 제공 Test 전체를 평가한다. |
| 12. 가설 평가 | §§11, 14 | 거리·차원·seed별 지표와 대응 차이를 집계하고 민감도 분석, 표, 그래프, 예외 사유를 기록한다. |
| 13. 보고서 | §§14–16 | 가설 판단, 반례, 한계, 계산 비용, 재현 절차를 보고하고 명세 체크리스트와 결과를 대조한다. |

### Phase 0 환경 선택

프로젝트 전용 `.venv/`를 사용한다. 설치와 커널 선택 방법은 [README](README.md)를 따른다. Python 버전은 `.python-version`, 패키지 버전은 `requirements.txt`에 고정한다. 가상환경 자체는 Git에서 제외한다.

- [x] 터미널과 실제 Notebook 커널의 `sys.executable`이 프로젝트 `.venv/bin/python`으로 일치한다.
- [x] Python 3.12.6, NumPy 2.4.1, PyTorch 2.11.0을 포함한 환경을 기록하고 패키지 의존성을 검사했다.
- [x] macOS 26.6.2 arm64에서 CPU와 MPS의 float32 순전파·역전파를 확인했다. CUDA는 사용할 수 없다. 검사 시 PyTorch 결정론적 알고리즘 강제 설정은 꺼져 있었다. 실제 실험 설정은 실행별로 기록한다.
- [x] 분할용 NumPy PCG64, CPU 모델 초기화, Train DataLoader의 난수 상태를 분리했다. 합성 인덱스 35,700개로 초기화 크기가 달라도 동일 seed에서 두 epoch의 배치 순서가 각각 일치함을 확인했다. 실제 데이터 로더는 작업 07에서 검증한다.

2026-12-09 · [공통 설정](configs/base.yaml)과 [환경 테스트](tests/test_setup.py)를 추가했다. 프로젝트 가상환경에서 pip check 통과, CPU와 MPS 환경에서 각각 6개 테스트 통과. 장비별로 float32 역전파를 확인했다. 배치 256 기준 합성 데이터는 epoch당 140배치, 마지막 116개였다. 실제 분할 수와 학습 예산은 미확정이다.

### 작업 02–04 검증 기록 (2026-12-09)

- [출처 검토](data/README.md) 및 [검증 기록](data/metadata/dataset_manifest.json) 참조. 재다운로드한 압축본의 네 파일 해시는 일치하나 공개 MD5와 불일치한다. 최초 다운로드 이력과 명시적 이용 조건은 미확인이다. 작업 02 완료 범위는 조사와 정책 결정이다.
- 당시 B안은 완전 정렬 두 종류만 그룹 제약에서 제외했다. 온도별 700/300 달성 가능성을 개수로 검증했다. chain 독립성은 미확인이다. 실제 중복과 해시는 작업 05에서 확인한다.
- [물리량](src/ising/physics/observables.py)은 open을 기본 분석으로 사용한다. 두 경계에서 독립 반복문과 대조하고 [합성 격자](notebooks/01_physics_validation.ipynb)를 시각 검증했다. 제공 Train EDA는 작업 06에 남아 있다. 전체 pytest 13개 통과. 별도 원본 검증은 MD5 불일치로 종료 코드 1을 반환했다.

### 후속 검토 및 작업 05 검증 기록 (2026-12-09)

- [02-A–E 조사와 결정](docs/source_review.md)에서 배포 이력과 생성 단서를 추적하고 A/B를 비교했다. 당시 B안을 채택했고 v1.3에서 A안으로 변경했다. 미확인 사항은 [이슈 로그](docs/issue_log.md)에 남겼다.
- 기존 B안에서 저장 온도 51개 각각 700/300, 총 35,700/15,300 및 Test 전체 51,000개를 확인했다. Train/Validation은 완전 정렬 2종만 공유한다. Train/Test는 674종, Validation/Test는 292종을 공유한다.
- 제공 Train 전체를 원본 순서로 전처리했다. Test는 해시·행 수·전체 인덱스·정확한 중복만 점검했다. 재생성 시 해시 일치, 별도 원시 바이트 중복 계산과 불일치 쌍 수 기반 물리량 대조까지 16개 테스트 통과. 실제 Test 물리량과 모델 성능은 미열람이다.

### v1.2 변경 기록 (2026-12-09)

ISS-001의 원인 조사는 실험을 마친 뒤 여유가 있을 때만 진행한다. 작업 23에서 불일치와 검증 범위를 보고한다. 작업 05의 분할·전처리 결과 및 작업 17·19의 학습 횟수는 유지한다. 이전 검증의 종료 코드 1은 v1.1 당시 기록이다.

### v1.3 변경 기록 (2026-12-09)

작업 05를 [새 정책](data/metadata/split_policy.json)으로 재실행했다. seed 42로 저장 온도별 1,000행을 섞어 앞 300행을 Validation에 배정했다. [현재 분할](data/metadata/split_manifest.json)의 공유 배열은 Train/Validation 325종, Train/Test 762종, Validation/Test 419종이다. 학습 전 변경으로 재학습은 필요 없다. 작업 06부터 새 인덱스를 사용한다. 작업 20·23에서는 중복 여부별 비교를 생략하고 한계를 기술한다.

### 작업 06 · 제공 Train 탐색 (2026-12-09)

- 프로젝트 루트에서 `.venv/bin/python scripts/explore_train.py`로 [온도별 통계](outputs/metrics/train_eda.json), [온도 곡선](outputs/figures/train_temperature.png), [자화와 공간 상관의 관계](outputs/figures/train_relationships.png)를 생성한다. [분석 노트북](notebooks/02_dataset_eda.ipynb)을 새 Ising 커널에서 실행해 집계값과 그림 3개를 확인했다. 개별 스핀 예시는 로컬 실행 시 표시한다.
- v1.3 제공 Train 51,000행에서 저장 온도 51개마다 학습 700행, 검증 300행을 확인했다. 기존 감사 결과와 6개 물리량의 온도별 평균을 대조했다. 두 분할의 평균 절대 자화 차이는 T=2.29에서 최대 0.0264였다.
- 절대 자화와 C(1, 2, 4, 8)의 전체 피어슨 상관은 0.973–0.987이다. 각 변수에서 온도별 평균을 뺀 뒤 모든 행을 모아 계산하면 0.446–0.748이다. 이는 고정 분할의 기술 통계이며, 이후 자화 통제 분석에서는 추가 설명력을 평가한다.

### 작업 07–13 · 구현 검증 (2026-12-09)

- Dataset은 원본과 인덱스의 SHA-256을 확인하고 float32 스핀 배치만 반환한다. 실제 Train/Validation은 140/60배치와 마지막 116/196행을 확인했다. Test 로더는 합성 배열로 200배치와 마지막 56행을 확인했다. Train만 epoch마다 섞으며 초기화와 분리한 난수 생성기를 사용한다.
- [모델 점검 노트북](notebooks/03_model_inspection.ipynb)에서 6개 모델의 형상과 인코더·디코더의 파라미터 수 및 MAC을 확인했다. 합성 격자로 CPU와 MPS의 순전파 및 유한 gradient를 검증했다.
- Trainer는 표본 수 가중 복원 MSE, 최소 Validation MSE 체크포인트와 마지막 완료 epoch 복구를 지원한다. 두 모델의 합성 데이터 CPU 학습에서 연속 실행과 재개의 마지막 가중치와 Validation MSE가 일치했다. MPS에서도 두 모델(d=16)의 2 epoch 연속 실행과 1 epoch 저장 후 재개를 비교했다. 학습·검증 MSE, 마지막 가중치, 최적 체크포인트의 epoch와 가중치가 정확히 일치했다(ISS-008 해결).
- 합성 데이터에서 학습 집합 전용 OLS 적합 및 표준화, 자화 기준과 5차 다항 민감도, 거리별 R²·RMSE, seed별 대응 차이와 정의되지 않는 지표의 처리를 검증했다. 전체 pytest 46개 통과.

### 작업 14 · 실행기 통합 검증

- [실행 명령](scripts/run_experiment.py)은 공통 설정과 실행별 인자를 받아 고정 Train/Validation 분할, 모델, 학습기, probe를 연결한다. 실행별 설정, 분할 기록과 원본 해시, 환경, 손실 및 체크포인트를 기록한다.
- CPU에서 분할마다 40행을 사용해 MLP·CNN의 연속 2 epoch와 1 epoch 후 재개를 대조했다. 손실과 가중치가 일치했고 Train에서 적합한 probe의 Validation 지표와 저장값을 확인했다. MPS에서도 분할마다 128행을 사용해 두 모델의 학습, 재개, probe 저장을 확인했다. 두 검사 모두 잠재 차원 16, 시드 42, 학습률 0.001을 사용했다.
- 전체 테스트 51개가 통과했다. 파일럿 준비와 기록 양식 정리는 병행할 수 있다. 단일 MPS에서 두 모델의 학습 시간을 비교할 때는 순차 실행하고, 작업 16은 두 파일럿 결과를 확인한 뒤 진행한다.

### 작업 15 · 파일럿 실행 (2026-12-09)

- Mac MPS에서 MLP와 CNN을 순차 실행했다. 두 실행 모두 전체 Train 35,700행과 Validation 15,300행, 잠재 차원 16, 학습률 0.001, 배치 256, 학습 시드 42를 사용했다. 각 epoch는 Train 140배치와 Validation 60배치로 구성했다. 5 epoch에서 체크포인트를 저장한 뒤 30 epoch까지 재개했다.
- MLP와 CNN의 첫 5 epoch 평균은 각각 0.550초와 1.052초였다. 배치 종료 시 샘플링한 MPS 드라이버 할당량의 최댓값은 각각 42.8 MiB와 1,111.7 MiB였다. 이 수치는 정확한 순간 최대 메모리나 전체 시스템 메모리를 뜻하지 않는다.
- Validation MSE는 MLP에서 0.521142 → 0.473311 → 0.445460, CNN에서 0.522786 → 0.454021 → 0.442322로 감소했다(1·5·30 epoch). 두 모델 모두 30번째 epoch의 최적 체크포인트를 확인했다. Train에서 적합한 probe 5종은 수치적 rank가 모두 충분했고 Validation 지표가 유한했다.
- 실행 ID는 각각 `pilot_mlp_d16_lr0.001_s42`, `pilot_cnn_d16_lr0.001_s42`다. 실행 로그와 진단은 `outputs/logs/pilot/`과 `outputs/metrics/pilot/`에 있다. 로그의 Git 해시는 실행 당시 HEAD이며 작업 중인 로컬 코드 변경을 포함해 실행했다.

### 작업 16 · 파일럿 분석과 프로토콜 확정 (2026-12-09)

- [실험 프로토콜](docs/experiment_protocol.md)에 공통 배치 256, 30 epoch, 탐색 시드 17과 선정·평가 절차를 기록했다. [파일럿 분석 노트북](notebooks/04_pilot_analysis.ipynb)에서 학습·검증 손실과 시간 곡선을 검토했다. 36회의 순차 학습·검증 시간 추정은 파일럿 조건 기준 약 13.1분이다.
- 작업 17의 후보 18개는 서로 독립적이므로 설정과 검증은 병렬로 준비할 수 있다. 단일 MPS에서는 실행을 순차로 배치한다. 작업 18은 후보별 Validation 결과가 모인 뒤 진행한다.

### 작업 17 · 학습률 탐색 (2026-12-09)

- [탐색 실행기](scripts/run_lr_search.py)로 Mac MPS에서 18개 후보를 순차 실행했다. 전체 Train과 Validation, float32, 학습 시드 17, 배치 256, 실행당 30 epoch를 사용했다. 학습·검증 시간 합계는 374.4초였다.
- [후보별 결과](outputs/metrics/lr_search/candidates.json)와 18개 실행 기록을 대조했다. 각 실행의 손실과 가중치가 유한했고, 최적·최종 체크포인트의 epoch와 손실이 기록과 일치했다. 이 단계에서는 probe와 Test 성능 평가를 사용하지 않았다.
- 작업 18에서 여섯 조건별로 세 후보의 최소 Validation MSE를 비교한다. 현재 탐색 범위의 끝값에서 최소값을 얻은 조건은 범위의 한계도 함께 기록한다.

### 작업 18 · 학습률 선정 및 저장 (2026-12-09)

- 후보 18개를 실행 로그와 대조해 조건별 최저 Validation 복원 MSE를 선정했다. [선정 설정](configs/selected_lr.yaml)에 여섯 학습률과 근거를 저장했다. [비교표](docs/experiment_protocol.md#작업-18--학습률-선정)와 동률 처리 및 누락 후보 검증을 확인했다.
- 네 조건이 탐색 범위의 끝값을 선택했다. 학습 실패가 없어 기존 범위를 유지하고 ISS-009에 한계를 기록했다. 작업 19에서는 18개 조건 준비를 병행할 수 있으며, 단일 MPS에서는 학습을 순차 실행한다.

### 작업 19 · 본 실험과 체크포인트 고정 (2026-12-09)

- [본 실험 실행기](scripts/run_main.py)로 원본 4개 및 분할·전처리 파일의 SHA-256을 대조했다. Test 원본과 인덱스 접근은 해시 검사에 한정했다.
- Mac MPS에서 선정 학습률과 시드 42·123·2026으로 18개 모델을 각각 초기화해 순차 학습했다. 공통 배치 256과 실행당 30 epoch를 적용했으며, 학습·검증 시간은 합계 374.4초였다. 540 epoch와 Adam 업데이트 75,600회를 로그와 체크포인트로 대조했다.
- 모든 학습·검증 손실과 모델 가중치가 유한했다. 각 실행에서 Validation MSE가 가장 낮았던 체크포인트를 고정하고 [최적 체크포인트 목록](outputs/metrics/main/checkpoint_manifest.json)에 SHA-256과 설정을 기록했다. 본 실험 학습에서 Test 성능과 probe는 계산하지 않았다.
- 작업 20에서 평가용 데이터 연결과 결과 검증 준비를 병행한다. 고정된 모델별 latent 추출과 점수 계산은 독립적이며, 공통 자화 기준은 Train 적합 결과를 공유한다.

### 작업 20 · 최종 평가 (2026-12-09)

- [평가 실행기](scripts/evaluate.py)가 원본, 분할, 학습률 설정과 최적 체크포인트 18개의 해시를 먼저 대조했다. [Test 접근 기록](outputs/metrics/final/test_access.json)에 최초 평가 시각과 입력 해시를 저장했다.
- 고정 모델별로 Train·Validation·Test의 잠재표현을 행 순서대로 추출했다. Test의 복원과 잠재표현 계산은 같은 배치에서 encoder 출력을 공유했다. 54개 잠재표현 파일에서 크기, dtype, 유한성, 해시를 확인했다.
- Train에서 두 자화 기준을 한 번 적합해 공유하고, 모델별 probe와 표준화도 Train에서 적합했다. 각 모델에 대해 Test 51,000행의 복원 MSE, 거리별 R²·RMSE와 Incremental R², 온도·절대 자화 구간별 오차를 기록했다. 회귀 설계의 수치적 rank와 점수를 검증했고, 그룹별 표본 수의 합이 51,000행임을 확인했다.
- 모델의 Test 복원 MSE는 0.375964–0.497835, 자화 복원 기준은 0.517831이다. [최종 평가 요약](outputs/metrics/final/summary.json)을 저장했다. 작업 21에서 거리별 결과 해석과 자화 기준 민감도 검토를 병행하고, 작업 22에서 대응 차이와 가설을 판정한다.

### 작업 21 · 표현과 자화 기준 민감도 (2026-12-09)

- [분석 결과](outputs/metrics/representation_analysis.json)에 6조건의 거리별 R²·RMSE·Incremental R², 각 시드의 Q, 2차·5차 자화 기준과 저장 온도·절대 자화 구간별 RMSE 및 표본 수를 기록했다. [분석 노트북](notebooks/06_representation_analysis.ipynb)과 [비교 그림](outputs/figures/representation_sensitivity.png)을 확인했다.
- CNN d=64의 평균 Q는 2차 기준 −94.590476, 5차 기준 −26.148627이었다. 사전 지정된 OLS를 Train에서 재적합해 해당 세 시드의 저장 점수를 재현했다. 동일 Test의 진단에서 2차 통제 회귀의 조건수는 2.32×10⁷–3.53×10⁷였고 C(1) 제곱오차의 99.91% 이상이 실행별 상위 10행에 집중됐다. 원래 모델, 시드, Test 행과 평가 규칙을 유지한다. [ISS-010](docs/issue_log.md#iss-010--cnn-d64-선형-probe-불안정)
- 작업 22의 수치 집계와 그림의 표현 검토를 병행할 수 있다. 최종 가설 판정은 전체 대응 시드 집계와 ISS-010의 해석을 함께 확인한 뒤 기록한다.

### 작업 22 · 가설 판단 및 최종 표·그림

- 전체 18개 모델의 Test 결과를 사전 정의한 기준으로 대응 집계했다. 2차 자화 기준에서 시드별 CNN−MLP 차이는 −6.031, −79.192, −9.387이고 전체 평균은 −31.537, 표본 SD는 41.305다. 5차 기준 전체 평균은 −8.722이고 세 시드가 모두 음수였다. 두 기준 모두 CNN 우세 가설에 반하는 탐색적 근거로 판정했다.
- CNN d=64 OLS 불안정성(ISS-010)이 전체 차이의 크기를 지배한다. MLP d=4 일부 시드의 후반 학습 손실 상승(ISS-012)을 확인했으며, 본 실험 전에 정한 Validation 최적 체크포인트를 그대로 평가했다. [수치 집계](outputs/metrics/hypothesis.json) · [최종 표 노트북](notebooks/07_hypothesis_analysis.ipynb) · [대응 비교](outputs/figures/hypothesis_paired.png) · [학습 곡선](outputs/figures/main_learning_curves.png)
- 후속 재검증에서 독립 QR 풀이와 표본별 잠재표현·물리량 대조를 통과했다. CNN d=64에서는 세 시드 모두 Validation에서도 Q가 크게 하락했다. 작업 23에서 probe의 장치 민감도와 모든 조건을 대상으로 한 Test 전 안정성 점검 누락을 해석 한계로 기록한다(ISS-010, ISS-013).

### 작업 23 · 연구 보고서와 재현 절차 검증

- 2026-12-09 · 보고서 내용 검토를 시작했다. 본 실험 가설 판정, 차원별 격자 복원 오차, OLS 불안정성과 보충실험, 변수 통제 및 데이터 한계의 근거를 대조했다. 명세의 오래된 진행 문구를 정리했다. [ISS-015](docs/issue_log.md#iss-015--연구-명세의-실험-진행-상태-불일치)
- 본문 순서를 도메인 배경·연구 질문, 데이터, 실험 설계·수행, 본 실험 결과, 보충실험, 해석·한계로 확정했다. 부록 검토안에는 데이터 검증·EDA, 모델 구조·비용과 학습 이력, 실행별 성능·민감도와 OLS 진단, 후속 배치 64 파일럿, 재현 절차를 포함한다.
- 보고서는 구조적 귀납적 편향과 제한된 잠재공간에서의 관계적 정보 표현을 상위 연구 질문으로 둔다. 그 질문을 2차원 Ising 스핀 상관의 선형 접근 가능성으로 구체화한다.
- 보고서 결론을 재검토해 16차원의 복원·선형 평가 차이, 탐색적 차원별 경향, 고정 표현의 읽기 방식 민감도를 상위 질문과 연결했다. 전체 구조의 관측 차이와 구조적 요소의 개별 인과 효과에 대한 증거 범위를 명시했다.
- 보고서 원본은 `docs/research_report.md`로 계획한다. 배경의 동일 자화 격자 예시, 실험 흐름도, 차원별 Test 복원 MSE 그림을 준비하고 기존 EDA·시드별 대응 비교·보충 probe 그림을 활용한다. Markdown은 상대 경로로 그림을 참조한다. 각 그림에 비교 대상, 범례와 값의 해석을 설명한다.
- 보고서를 작성하거나 수정할 때 일반 Markdown 미리보기에서 수식과 기호를 확인한다. 보고서 표기와 점검 기준은 [연구 작업 규칙](AGENTS.md)을 따른다.
- 독자가 연구 질문에서 결론까지 따라갈 수 있도록 실험 설계의 선택 이유, 세 단계의 수행 흐름, 주요 결과의 해설과 H1에 대한 답을 보강했다.
- 본문 결과는 잠재표현 z만 사용한 Ridge, 동일 절대자화 그룹 내 Ridge, 사전 OLS 판정 순으로 설명한다. 두 Ridge 지표의 차이를 같은 표에 명시했다. 전체 복원 결과, OLS 계산 예시, 민감도 및 비선형 결과는 부록에서 확인할 수 있다.
- 2026-12-09 · [본문 및 부록 A–E](docs/research_report.md) 작성 완료. 고정 체크포인트 18개와 본문 표를 대조하고 저장 결과의 집계 및 기존 그림을 재생성해 일치를 확인했다. 본문 링크 32개와 그림의 축·범례를 점검했다. 기본 테스트 51개 및 실제 MPS 재개 테스트 2개 통과. 전체 재학습은 이번 검증 범위 밖이며 ISS-002 등 자료·해석 한계는 보고서에 기록했다.

### 순차 실행 체크리스트

- [x] 01 · 프로젝트 구조와 Python 실행 환경 정리
- [x] 02 · 데이터 미검증 사항 조사 및 대응 정책 결정
- [x] 03 · 스핀 변환과 물리량 구현
- [x] 04 · 물리량 단위 테스트 및 시각적 검증
- [x] 05 · 공통 분할 생성, 해시·중복 검증 및 전처리
- [x] 06 · 제공 Train 데이터 탐색
- [x] 07 · Dataset과 DataLoader 구현 및 검증
- [x] 08 · MLP AE 구현
- [x] 09 · CNN AE 구현
- [x] 10 · 모델 구조, 파라미터, gradient 검증
- [x] 11 · Trainer, 로그 및 체크포인트 구현
- [x] 12 · 공통 baseline과 선형 probe 구현
- [x] 13 · 평가 지표 및 가설 집계 구현
- [x] 14 · Experiment Runner 구현 및 통합 테스트
- [x] 15 · 파일럿 실행
- [x] 16 · 파일럿 분석, 공통 예산과 실험 프로토콜 확정
- [x] 17 · LR 탐색 18회
- [x] 18 · 조건별 LR 선정 및 저장
- [x] 19 · 본 실험 18회 및 체크포인트 고정
- [x] 20 · 최종 latent 추출, 복원 및 probe 평가
- [x] 21 · 표현 분석과 자화 baseline 민감도 검토
- [x] 22 · 가설 판단 및 최종 표·그림 생성
- [x] 23 · 연구 보고서와 재현 절차 검증

### 보충실험 · Ridge와 비선형 probe

기존 Test 점수를 본 뒤 계획한 탐색이다. 기본 작업 01–23과 별도로 관리한다. 18개 AE를 고정해 세 종류의 입력으로 Ridge와 비선형 probe를 비교한다. [보충실험 프로토콜](docs/experiment_protocol.md#보충실험--ridge와-비선형-probe) · [실행 설정](configs/nonlinear_probe.yaml)

| 단계 | 상태 | 산출물 및 완료 기준 |
|---|---|---|
| **S01 · 입력 및 실행기 검증** | 완료 | 체크포인트 18개, 잠재표현 54개와 분할의 해시를 대조했다. 배열마다 9개 행을 CPU로 다시 인코딩해 저장 잠재표현과 일치하는지 확인했다. 합성 검증 2개와 Test 배열을 열지 않는 적합 경로를 확인했다. |
| **S02 · 적합과 Validation 진단** | 완료 | Ridge 후보 185개와 비선형 모형 39개의 Validation 기록, 수치 유한성, 선정 순서와 모형 76개의 해시를 확인했다. CNN d=64의 C(1) 상위 10개 행 제곱오차 비중은 Ridge 1.17–1.39%, 비선형 1.51–1.62%였다. [선택 기록](outputs/supplementary_probe/selection.json) |
| **S03 · 전체 Test 탐색 평가** | 완료 | 선택을 고정한 뒤 2026-12-09 14:41 KST에 전체 51,000개를 평가했다. 18개 AE의 거리별 기준·통제·latent-only 지표와 동일 차원·시드의 CNN−MLP 차이를 저장했다. [접근 기록](outputs/supplementary_probe/test_access.json) · [상세 결과](outputs/supplementary_probe/test_results.json) · [기존 OLS](outputs/metrics/final/) |
| **S04 · 해석 및 재현 검증** | 완료 | Ridge 공통 기준 1개와 비선형 시드별 공통 기준 3개, 모든 AE 조건과 대응 시드를 대조했다. 선택을 고정한 전체 Test 평가 및 집계를 재실행해 출력 해시가 일치했고 저장 그림의 양쪽 축을 확인했다. [요약](outputs/supplementary_probe/summary.json) · [그림](outputs/supplementary_probe/paired_probe.png) |

CNN d=64의 평균 Q는 기존 OLS −94.59048, Ridge +0.00418, 비선형 +0.01549였다. 전체 차원·시드의 평균 CNN−MLP 차이는 Ridge −0.00502, 비선형 −0.00043이었다. 비선형 probe 39개 중 20개가 마지막 epoch를 선택했다. 같은 Test를 다시 사용한 탐색 결과다. [이슈 이력](docs/issue_log.md#iss-010--cnn-d64-선형-probe-불안정) · [탐색 범위](docs/issue_log.md#iss-014--보충-probe의-탐색-경계)

완료한 보충실험은 작업 23의 보고서에 탐색 결과로 반영한다.

### 보충실험 · 동일 절대자화에서의 공간 상관

- **S05 · 평가 규칙 고정 및 실행 완료**. 고정된 AE 18개와 Validation에서 선택한 Ridge를 사용했다. 동일 절대자화 그룹 안의 상관 차이를 평가했으며 OLS·비선형 probe와 낮은 자화 구간을 함께 비교했다. [프로토콜](docs/experiment_protocol.md#보충실험--동일-절대자화에서의-공간-상관) · [Test 접근 기록](outputs/matched_magnetization/test_access.json)
- **S06 · 집계 및 해석 완료**. 전체 51,000개를 513개 그룹에 묶어 평가했다. 직접 쌍을 비교한 합성 예제로 그룹 중심화 지표의 일치를 확인했다. 재실행에서 결과·그림·접근 기록의 SHA-256이 일치했다. 기본 테스트 51개 통과, MPS 전용 2개 미실행. Ridge에서 16·64차원은 전체와 낮은 자화 구간 모두 세 seed에서 MLP 점수가 높았다. [실행별 결과](outputs/matched_magnetization/results.json) · [비교 그림](outputs/matched_magnetization/ridge.png)

### 후속 평가 · 가장 큰 스핀 덩어리

- **S07 · 평가 계획 확정**. 최대 덩어리의 스핀 개수를 예측하고, 동일 절대자화 그룹 내 평균 절대 오차로 비교한다. 다음 단계는 덩어리 크기 계산과 지표 검증이며, 두 작업은 병행 가능하다. 고정 표현 평가와 집계는 두 검증을 마친 뒤 시작한다. [실험 계획](docs/experiment_protocol.md#후속-평가--가장-큰-스핀-덩어리)
- **S08 · 구현 및 평가 완료**. 균일 격자, 체커보드, 회전·전체 스핀 반전, 보고서의 64·512스핀 반례를 확인했다. Train 35,700개와 Validation 15,300개에서 Ridge 후보를 비교하고 선택을 고정한 뒤 Test 51,000개를 평가했다. [Validation 선택](outputs/largest_cluster/selection.json) · [Test 접근 기록](outputs/largest_cluster/test_access.json)
- **S09 · 결과 검증 및 별도 기록 완료**. 동일 절대자화 513개 그룹에서 기준 오차는 30.25스핀이고, 모든 고정 표현의 Ridge 오차가 이보다 높았다. 사용자 결정으로 연구보고서에서는 제외하고 이 절과 실험 산출물에 기록한다. Test 재평가에서 결과·그림·선택·접근 기록의 해시가 일치했다. 기본 테스트 51개 통과, MPS 전용 2개 미실행. [결과](outputs/largest_cluster/results.json) · [그림](outputs/largest_cluster/comparison.png)

### 보충실험 · 같은 z 단독 예측값의 두 가지 평가

- **S10 · 재채점 및 보고서 반영 완료**. 고정 Ridge 18개의 전체 R²가 기존 z 단독 결과와 일치함을 확인한 뒤, 같은 예측값을 동일 절대자화 그룹에서도 채점했다. 그룹 내 평균 R²는 18개 모두 음수였다. 재실행 결과·그림·Test 접근 기록이 일치했다. 사전 OLS 판정과 자화와 z를 함께 입력한 분석은 각각 구분해 기록했다. [평가 규칙](docs/experiment_protocol.md#보충실험--같은-z-단독-예측값의-두-가지-평가) · [결과](outputs/latent_ridge_comparison/results.json)

### 독립 확인 평가 · 동일 절대자화 Ridge

- **S11 · 규칙 고정 및 데이터 생성 완료**. 새 모델 점수를 보기 전에 9개 온도와 3,456개 체인, 그룹 내 R², 시드별 가설 판정 규칙을 기록했다. 초기 저온 생성의 진단 실패를 기록하고, heat-bath와 Wolff를 결합한 최종 생성에서 모든 온도의 진단을 통과했다. [계획](docs/experiment_protocol.md#독립-확인-평가--동일-절대자화-ridge) · [최종 생성 진단](outputs/independent_ising/generation.json) · [ISS-017](docs/issue_log.md#iss-017--독립-ising-데이터의-저온-생성-진단-실패)
- **S12 · 고정 표현 평가 완료**. CPU 인코딩과 Ridge 예측을 저장된 Validation 표본 및 예측과 대조했다. 18개 고정 모델로 동일 절대자화 비교를 수행했다. 501개 그룹 중 475개에서 3,430개 격자가 점수에 기여했다. 16·64차원에서 세 seed 모두 MLP가 앞섰고, 세 seed의 전체 대응 차이가 모두 음수였다. [평가 접근 기록](outputs/independent_ising/test_access.json) · [상세 결과](outputs/independent_ising/results.json)
- **S13 · 재현 및 외부 보고서 확인 완료**. 생성 재실행의 원시 바이트 및 평가 재실행 결과의 해시를 대조했다. 기본 테스트 51개 통과, MPS 전용 2개 미실행. 외부용 보고서에 이 평가만 본문 결과로 반영했다. [외부용 원고](docs/research_report_external.md)
- **외부용 원고 범위 변경**. 사용자 결정에 따라 새 격자의 생성과 독립 평가 결과를 원고에서 제외했다. 현재 원고는 제공 Test에서의 동일 절대자화 Ridge 비교(S05–S06)를 탐색 결과로 설명한다. 독립 평가의 생성·평가·재현 기록은 S11–S13에 보존했다.
- **외부용 원고의 최종 비교 변경**. 사용자 결정으로 제공 Train에서 z만으로 적합한 OLS를 제공 Test의 z만으로 평가한 결과를 본문에 사용한다. 외부 원고의 질문은 공간 상관 전체의 선형 예측력으로 맞췄다. 사전 연구 설계의 자화 대비 추가 설명력 평가와 별도 후속 평가 기록은 각 단계에 보존한다. [외부용 원고](docs/research_report_external.md)
- 외부 원고에 시드별 대응표와 거리별 결과표를 추가했다. 가설·방법·도식·결론의 비교 범위와 표의 수치를 저장된 z 단독 OLS 기록에 대조했다.
- **작업 23 외부 원고 수정 · 2026-12-09**. 명세 §§10–11, 16에 맞춰 고정 표현 18개의 Train 표준화 및 z 단독 OLS를 재현하고 전체 Test 51,000개를 채점했다. 주 지표 R²에 절대오차 중앙값을 보조 지표로 병기했다. 거리별 표의 수치는 진단 기록에 보존하고 본문은 시드별 대응표와 그래프로 정리했다. 64차원 CNN의 극단 예측(ISS-010), 시드 수 및 데이터 중복에 따른 해석 한계를 명시했다. [외부 원고](docs/research_report_external.md) · [진단 기록](outputs/metrics/latent_ols_diagnostics.json) · [재현 스크립트](scripts/analyze_external_ols.py)
- **작업 23 외부 원고 해석 보강 · 2026-12-09**. 기존 z 단독 OLS 기록에서 MLP의 시드별 차원 변화, CNN의 R²와 MedAE 차이, 64차원 MLP의 거리별 점수를 대조했다. 공간 상관의 정의를 기준으로 격자 전체의 정렬 정보와 특정 경계 위치·방향을 구분해 논의했다. [외부 원고 4.2절](docs/research_report_external.md#42-표현학습과-물리적-해석)
- **작업 23 외부 원고에 Ridge 후속 결과 반영 · 2026-12-09**. 명세 §10.4와 완료한 S01–S04 범위에서 64차원 z 단독 Ridge 6개를 전체 Test에서 재현했다. OLS 큰 오차 발견, 같은 표현에 대한 Ridge 적용, 결과 해석이 이어지도록 초록·방법·결과·논의를 갱신했다. 64차원 CNN의 거리 1 제곱오차 집중도와 Ridge의 시드별 R²를 그림으로 제시했다. [외부 원고 3.4절](docs/research_report_external.md#34-ridge를-이용한-후속-안정성-점검) · [진단 기록](outputs/metrics/latent_ridge_followup.json) · [재현 스크립트](scripts/analyze_external_ridge.py)
- **작업 23 결과 시각화 · 2026-12-09**. 4·16·64차원과 CNN·MLP, 시드 세 개의 z 단독 OLS 및 Ridge 점수 36개를 회귀별로 시각화했다. 외부 원고에서는 OLS 그림과 요약표를 3.1절에, Ridge 그림과 요약표를 3.4절에 배치했다. [OLS 결과](docs/research_report_external.md#31-ols-전체-결과) · [Ridge 결과](docs/research_report_external.md#34-ridge를-이용한-후속-안정성-점검)
- **작업 23 외부 원고 가독성 개선 · 2026-12-09**. 공간 상관의 계산과 해석을 스핀 쌍 예시로 설명했다. 자화 단서, 구조 요소별 비교, 데이터 중복과 반복 수에 따른 한계를 해당 후속 검증과 연결했다. [외부 원고 4.2–4.3절](docs/research_report_external.md#42-표현학습과-물리적-해석)
- **작업 23 연구 방법 도식 추가 · 2026-12-09**. 사용자 제공 SVG를 외부 원고 2절에 배치했다. 명세 §10 및 외부 원고의 범위에 맞춰 격자 복원, 인코더 고정, z 단독 공간 상관 예측 순서를 대조했다. OLS와 후속 Ridge의 순서, 두 지표의 역할을 캡션에 표시했다. [외부 원고 2절](docs/research_report_external.md#2-연구-방법)
- **작업 23 핵심 수식 추가 · 2026-12-09**. 외부 원고에 예측 대상 C(r)과 주 지표 R²의 계산식을 추가했다. 명세 §§4, 11의 정의와 경계 밖 쌍 제외 및 거리별 Test 평균을 사용하는 계산 구현을 대조했다. [공간 상관](docs/research_report_external.md#22-잠재벡터만-사용한-선형-예측) · [평가 지표](docs/research_report_external.md#23-평가-지표와-비교-단위)
- **작업 23 외부 원고 용어 정리 · 2026-12-09**. 방법을 뜻하는 linear probing과 모델을 뜻하는 linear probe를 구분했다. fitting, checkpoint, baseline 등 용어를 정리하고 수치·수식, 평가 절차와 그림의 정합성을 대조했다. [외부 원고](docs/research_report_external.md)
- **작업 23 외부 원고 문장 교정 · 2026-12-09**. 표와 결과 설명에서 큰 오차가 R²에 미친 영향을 직접 설명하도록 문장을 다듬었다. 4.3절의 중복과 독립성 표기를 분할 기록과 맞췄으며, 수치·수식·그림 링크를 대조했다. [외부 원고](docs/research_report_external.md) · [ISS-005](docs/issue_log.md#iss-005--생성-과정과-표본-독립성-미확인)
- **작업 23 제출용 PDF 작성 · 2026-12-09**. 최신 외부 원고를 바탕으로 첫 페이지 상단에 연구자 노종민을 표기한 A4 6쪽 PDF를 제작했다. 본문과 표는 모노톤으로 정리하고 도식과 그래프 네 개의 색상을 유지했다. 전 페이지를 렌더링해 배치를 검토했고, Markdown의 텍스트·수식·표와 참고문헌 링크를 대조했다. [최종 PDF](output/pdf/ising_research_report.pdf)

재현 명령은 저장소 루트에서 실행한다.

```sh
clang -std=c11 -Wall -Wextra -Werror -O3 scripts/ising_heat_bath.c -o /tmp/ising-heat-bath-independent
/tmp/ising-heat-bath-independent > /tmp/ising-independent-mixed.bin
.venv/bin/python scripts/evaluate_independent_ising.py prepare --raw /tmp/ising-independent-mixed.bin
.venv/bin/python scripts/evaluate_independent_ising.py score
```

### 후속 AE 학습 · 배치 크기 64

- **B01 · 파일럿 완료 (2026-12-09)** — 잠재 차원 16, 시드 42, LR 0.001로 두 모델을 Mac MPS에서 배치 64로 각각 30 epoch 순차 학습했다. 기존과 같은 Train·Validation을 사용했고 실행 ID에 `_b64`를 붙였다. 마지막 체크포인트의 Adam 업데이트 16,740회, 최소 Validation MSE 체크포인트, Train 적합 probe의 Validation 평가를 확인했다. [비교 결과](outputs/metrics/pilot/batch64_comparison.json) · [검증 곡선](outputs/figures/batch64_pilot.png)
- 배치 64에서 8 epoch는 4,464회 업데이트로, 기존 배치 256의 30 epoch에서 수행한 4,200회와 가깝다. 두 시점의 Validation MSE는 MLP 0.446909 대 0.445460, CNN 0.443192 대 0.442322였다. 배치 64의 전체 30 epoch 최저값은 MLP 0.446094(17 epoch)와 CNN 0.441610(20 epoch)였다.
- 최소 8 epoch, 개선폭 0.0001, 대기 5 epoch의 조기 종료를 기록에 모의 적용했다. MLP 20 epoch, CNN 25 epoch에서 멈추고 전체 실행과 같은 최적 체크포인트를 골랐을 것이다. 단일 차원·시드와 기존 학습률로 얻은 결과다. 실제 조기 종료 구현과 전체 조건의 학습률 재탐색은 대기다.
- **다음** — 조기 종료 구현과 학습률 후보 준비는 병행할 수 있다. 재탐색은 종료·복구 검증과 비교 예산 확정 뒤 진행한다. 작업 23은 배치 재학습과 별도로 진행할 수 있다.

## 2. 병렬 작업과 순차 의존성

| 시작 조건 | 병렬로 가능한 작업 | 다음 단계로 넘어가는 조건 |
|---|---|---|
| 공통 설정과 입출력 규격 정의 | 출처 조사, 물리량 구현, MLP·CNN 구현, 합성 데이터 기반 평가 모듈 개발 | 분할에는 데이터 정책과 물리량 검증이 필요하다. 모델과 평가 모듈의 완성을 기다릴 필요는 없다. |
| 모델 인터페이스와 분할 형식 정의 | 임시 입력으로 Trainer 개발, 실제 데이터 분할·EDA·로더 작업, 평가 테스트 | 실제 분할, 두 모델, Trainer, 평가 모듈을 통합 검증한 뒤 파일럿에 진입한다. |
| 파일럿 준비 완료 | 두 모델의 실행은 독립적이다. 단일 장비에서 시간 비교 시 순차 측정을 권장한다. | 양쪽 결과를 확인하고 공통 조건을 확정한다. |
| 설계 확정 | LR 후보 18개는 독립 실행 가능하다. | 조건별 후보 3개의 검증 결과를 비교하고 6개 LR을 확정한다. |
| LR 확정 | 본 실험 18개는 독립 실행 가능하다. | 체크포인트와 평가 규칙을 고정한 뒤 Test 성능을 확인한다. |
| 최종 평가 준비 완료 | 실행별 latent 추출, 거리별 회귀와 오차 진단을 병렬화할 수 있다. | 동일 분할의 공통 baseline을 공유하고 결과 누락을 점검한 뒤 전체 가설을 판단한다. |

실행별 저장 경로와 난수 상태를 분리한다. 단일 GPU/MPS에서는 한 번에 한 학습부터 측정하고 파일럿 결과에 따라 동시 실행 수를 정한다. 구현의 병렬화와 장비에서의 동시 학습은 별도로 판단한다.

## 3. 실험 단계별 확인 기준

### 데이터와 모델

- 제공 Train과 Test 사이에 확인된 964종은 원본 소스 간 동일 배열 수다. 분할 후 Train/Validation, Train/Test, Validation/Test 겹침을 각각 다시 집계한다. 임의 삭제, 자동 중복 제거, 소스 합병, Test 재분할은 금지한다.
- 제공 Train만 온도별 70/30으로 분할한다. seed 42, 목표 35,700/15,300개이며 제공 Test 51,000개는 유지한다. 독립 chain 정보가 있으면 group split을 우선 검토한다. 제약이 충돌하면 §7.1에 따라 대안과 영향을 먼저 제시한다.
- 경계 미확인 시 open 상관함수와 zero padding을 쓴다. 주기 경계 확인 시 periodic 상관함수와 circular padding을 함께 적용한다. 원본 누락 또는 SHA-256 불일치 시 본 실험을 시작하지 않는다.
- 입력은 (B, 1, 32, 32)이다. 온도·상 라벨 및 물리량을 AE 학습에 넣지 않는다. Test는 최종 평가 전 구조·무결성·중복 감사로 접근을 제한하고 이력을 남긴다.
- d=4/16/64 순으로 MLP 전체 파라미터는 297,476/300,560/312,896개, CNN은 310,981/314,065/326,401개가 목표다. Encoder와 Decoder를 따로 집계하고 실행 시간과 가능한 경우 MACs도 보고한다.

### 파일럿, 탐색, 본 실험

- Adam과 복원 MSE를 사용한다. epoch 손실은 샘플 수로 가중한다. 목표 batch 256에서 Train/Validation/Test는 각각 140/60/200배치이며 마지막 116/196/56개를 포함한다. Scheduler와 early stopping은 사용하지 않는다.
- 파일럿은 MLP와 CNN 각각 d=16, LR=0.001로 5 epoch 측정 후 같은 실행을 최대 30 epoch까지 연장한다. Test 성능을 보지 않고 공통 예산을 결정한다. 파일럿과 추가 검증 실행은 기본 36회에서 제외한다.
- 탐색 LR은 0.0003, 0.001, 0.003이며 공통 탐색 seed는 17이다. 매 epoch Validation 복원 MSE가 가장 낮은 체크포인트를 선택한다. 동률이면 이른 epoch, 후보 간 동률이면 작은 LR을 택한다. Probe 성능으로 AE를 선택하지 않는다.
- 본 실험 seed는 42, 123, 2026이다. 탐색 가중치는 재사용하지 않는다. 30 epoch와 목표 분할 유지 시 탐색·본 실험 합계는 1,080 model-epochs, 151,200 optimizer steps다.

### 평가, 해석과 보고

- Encoder를 고정하고 Train에서만 latent 표준화와 절편 포함 OLS를 적합한다. 거리별로 자화 baseline (u, u², u=|m|), latent-only, 자화+latent를 비교한다. 같은 split의 baseline은 한 번 적합해 공유한다.
- 복원 기준은 샘플별 MSE = 1 − m²이다. 자화 1–5차 다항식 민감도와 온도별·자화 구간별 RMSE 및 표본 수를 보고한다. 기본 실험 후의 Ridge와 비선형 probe는 별도 탐색으로 추적한다.
- 주 지표 I = controlled R² − 자화 baseline R². 네 거리의 I 평균이 Q다. 동일 차원·seed에서 CNN Q − MLP Q를 구하고 세 차원 평균 D_s, 세 seed 평균 순으로 집계한다. 필수 거리에서 SST=0이면 RMSE와 사유를 기록하고 집계 가설은 평가 불가로 표시한다.
- 전체 평균과 세 D_s가 모두 양수이고 CNN 전체 평균 I도 양수이면 탐색적 지지로 판단한다. 전체 평균과 세 D_s가 모두 음수이면 반대 근거다. 나머지는 §11.2에 따라 조건부 결과 또는 근거 부족으로 보고한다. 민감도 분석에서 방향이 바뀌면 명시한다.
- seed별 원값, 대응 차이, 평균과 표본 표준편차를 보고한다. 거리·차원·샘플을 독립 반복으로 세지 않는다. 낮은 성능의 seed도 유지한다. 결론의 범위는 고정 분할에서 전체 AE 구조의 비교로 한정한다.
- 최종 표와 그림에는 Train EDA, 모델 구조와 비용, LR 선정과 학습 곡선, 복원 성능, 거리별 R²·RMSE·I, 차원별 Q와 대응 차이, seed별 결과 및 민감도 진단을 포함한다.

### 시각화 완료 기준

- 모든 패널에 X축과 Y축 이름을 각각 표시한다. 축을 공유하거나 그림에 제목과 범례가 있어도 두 축의 이름을 유지한다.
- 물리량은 이름과 기호를 함께 쓰고, 단위가 있으면 단위를 적는다. 격자는 열·행 좌표를 표시한다. 보조 축과 색상 막대에도 측정량과 해당 단위를 명시한다.
- 노트북과 저장한 그림을 실제로 렌더링해 각 패널의 축 이름, 눈금, 범례가 읽히고 잘리거나 겹치지 않는지 확인한 뒤 완료 처리한다.

## 4. 권장 폴더 구조

아래는 목표 구조다. 파일은 해당 작업을 진행할 때 생성한다.

```text
ising-representation-learning/
├── README.md
├── research_design_specification.md
├── research_workflow.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── configs/                 base.yaml, pilot.yaml, lr_search.yaml, selected_lr.yaml, main.yaml
├── data/
│   ├── raw/                 원본 보존
│   ├── processed/           변환 배열과 물리량
│   ├── splits/              소스별 분할 인덱스
│   └── metadata/            dataset_audit.json, dataset_manifest.json, policy_review.json, split_policy.json, split_manifest.json
├── src/ising/
│   ├── data/                preprocessing.py, splits.py, dataset.py, dataloader.py
│   ├── physics/             observables.py
│   ├── models/              mlp_ae.py, cnn_ae.py, initialization.py
│   ├── training/            trainer.py, checkpoint.py, runner.py
│   ├── evaluation/          probes.py, baselines.py, metrics.py, hypothesis.py
│   ├── visualization/       data_plots.py, training_plots.py, result_plots.py
│   └── utils/               config.py, device.py, reproducibility.py, logging.py
├── scripts/                 audit_dataset.py, prepare_data.py, run_pilot.py, run_lr_search.py,
│                            run_main.py, evaluate.py, aggregate_results.py, generate_figures.py
├── notebooks/               단계별 탐색 및 해석
├── tests/                   물리량, 분할, 로더, 모델, 학습, 회귀, 지표 및 통합 테스트
├── outputs/                 checkpoints/, logs/, latents/, metrics/, figures/, tables/
└── docs/                    issue_log.md, source_review.md, experiment_protocol.md, experiment_log.md, final_report.md
```

## 5. Python과 Notebook 사용 기준

| 위치 | 용도 |
|---|---|
| `src/ising/*.py` 및 하위 모듈 | 재사용하는 계산, 모델, 학습, 평가, 그래프 함수의 단일 구현 |
| `scripts/*.py` | 설정을 읽어 전처리, 학습, 평가, 최종 표와 그림 생성을 재실행하는 진입점 |
| `tests/*.py` | 정답, 수치 오차, 누출 방지, 재현성 및 복구 자동 검증 |
| `notebooks/*.ipynb` | 기존 함수와 저장 결과를 불러와 중간 결과를 시각적으로 검토하고 해석을 기록 |

| Notebook | 확인할 내용 |
|---|---|
| `01_physics_validation.ipynb` | 기준 격자와 물리량 계산 결과 |
| `02_dataset_eda.ipynb` | 제공 Train 스핀, 온도별 자화와 상관함수 |
| `03_model_inspection.ipynb` | 계층별 shape와 파라미터 |
| `04_pilot_analysis.ipynb` | 학습 안정성, 메모리 및 시간 |
| `05_lr_search_analysis.ipynb` | 후보별 Validation 곡선과 선정 결과 |
| `06_representation_analysis.ipynb` | latent와 probe 성능, 민감도 분석 |
| `07_hypothesis_analysis.ipynb` | 대응 차이, 가설 판단과 한계 |

Notebook에서 원본을 수정하거나 공식 실험을 수동으로 실행하지 않는다. 확정된 계산은 Python 모듈로 옮긴다. 커널을 재시작하고 전체 셀을 순서대로 실행해 결과를 재현할 수 있게 한다.

## 6. 실행별 기록과 Git 관리

- 실행 ID 예시는 `main_mlp_d16_lr0.001_s42`다. 단계, 구조, 차원, LR, seed를 포함하고 재실행 시 기존 결과와 경로를 구분한다.
- `outputs/checkpoints/<stage>/<run_id>/`에 최종 평가용 `best.pt`와 재개용 `last.pt`를 구분한다. 중단 복구에 필요한 optimizer, epoch, RNG 상태를 보존한다.
- `outputs/logs/<stage>/<run_id>/`에 설정, 환경, epoch별 이력, 요약을 남긴다. 데이터·분할 해시, Git commit, 장비, 버전, precision, padding, 실행 시간과 선택 epoch를 포함한다.
- `outputs/latents/<run_id>/`와 `outputs/metrics/<run_id>/`에 표현 배열과 복원·회귀·민감도 결과를 구분한다. 최종 표와 그림은 별도 저장한다.
- 실행기의 Validation probe 진단은 `outputs/metrics/<stage>/<run_id>/validation_probe.json`에 기록한다.
- Git에는 코드, 설정, 테스트, 정리한 Notebook, 분할 메타데이터, 요약 결과, 최종 그림 및 연구 기록을 관리한다. 원본·파생 배열, 인덱스, 가중치, latent, 가상환경과 캐시는 제외한다. 실제 분할 인덱스는 별도로 보존한다.
