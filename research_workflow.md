# Ising 표현학습 연구 작업 계획

**기준 문서** — [research_design_specification.md](research_design_specification.md) v1.3 (2026-12-09)

**현재 위치** — [원본 데이터 기본 감사](data/metadata/dataset_audit.json)와 작업 01–05 완료. 다음은 작업 06 제공 Train 탐색이다. ISS-001의 본 실험 보류를 해제했다. 모델 학습은 미진행이다.

## 명세와의 정합성 유지 원칙

**이 문서와 모든 구현·설정·실험·분석은 항상 최신 연구 설계 명세와 일치해야 한다.** 연구 조건과 판단 기준은 명세를 우선하며, 이 문서는 실행 순서와 완료 기준을 관리한다.

1. 작업을 시작할 때 명세의 버전, 해당 절과 §16 체크리스트를 읽는다. 아래 작업 번호와 선행 조건을 확인한다.
2. 차이가 있으면 해당 실험을 실행하기 전에 명세에 맞춰 계획·코드·설정·테스트를 수정한다. 명세 자체가 모호하면 관련 결정을 기록하고 영향을 받지 않는 작업부터 진행한다.
3. 연구 설계를 바꾸려면 명세의 개정 절차를 먼저 따른다. 같은 변경 작업에서 이 문서의 기준 버전, 관련 단계, 표본 수, 실행 횟수, 평가 규칙과 영향받는 산출물을 함께 갱신한다. 제안값이나 목표값을 검증된 결과로 기록하지 않는다.
4. 작업을 마칠 때 테스트 결과와 산출물을 확인하고 아래 체크리스트와 명세 §16의 해당 상태를 맞춘다. 이전 실행의 설정과 결과는 보존하고 재실행 필요 여부를 기록한다.
5. 명세 원본은 현재 Git 제외 대상이다. 명세가 없는 환경에서는 최신본을 확보한 뒤 정합성을 확인한다. 본 실험 전에 확정한 설정과 분석 기준은 Git 관리 대상인 `configs/`와 `docs/experiment_protocol.md`에 기록한다.
6. 각 작업 전후 [이슈 로그](docs/issue_log.md)를 확인한다. 발견한 문제와 대응 이력을 같은 작업에서 기록하고, 실험에 영향을 준 경우 실행 기록에 이슈 ID를 연결한다.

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

### 순차 실행 체크리스트

- [x] 01 · 프로젝트 구조와 Python 실행 환경 정리
- [x] 02 · 데이터 미검증 사항 조사 및 대응 정책 결정
- [x] 03 · 스핀 변환과 물리량 구현
- [x] 04 · 물리량 단위 테스트 및 시각적 검증
- [x] 05 · 공통 분할 생성, 해시·중복 검증 및 전처리
- [ ] 06 · 제공 Train 데이터 탐색
- [ ] 07 · Dataset과 DataLoader 구현 및 검증
- [ ] 08 · MLP AE 구현
- [ ] 09 · CNN AE 구현
- [ ] 10 · 모델 구조, 파라미터, gradient 검증
- [ ] 11 · Trainer, 로그 및 체크포인트 구현
- [ ] 12 · 공통 baseline과 선형 probe 구현
- [ ] 13 · 평가 지표 및 가설 집계 구현
- [ ] 14 · Experiment Runner 구현 및 통합 테스트
- [ ] 15 · 파일럿 실행
- [ ] 16 · 파일럿 분석, 공통 예산과 실험 프로토콜 확정
- [ ] 17 · LR 탐색 18회
- [ ] 18 · 조건별 LR 선정 및 저장
- [ ] 19 · 본 실험 18회 및 체크포인트 고정
- [ ] 20 · 최종 latent 추출, 복원 및 probe 평가
- [ ] 21 · 표현 분석과 자화 baseline 민감도 검토
- [ ] 22 · 가설 판단 및 최종 표·그림 생성
- [ ] 23 · 연구 보고서와 재현 절차 검증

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
- 탐색 LR은 0.0003, 0.001, 0.003이며 공통 탐색 seed 17은 제안값이다. 매 epoch Validation 복원 MSE가 가장 낮은 체크포인트를 선택한다. 동률이면 이른 epoch, 후보 간 동률이면 작은 LR을 택한다. Probe 성능으로 AE를 선택하지 않는다.
- 본 실험 seed는 42, 123, 2026이다. 탐색 가중치는 재사용하지 않는다. 30 epoch와 목표 분할 유지 시 탐색·본 실험 합계는 1,080 model-epochs, 151,200 optimizer steps다.

### 평가, 해석과 보고

- Encoder를 고정하고 Train에서만 latent 표준화와 절편 포함 OLS를 적합한다. 거리별로 자화 baseline (u, u², u=|m|), latent-only, 자화+latent를 비교한다. 같은 split의 baseline은 한 번 적합해 공유한다.
- 복원 기준은 샘플별 MSE = 1 − m²이다. 자화 1–5차 다항식 민감도와 온도별·자화 구간별 RMSE 및 표본 수를 보고한다. 선택적 비선형 probe는 기본 실험에서 제외하며 추가 여부는 Test 성능 확인 전에 확정한다.
- 주 지표 I = controlled R² − 자화 baseline R². 네 거리의 I 평균이 Q다. 동일 차원·seed에서 CNN Q − MLP Q를 구하고 세 차원 평균 D_s, 세 seed 평균 순으로 집계한다. 필수 거리에서 SST=0이면 RMSE와 사유를 기록하고 집계 가설은 평가 불가로 표시한다.
- 전체 평균과 세 D_s가 모두 양수이고 CNN 전체 평균 I도 양수이면 탐색적 지지로 판단한다. 전체 평균과 세 D_s가 모두 음수이면 반대 근거다. 나머지는 §11.2에 따라 조건부 결과 또는 근거 부족으로 보고한다. 민감도 분석에서 방향이 바뀌면 명시한다.
- seed별 원값, 대응 차이, 평균과 표본 표준편차를 보고한다. 거리·차원·샘플을 독립 반복으로 세지 않는다. 낮은 성능의 seed도 유지한다. 결론의 범위는 고정 분할에서 전체 AE 구조의 비교로 한정한다.
- 최종 표와 그림에는 Train EDA, 모델 구조와 비용, LR 선정과 학습 곡선, 복원 성능, 거리별 R²·RMSE·I, 차원별 Q와 대응 차이, seed별 결과 및 민감도 진단을 포함한다.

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
- Git에는 코드, 설정, 테스트, 정리한 Notebook, 분할 메타데이터, 요약 결과, 최종 그림 및 연구 기록을 관리한다. 원본·파생 배열, 인덱스, 가중치, latent, 가상환경과 캐시는 제외한다. 실제 분할 인덱스는 별도로 보존한다.
