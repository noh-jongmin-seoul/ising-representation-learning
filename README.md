# ising-representation-learning
Investigating the effects of architectural inductive bias on relational representation learning in the 2D Ising model.

## 연구 환경

검증 대상은 macOS Apple Silicon과 Python 3.12.6이다. 프로젝트 루트에서 기존 환경을 활성화한다.

```sh
source .venv/bin/activate
```

새로 설치할 때는 `.python-version`에 지정된 Python 3.12.6으로 다음 명령을 실행한다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
python -m ipykernel install --sys-prefix --name ising --display-name "Python (Ising)"
```

Notebook에서는 프로젝트의 `.venv/bin/python` 또는 해당 환경의 **Python (Ising)** 커널을 선택한다. 터미널과 Notebook에서 각각 `import sys; print(sys.executable)`을 실행해 같은 경로인지 확인한다. 커널은 가상환경 내부에만 등록된다.

기존 환경에서 처음 프로젝트 패키지를 등록할 때도 저장소 루트에서 `.venv/bin/python -m pip install --no-build-isolation --no-deps -e .`을 실행한다. 등록 후 `.venv/bin/python -m pytest -q`로 검증한다. 패키지를 변경하면 깨끗한 프로젝트 환경에서 `.venv/bin/python -m pip freeze --exclude-editable > requirements.txt`로 버전을 갱신하고 변경 내역을 확인한다.

## 공통 설정과 재현성

[연구 작업 계획](research_workflow.md)에 따라 `ising.utils.config.load_config()`가 [공통 설정](configs/base.yaml)을 읽는다. [분할 정책](data/metadata/split_policy.json)과 경계 미확인 시의 open 상관함수 및 zero padding을 적용하며 배치 크기와 epoch 수는 파일럿에서 검증한다. `resolve_device("auto")`는 MPS를 사용할 수 있으면 MPS를, 그 외에는 CPU를 선택한다.

- 분할에는 `split_rng(config["split"]["seed"])`로 생성한 NumPy PCG64를 사용한다.
- `with model_init_rng(seed):` 안에서 CPU 모델 생성과 가중치 초기화를 마친 뒤 학습 장비로 옮긴다.
- 학습 실행마다 `loader_rng(seed)`를 한 번 생성해 Train DataLoader의 `generator`로 전달한다. 여러 epoch 동안 유지하며 다른 로더와 공유하지 않는다.
