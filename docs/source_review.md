# 데이터 출처와 분할 정책 후속 검토

2026-12-09 · 명세 v1.1 · [이슈 로그](issue_log.md) · [측정값](../data/metadata/policy_review.json)

## 02-A · 원 출처와 이용 범위

[QuantumData 소개](https://github.com/quantumdata/docs)와 [Ising 설명](https://github.com/quantumdata/docs/blob/348fafb91b2cb187457faed3fec8ecba0699ec71/ising.md)은 공개 연구 벤치마크의 용도와 라벨 구조를 설명한다. 문서가 예제로 인용한 [Wang](https://arxiv.org/abs/1606.00318), [Carrasquilla와 Melko](https://arxiv.org/abs/1605.01735), [van Nieuwenburg 등](https://arxiv.org/abs/1610.02048)의 논문은 2016년 공개됐다. 이들로부터 2019년 배포 파일의 생성 설정을 특정할 근거를 찾지 못했다. 보고서에는 QuantumData, Ising 32×32, 릴리스 태그, 검증일과 파일 해시를 남기고 방법론 논문은 별도로 인용한다. 명시적 데이터 라이선스와 최초 사용자의 다운로드 이력은 미확인이다. 원본은 재배포하지 않는다.

## 02-B · 체크섬 이력

- [2019-08-08 18:06 UTC 문서 변경](https://github.com/quantumdata/docs/commit/8a65797bee209bdfd0bc4ecd9d62600c65eb9c8c)에서 32×32 MD5가 v0.1-alpha 링크와 함께 등장했다. [현재 자산](https://api.github.com/repos/quantumdata/data/releases/tags/v0.1-ising-npy)은 같은 날 20:15 UTC에 등록됐다. 크기는 8,991,976바이트이며 GitHub digest는 비어 있다.
- [8월 27일 변경](https://github.com/quantumdata/docs/commit/348fafb91b2cb187457faed3fec8ecba0699ec71)에서 링크를 v0.1-ising-npy로 교체하면서 MD5는 유지했다. [공개 태그](https://github.com/quantumdata/data/tags)에서 alpha는 찾지 못했다. 이전 파일의 체크섬이 남았을 가능성이 있으나 당시 파일이 달랐는지는 입증할 수 없다.
- 현재 압축본, gzip 해제 후 tar, 내부 NPY 각각의 MD5 모두 문서값과 다르다. [네 파일의 SHA-256](../data/metadata/dataset_manifest.json)은 로컬과 배포본에서 일치한다. 공개 검색에서 해당 자산에 대한 독립적인 체크섬 확인 자료를 찾지 못했다. v1.1 당시 작업 19를 보류했으나 v1.2에서 해제했다. [ISS-001](issue_log.md)에 따라 실험 후 여유가 있을 때만 원인을 조사한다.

## 02-C · 생성 과정과 경계 진단

[8월 8일 문서](https://github.com/quantumdata/docs/blob/7af8dbf268fd6b413d71f3e21b2a67a446903ff1/ising.md)는 온도당 1,000개, 총 51,000개를 설명하며 Metropolis–Hastings와 Wolff 업데이트를 함께 언급했다. [8월 20일 변경](https://github.com/quantumdata/docs/commit/f2fe836533be4ce26ea0250170d2ed1e0f27c7ee)에서 이 문장이 삭제됐다. 릴리스 게시자의 [2018년 MC.py](https://github.com/DannyKong12/Ising/blob/c9106789dc78974ea9838c9c46991f9f2709d4f8/MC.py)는 주기 경계를 쓰지만 크기 30, 원핫 라벨로 배포 규격과 다르다. 해당 코드의 평형화 횟수나 샘플 간격을 채택하지 않는다.

제공 Train의 5개 온도에서 각 1,000행의 양 축 스핀 곱을 평균했다. 맞은편 끝은 0번과 31번, 거리 16은 0번과 16번, 내부 최근접은 모든 open 인접쌍이다.

| 저장 온도 | 맞은편 끝 | 내부 최근접 | 거리 16 | 파일 순서상 인접 행의 m 상관 |
|---:|---:|---:|---:|---:|
| 1.50 | 0.9739 | 0.9755 | 0.9741 | 0.0348 |
| 2.25 | 0.7330 | 0.7343 | 0.4974 | −0.0092 |
| 2.29 | 0.6875 | 0.6892 | 0.3438 | 0.0140 |
| 3.00 | 0.4168 | 0.4092 | 0.0071 | −0.0319 |
| 3.50 | 0.3373 | 0.3299 | 0.0060 | 0.0162 |

고온에서도 양 끝이 최근접과 비슷해 주기 경계를 시사한다. 생성 기록이 없으므로 명세의 open 상관함수와 zero padding을 유지한다. 파일 순서를 시뮬레이션 시간으로 볼 근거가 없어 인접 행 상관으로 chain 독립성이나 유효 표본 수를 추정하지 않는다.

## 02-D · 정책 비교

`.venv/bin/python scripts/review_policies.py`는 현재 A안만 출력한다. 아래 표는 변경 전 제공 Train 비교 기록이며 두 방식의 재현 코드는 Git 커밋 1bd323f에 보존했다. 각 방법은 PCG64 seed 42에서 시작하며 저장 온도당 700/300을 유지한다. 저온 차이는 저장 온도 1.00–1.50의 11개 조건 각각에서 Train과 Validation 평균의 차이에 절댓값을 취한 뒤 동일 가중 평균한 값이다.

| 지표 | A 행 무작위 | B 완전 정렬만 예외 |
|---|---:|---:|
| 양쪽에 있는 고유 배열 | 325 | 2 |
| 상대편에 일치하는 Train 행 | 2,304 | 1,859 |
| 상대편에 일치하는 Validation 행 | 1,176 | 795 |
| 저온 완전 정렬 비율 차이 | 2.078%p | 0.104%p |
| 저온 절대 자화 차이 | 0.000269 | 0.000170 |
| 저온 부호 포함 자화 차이 | 0.04205 | 0.03555 |
| 저온 C(1) 차이 | 0.000433 | 0.000271 |

C안은 두 완전 정렬 그룹을 모두 Train에 배정해야 해 온도 1.00에서만 최소 703개가 된다. [정원 충돌 근거](../data/README.md)에 따라 제외했다. D안의 자체 생성은 소스 변경과 명세 개정이 필요해 채택하지 않았다.

## 02-E · 당시 결정 (v1.1)

B안을 유지한다. 이 비교는 고정 seed에서의 실행 가능성과 분포 확인이며 성능 비교나 다른 seed에 대한 보장은 아니다. Validation에서 여전히 795행이 Train에 존재하므로 겹침의 영향을 보고한다. 저장 라벨은 그대로 사용한다. 개별 행의 생성 이력, 실제 경계, 독립성, 최초 다운로드 및 이용 조건은 미확인으로 둔다. 최종 평가에서는 전체 Test를 유지하고 사전 지정한 일치 여부별 복원 진단을 병기한다. Test 성능이나 물리량은 이 검토에 사용하지 않았다.

## v1.3 후속 결정

원본 빈도를 유지하면서 구현을 단순화하기 위해 A안을 채택했다. 중복 여부별 복원 진단은 생략한다. [활성 분할과 해석 범위](../data/README.md)를 따른다.
