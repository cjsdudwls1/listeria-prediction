# ① 소스코드

- 검증 대상 버전: `리스테리아_v2026-11-09_3-0-LSTM_W60_식품DB갱신전`
- 모델 학습 2026-11-09(학습 서버) · 패키지 정리 2026-11-13

## 1. 실행 위치와 경로 규칙

- 모든 명령은 **이 폴더(`01_소스코드`)에서** 실행합니다. 학습 코드는 `--root`(자료 뿌리)·`--inputs`(결과 뿌리) 아래 상대 경로만 읽으므로, 패키지에서는 `--root ../03_학습검증평가데이터_분할정보/data_root --inputs ../03_학습검증평가데이터_분할정보/inputs_root` 를 주면 학습 때와 같은 파일을 읽습니다(코드 수정 없음).
- 학습 코드는 데이터베이스·네트워크를 쓰지 않습니다. 기관 DB 를 읽는 코드는 원자료 추출용 두 개(`scripts/s0_db_extract.py`, `자료준비_코드/리스테리아ML2/notebook/01_원자료_받기.py`)뿐이며, 접속 정보는 코드에 없고(각각 별도 설정 파일·pgpass 에서 읽음) 패키지에도 넣지 않았습니다.
- 학습 서버: Linux(Ubuntu 24.04) · Python 3.12.3. 검증 스크립트(`검증용/`)는 Windows 11 · Python 3.12.14 에서도 돌려 확인했습니다(`../점검/`).

## 2. 폴더

| 폴더 · 파일 | 내용 |
|---|---|
| `lst/`(35개) · `scripts/`(33개) · `configs/`(51개) · `tests/`(42개) · `pytest.ini` | **단계 3-0 을 돌린 코드 사본 그대로**(학습 서버 `code_frozen/s3_20261109`). `run_meta.json` 의 code_md5 와 같은 코드(아래 '실행 당시 코드와의 차이') |
| `code_md5_실행당시.txt` | 학습 결과 폴더에 함께 저장된 코드 md5(`d2577c144b8f3e877b48aab0a660f8e5`) |
| `단계0_코드사본/<단계>/` | 단계 0 산출물(모델 입력 표)을 만들 때의 코드 사본 6벌. 산출물 폴더마다 저장된 `code_snapshot.tar.gz` 를 푼 것 — 각 단계 `run_meta.json` 의 code_md5 와 같음 |
| `자료준비_코드/리스테리아ML2/...` | 단계 0 이전에 원자료·중간 표를 만든 코드(기관 DB 원자료 받기 01 · 시군구 배정 02 · 시군구 기상 03 · 시군구 토양 04 · 축사 집계 07 · 이전 식품 표 · 생장 범위 표) |
| `검증용/` | 검증 스크립트: `make_file_list.py`(해시 목록과 대조 — 기본, `--write` 는 목록 새로 만들기) · `check_env.py`(환경·코드 md5·입력 md5) · `reproduce_metrics.py`(저장 예측 → 점수, 학습 코드 안 씀) · `predict_sample.py`(저장 모델 → 다시 예측) · `make_split_table.py`(라벨·분할표) · `make_inference_example.py`(저장 평가 예측 → 추론 결과 예시 표) · `compare_tables.py`(다시 만든 표와 값 비교) · `run_low_ram.py`(가용 RAM 15GiB 미만 PC 에서 단계 0 스크립트를 돌릴 때 자원 바닥값만 낮추는 감싸개) · 공통 모듈 `outputs.py`. **결과 파일은 패키지 맨 위 `재현출력/` 아래 실행마다 새 폴더(스크립트 · 장치 · 시각)에만 쓰고**(`--out` 으로 바꿈), 03 · 05 · 06 폴더의 같은 이름 제출본은 읽어서 비교만 함 |
| `run_pipeline.sh` | 검증·재학습 실행 순서(단계: hash · env · tests · metrics · predict · predict_all · s3 · s0, 로그와 결과는 `../재현출력/` — 재학습 결과만 패키지 밖 영문 경로) |

### 주요 모듈(`lst/`)

| 모듈 | 하는 일 |
|---|---|
| `folds.py` · `hassign.py` | 시간 분할(fold 1~3·refit 의 학습 끝 d·채점 T 범위), 학습 행 h 배정(md5 해시), 동점 풀기 순서 |
| `windows.py` · `kweather.py` · `ovweather.py` · `spi.py` · `wxfeat.py` | window [S, E] 계산, 국내·해외 기상 일자료, SPI, 기상 파생(이동평균 차감·생장식·생장 범위·단기 기상) |
| `history.py` · `static_feats.py` | 과거 검사 이력(검출률·검사 수·WOE·불확실성 — 기준일 C 이전 시료만), 식품·토양·친환경·지하수·축사·계절 |
| `registry.py` · `inputs.py` | 입력 칼럼·채널 목록, 입력 조립과 딥러닝 전처리기(표준화·결측 표시·범주 번호표) |
| `models_dl.py` | LSTM 등 딥러닝 구조·학습(조기 종료·결정적 실행)·저장/불러오기 |
| `metrics.py` · `evaluate.py` | PR-AUC(사다리꼴)·구간 가중·판정 기준값·채점, 평가 정답을 고르기 단계에서 못 읽게 막는 장치 |
| `runner.py` · `stage_cli.py` · `stage3.py` · `wiring.py` | 판 실행 틀(fold 3개 + refit 학습 → 예측 → 채점 → 기록), 단계 3-0 판 목록 |
| `config.py` · `resources.py` · `guard.py` · `tracking.py` | 설정 검사·md5 기록, 스레드·메모리 바닥값, 실험 기록(MLflow — 검증 실행에서는 끔) |

## 3. 처리 흐름(이 판)

| 순서 | 코드 | 입력 → 출력(`03_학습검증평가데이터_분할정보/` 기준) |
|---|---|---|
| 0-a 원자료 받기 | `자료준비_코드/.../01_원자료_받기.py`, `scripts/s0_db_extract.py` | 기관 DB → `data_root/리스테리아ML2/data/raw/*`, `.../추출_20261107/*` |
| 0-b 시군구 배정·기상·토양 | `자료준비_코드/.../02_시군구_배정.py` · `03_시군구_기상.py` · `04_시군구_토양.py` | 시료 원본·원자료 → 시료_시군구(미포함)·시군구_대표좌표·시군구_일별_기상·시군구_일별_토양 |
| 0-1 시료 표 | `단계0_코드사본/0-1/scripts/s0_1_samples.py --stage apply` | 시료 원본 + 시군구 배정 + 나라 코드 → `inputs_root/s0/0-1/apply/samples.parquet`(행 처리 RR1~RR8) |
| 0-4 기상 일자료 | `단계0_코드사본/0-4_v2/scripts/s0_4_weather_domestic.py` · `s0_4_weather_overseas.py --db-only` | → `inputs_root/s0/0-4_v2/시군구_일별_기상_0-4_합본.parquet` · `s0/0-4_weather_overseas/해외_나라_일별_기상_1차.parquet` |
| 0-4 SPI | `단계0_코드사본/0-4_spi/scripts/s0_4_spi.py` | → `inputs_root/s0/0-4_spi/SPI_*.parquet` |
| 0-6 고정표 | `단계0_코드사본/0-6_static/scripts/s0_6_static.py` | t_aw_cl(2026-10-26)·축사·면적 → `inputs_root/s0/0-6_static/식품_고정표.parquet` · `축사_L1.parquet` |
| 0-6 결측 표시 목록 | `단계0_코드사본/0-6_missing/scripts/s0_6_missing.py` | → `inputs_root/s0/0-6_missing/missing_lists.json` |
| 1 · 2 window·k·N_ma | `scripts/s1_*.py` · `s2_prep.py`(이 사본에 있음, 결과는 결정 파일 2개만 넣음) | → `inputs_root/s1/1-3/1-3_decision.json` · `s2/2-select/2_prep_selection.json` |
| **3-0 학습·예측·채점** | `scripts/s3_0.py --config configs/s3_0_D.json --variant 3-0-LSTM` | 위 파일 → `02_학습모델파일/3-0-LSTM/*`(모델·전처리기·점수) · 예측값(`05_성능검증_상세자료/예측값/`) |
| 평가 채점 보고 | `scripts/s3_0.py ... --report --reason "…"` | refit 예측 + 평가 정답 → `test_scores.json` · `h_metrics.csv` 평가 행 |

학습 서버에서 돌린 명령(경로만 바꿈):
```bash
cd code_frozen/s3_20261109            # = 이 폴더
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 KERAS_BACKEND=torch
venv/bin/python -I scripts/s3_0.py --root <data> --inputs <results> --out <results>/s3/3-0-D --config configs/s3_0_D.json
```
(딥러닝 7구조를 한 묶음으로 차례로 학습 — `s3_0.py` 머리말: 묶음으로 돌려도 따로 돌릴 때와 결과가 같도록 입력만 공유. 스크립트가 시작할 때 스레드 환경변수를 8 로 다시 맞추므로 `run_meta.json` 에는 8 로 기록됨, 딥러닝 학습 스레드 = n_jobs 4)

## 4. 실행 당시 코드와의 차이

| 파일 | 바꾼 것 | 원본 md5 → 패키지 md5 |
|---|---|---|
| `scripts/s0_db_extract.py`(3-0 사본과 단계 0 사본 6벌 모두) | 머리말 설명 문자열의 기관 DB 이름 1곳을 `<기관 DB>` 로 가림(실행 코드는 그대로 — 접속 정보는 원래도 코드 밖) | `1b652a07198aa27910e53ef8237a56a2` → `51000219f2566384944142d1493b2197` |
| `자료준비_코드/.../01_원자료_받기.py` · `db_conn.py` | 같은 이유로 DB 이름을 `<기관 DB 이름>` 으로 가림(`db_conn.py` 는 접속할 DB 이름 상수 1곳 포함 — 실제로 쓰려면 기관 DB 이름을 넣어야 함). DB 계정을 설명한 문장 1곳씩을 `<계정 설명 가림>` 으로 가림(설명 문자열만) | `d7de986a…` → `15ebeac6…` · `8dc33767…` → `60955407…` |
| `lst/stage4.py` · `scripts/s5_6.py` | 머리말 설명 문자열의 방법 이름 1곳씩을 기법 이름 '연도별 무작위 언더샘플링' 으로 바꿈(실행 코드는 그대로) | `a2e0fd1a…` → `f0fb0a01…` · `ab94b6eb…` → `987d5036…` |
| 그 밖 | 없음(바이트 그대로). `__pycache__` 만 뺌 | - |

- 코드 md5(학습 코드가 쓰는 방식: `lst/`·`scripts/` 의 .py 를 줄바꿈 LF 로 맞춰 파일별 md5 를 이어 해시): 패키지 그대로 `37bde91de2fb9ac50299a27813940fd1`, 설명 문자열만 바꾼 3개 파일(`scripts/s0_db_extract.py` · `lst/stage4.py` · `scripts/s5_6.py`)에 원본 md5(LF 기준 `898cd139…` · `165b2944…` · `ab94b6eb…`)를 넣으면 실행 당시 값 `d2577c144b8f3e877b48aab0a660f8e5` 와 같음 → `검증용/check_env.py` 3번이 확인
- 코드 주석의 `§n`·`부록 A-n`·`B-n` 은 개발 때 실험 계획서의 절 번호입니다(계획서는 넣지 않음). 이 판에 해당하는 정의는 `03_학습검증평가데이터_분할정보/학습데이터_생성과정.md` 에 풀어 적었습니다.
- `scripts/` 에는 이 판 뒤 단계(3-0b·4·5·6·8 등)의 스크립트도 들어 있습니다. 코드 md5 가 폴더 전체로 정해지므로 빼지 않았고, 이 판을 만드는 데 실행된 것은 '처리 흐름' 표의 스크립트뿐입니다.

## 5. 단계 0 다시 만들기(참고 절차)

재현의 기준은 `03_학습검증평가데이터_분할정보/inputs_root/s0/` 의 고정 파일 + md5 입니다. 처음부터 다시 만들 때는 단계마다 **그 단계를 만든 코드 사본**에서 아래 명령을 돌립니다(학습 서버 실행 스크립트 그대로, `<data>` = `../../../03_학습검증평가데이터_분할정보/data_root`, `<R>` = 새 결과 뿌리).

| 단계 | 폴더 | 명령 | 필요한 입력이 패키지에 다 있는가 |
|---|---|---|---|
| 0-1 | `단계0_코드사본/0-1` | `python -I scripts/s0_1_samples.py --stage apply --config configs/s0_1_samples.json --root <data> --out <R>/s0/0-1` | 아니오 — 시료 원본·시료_시군구·시군구 코드 대응표·LIMS 나라 코드 2표 미포함(`03_학습검증평가데이터_분할정보/데이터_출처표.md` C) |
| 0-4 국내 기상 | `단계0_코드사본/0-4_v2` | `python -I scripts/s0_4_weather_domestic.py --root <data> --out <R>/s0/0-4_v2` | 아니오 — 시료_시군구(패키지 미포함) 필요 |
| 0-4 해외 기상 | `단계0_코드사본/0-4_v2` | `python -I scripts/s0_4_weather_overseas.py --root <data> --out <R>/s0/0-4_weather_overseas --db-only` | 예(기록된 입력은 global_weather_info 하나) |
| 0-4 SPI | `단계0_코드사본/0-4_spi` | `python -I scripts/s0_4_spi.py --root <data> --inputs <R> --out <R>/s0/0-4_spi` | 예(`<R>/s0/0-4_v2` 의 대표 좌표·해외 기상이 있어야 함 — 패키지 파일 복사) |
| 0-6 고정표 | `단계0_코드사본/0-6_static` | `python -I scripts/s0_6_static.py --root <data> --inputs <R> --out <R>/s0/0-6_static` | 아니오 — 시료_시군구 필요 |
| 0-6 결측 목록 | `단계0_코드사본/0-6_missing` | `python -I scripts/s0_6_missing.py --root <data> --inputs <R> --out <R>/s0/0-6_missing` | 예(단계 0 산출물 전부 필요 — 패키지 파일 복사) |

- 학습 코드의 자원 바닥값(가용 RAM 15GiB · 디스크 여유 10GiB, `lst/resources.py`) 아래면 스크립트가 스스로 멈춥니다.
- 다시 만든 파일은 md5 를 패키지 파일과 비교합니다. 운영체제·라이브러리 판이 다르면 parquet 파일 바이트가 달라질 수 있어, 값 비교(같은 행·같은 값)로 확인합니다.
- 패키지 정리 때(2026-11-13) 점검 PC 에서 패키지 입력만으로 다시 만든 결과(`bash run_pipeline.sh s0` 와 같은 명령): 지하수·친환경 표는 파일 md5 까지 같음(점검 PC pyarrow 24.0.0 — 두 파일을 쓴 판과 같음), 해외 기상 표는 값이 같음(쓴 pyarrow 판이 달라 md5 만 다름), SPI 표는 빈 값 위치가 같고 값 차이 최대 1.3e-13(감마 모수 표 3.1e-12). 독립 환경 재현(Linux · requirements.txt 의 pyarrow 25.0.1)에서는 SPI 4표가 md5 까지 같고 지하수 · 친환경 · 해외 기상 표는 값이 같았음 — `../점검/단계0_재생성.log`
- `자료준비_코드/` 의 노트북 스크립트(01·02·03·04·07)와 `build_food_db_table.py`·생장 범위 스크립트에는 작업 PC 의 절대 경로가 코드에 적혀 있습니다(개발 당시 그대로 둠). 다른 PC 에서 돌릴 때는 머리 부분의 경로 상수를 `03_학습검증평가데이터_분할정보/data_root/` 기준으로 고쳐야 합니다. 단계 0 코드 사본·외부 지표 스크립트(`build_groundwater.py`·`build_eco_ratio.py`)는 경로를 인자로 받습니다.
