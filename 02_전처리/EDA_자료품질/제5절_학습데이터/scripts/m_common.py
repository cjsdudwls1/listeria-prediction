"""model 묶음 공통 경로·저장 도우미 (읽기 전용 원천, 쓰기는 report_assets/model 아래만).

표 파일 규칙(11-19 2차 검수 뒤):
- 본문 컬럼은 [A] 표의 컬럼 순서를 따르고, '참고:' 로 시작하는 컬럼은 보고서 표에 넣지 않는 참고 컬럼(모델 컬럼 이름 등)임.
- 같은 이름 .notes.txt 의 첫 부분은 보고서로 옮기는 글, 둘째 부분 [원천·검산] 은 옮기지 않는 글:
  본문 표   = [표 앞 문장]('- ' 문장, 표 앞에 씀) / [표 아래 주석]('*' 한 줄, 단위·집계 기준) / [표 뒤 문장]('- ' 문장 1~4줄)
  문장 근거 = [본문 문장에 쓸 사실]('- ' 문장 — 표로 넣지 않고 이 문장을 그 자리 본문 bullet 로 씀)
  보조      = [보조 자료 주석](넣기로 하면 표 아래 주석으로 씀)
- 보고서로 옮기는 글자열은 polish() 를 거침: '칼럼'→'컬럼', 영문·숫자·닫는 괄호 뒤 조사 붙여 쓰기([A] 꼴 'CatBoost의')."""
from __future__ import annotations
import csv, json, os, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]   # 묶음 뿌리(리스테리아 폴더)

OUT = Path(__file__).resolve().parents[1]
WORK = OUT / "_work"
SRV = WORK / "srv"                      # 서버에서 tar 로 받은 작은 메타 파일(읽기만)
SAMPLES = ROOT / '데이터/results/s0/0-1/apply/samples.parquet'
XLSX = ROOT / '데이터/results/exports/단계별_val_test_지표_20261112.xlsx'
FINAL = SRV / "results/s3/3-0-D-food2/3-0-LSTM"
FONT = r"C:/Windows/Fonts/malgun.ttf"
FONT_B = r"C:/Windows/Fonts/malgunbd.ttf"
TRAIN_END = "2025-06-30"                # 최종 학습 자료 = 기준일 d <= 이 날(5절 모델 개발 쪽 집계 기준)
EVAL_D0, EVAL_D1 = "2025-07-02", "2026-06-30"   # 평가 시료 = 기준일 이 범위(4절 eda t4_09 와 같은 정의)
PLACEHOLDER = "설명 없음 - 확인 필요"    # 출처에 근거가 없는 자리(사용자 규칙). 11-19 3차 검수: 줄표 대신 하이픈 꼴로 통일(vars 묶음도 조립 전에 이 꼴로)

# 조사(긴 것 먼저). 앞이 영문·숫자·닫는 괄호·%·℃·제곱 기호이고 뒤가 경계일 때만 붙임.
_PART = ("이며|이고|이면|이나|이라|이어도|이므로|으로는|으로만|으로|로는|로만|에서는|에서|에는|에도|에만|와는|과는|"
         "까지|부터|보다|이|가|은|는|을|를|의|와|과|로|에|도|임|인")   # '만'은 숫자 뒤에서 '1만'(10,000)으로 읽힐 수 있어 넣지 않음
PARTICLE_RE = re.compile(r"(?<=[A-Za-z0-9\)%℃²³'’\]])[ ]+(" + _PART + r")(?=$|[\s,.·\):;\]])")


def polish(s):
    """보고서로 옮기는 글자열 다듬기: '칼럼'→'컬럼', 영문·숫자 뒤 조사 붙여 쓰기."""
    if not isinstance(s, str):
        return s
    s = s.replace("칼럼", "컬럼")
    return PARTICLE_RE.sub(r"\1", s)


def write_csv(name: str, header: list[str], rows: list[list], foot: list[str] | None = None,
              after: list[str] | None = None, before: list[str] | None = None, src: list[str] | None = None,
              body_facts: bool = False, aux: bool = False, verbatim: bool = False) -> Path:
    """foot = '*' 줄(본문 표는 1줄), after/before = '- ' 문장, body_facts = 문장 근거(첫 부분 = [본문 문장에 쓸 사실]),
    aux = 보조 자료, verbatim = 다른 자료 문구를 그대로 옮긴 표(조사 다듬기를 하지 않음)."""
    pol = (lambda x: x) if verbatim else polish
    keep = [not str(h).startswith("참고:") for h in header]
    hdr = [pol(h) if k else h for h, k in zip(header, keep)]
    body = [[(pol(c) if (i < len(keep) and keep[i]) else c) for i, c in enumerate(r)] for r in rows]
    p = OUT / name
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for r in body:
            w.writerow(r)
    lines = []
    if body_facts:
        if after:
            lines += ["[본문 문장에 쓸 사실] (표로 넣지 않음. 아래 '- ' 문장을 그 자리 본문 bullet 로 씀)"] + [f"- {pol(x)}" for x in after]
        else:
            lines += ["[본문 문장에 쓸 사실] 없음(근거 표 — 값은 다른 항목 문장에 이미 들어 있음, [원천·검산] 첫 줄 참고)"]
    elif aux:
        lines += ["[보조 자료 주석] (본문에 넣지 않는 보조 자료. 넣기로 하면 표 아래 주석으로 씀)"] + [f"* {pol(x)}" for x in (foot or [])]
    else:
        if before:
            lines += ["[표 앞 문장] (표 앞 본문 bullet)"] + [f"- {pol(x)}" for x in before] + [""]
        if foot:
            lines += ["[표 아래 주석] (표 바로 아래 '*' 한 줄: 단위·집계 기준)"] + [f"* {pol(x)}" for x in foot]
        else:
            lines += ["[표 아래 주석] 없음"]
        if after:
            lines += ["", "[표 뒤 문장] (표 다음 본문 bullet)"] + [f"- {pol(x)}" for x in after]
        else:
            lines += ["[표 뒤 문장] 없음"]
    lines += ["", "[원천·검산] (보고서에 옮기지 않음)"] + [f"- {x}" for x in (src or [])]
    p.with_suffix(".notes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def jload(p) -> dict:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt_int(x) -> str:
    return f"{int(x):,}"


def fmt_pct(x, nd=2) -> str:
    return f"{100*x:.{nd}f}%"
