# -*- coding: utf-8 -*-
"""aggregate.py — (로컬, 표준 라이브러리만) verify_detail/<판>/ 의 verify.json·metrics_validation.csv 를 모아
verify.csv(판·판정·통과 규칙·항목·cv_scores 값·재채점 값·차이)와 metrics_validation.csv(판마다 쌍·검체 2행)를 runs.json 순서로 씀.
판정은 판 폴더 cv_scores.json 과 check_cv_scores.json 을 여기서 다시 대조해 정함(repredict.py 와 같은 규칙):
  텍스트 같음 / 모든 숫자 차이 ≤1e-9 → 통과. 딥러닝(장치 cuda)은 점수 칸 절대 차이 ≤1e-4 이고 배수(경로에 lift) 칸 상대
  차이 ≤1e-4 이면 '통과(허용 차이)'. 그 밖 → 실패. 서버 verify.json 판정과 다르면 알림.
대조 '실패' 판에 참고 지표(verify_detail/<판>/참고_지표/)가 있으면 metrics_validation_참고_대조실패판.csv 로 따로 모음."""
import csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                  # 리스테리아 폴더
D = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "작업"   # repredict.py 작업 폴더(verify_detail 이 있는 곳)
R = ROOT / "04_본실험" / "결과"                           # 판 폴더(기록 점수)
TUNE = ROOT / "04_본실험" / "결과" / "06_튜닝"
TOL, TOL_DL = 1e-9, 1e-4


def local_vdir(vdir):
    rel = vdir.split("/", 1)[1]                          # 'results/' 떼기
    if rel.startswith("tune_final/"):
        return TUNE / rel.split("/", 1)[1]
    return R / rel


def walk(a, b, path, out):
    """숫자 칸만 (경로, 기록, 다시, 정수 여부) 를 모음; 구조·문자·bool 어긋남은 ('구조', 경로)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            out.append(("구조", path))
        for k in a:
            if k in b:
                walk(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(("구조", path))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            out.append(("구조", path))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        out.append(("수", path, float(a), float(b), isinstance(a, int) and isinstance(b, int)))
    elif a != b:
        out.append(("구조", path))


def judge(vdir_local, check, is_dl):
    old_t = (vdir_local / "cv_scores.json").read_text(encoding="utf-8")
    new_t = check.read_text(encoding="utf-8")
    acc = []
    walk(json.loads(old_t), json.loads(new_t), "", acc)
    struct = [x for x in acc if x[0] == "구조"]
    nums = [x for x in acc if x[0] == "수"]
    max_int = max([abs(o - n) for _, p, o, n, i in nums if i] or [0.0])
    score_abs = max([abs(o - n) for _, p, o, n, i in nums if not i and "lift" not in p] or [0.0])
    lift_rel = max([(abs(o - n) / abs(o) if o else (0.0 if o == n else float("inf")))
                    for _, p, o, n, i in nums if not i and "lift" in p] or [0.0])
    max_float = max([abs(o - n) for _, p, o, n, i in nums if not i] or [0.0])
    if old_t == new_t:
        st, rule = "통과", "텍스트 같음"
    elif not struct and max_int == 0 and max_float <= TOL:
        st, rule = "통과", f"모든 숫자 차이 ≤{TOL:g}"
    elif is_dl and not struct and score_abs <= TOL_DL and lift_rel <= TOL_DL:
        st, rule = "통과(허용 차이)", f"딥러닝: 점수 칸 절대 차이 ≤{TOL_DL:g}, 배수(lift) 칸 상대 차이 ≤{TOL_DL:g}"
    else:
        st, rule = "실패", f"초과(점수 절대 {score_abs:.3g}, lift 상대 {lift_rel:.3g}, 정수 {max_int:g}, 구조 {len(struct)})"
    return st, rule, score_abs, lift_rel, max_int
runs = json.loads((Path(__file__).resolve().parent / "runs.json").read_text(encoding="utf-8"))
order = [r["run"] for r in runs]
vrows, mrows, header = [], [], None
ref_rows, ref_header = [], None
for lab in order:
    vd = D / "verify_detail" / lab
    vj = vd / "verify.json"
    if vj.is_file():
        v = json.loads(vj.read_text(encoding="utf-8"))["verify"]
        rr = next(r for r in runs if r["run"] == lab)
        mode = "채점만(기존 예측)" if rr["mode"] == "score" else "재예측"
        st, rule, sa, lr, mi = judge(local_vdir(rr["vdir"]), vd / "check_cv_scores.json", rr["device"] == "cuda")
        srv = {"차이": "통과(허용 차이)"}.get(v["status"], v["status"])
        if srv != st and not (v["status"] == "실패" and st == "통과(허용 차이)"):   # 옛 절대 규칙 '실패' → 새 규칙 통과는 정상
            print(f"[알림] {lab}: 서버 판정 {v['status']} / 여기 판정 {st}")
        for it in v["items"]:
            vrows.append([lab, mode, st, rule, it["항목"], it["cv_scores"], it["재채점"], it["차이"]])
        vrows.append([lab, mode, st, rule, "점수 칸 최대 절대 차이(lift 제외 실수)", "", "", sa])
        vrows.append([lab, mode, st, rule, "배수(lift) 칸 최대 상대 차이", "", "", lr])
        vrows.append([lab, mode, st, rule, "전체 숫자 칸 최대 차이(정수)", "", "", mi])
        vrows.append([lab, mode, st, rule, "cv_scores.json 텍스트 같음", "", v["text_equal"], ""])
    mc = vd / "metrics_validation.csv"
    rc_ = vd / "참고_지표" / "metrics_validation_참고.csv"     # 대조 '실패' 판: 참고로만 계산한 지표(본 표에 안 넣음)
    if rc_.is_file():
        with open(rc_, encoding="utf-8-sig", newline="") as f:
            rd = list(csv.reader(f))
        ref_header = rd[0]
        ref_rows += rd[1:]
    if mc.is_file():
        with open(mc, encoding="utf-8-sig", newline="") as f:
            rd = list(csv.reader(f))
        header = header or rd[0]
        if rd[0] != header:
            sys.exit(f"{lab}: 지표 칼럼이 다름")
        mrows += rd[1:]
with open(D / "verify.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["판", "방식", "판정", "통과 규칙", "항목", "cv_scores 값", "재채점 값", "차이"])
    w.writerows(vrows)
if header:
    with open(D / "metrics_validation.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(mrows)
if ref_rows:
    with open(D / "metrics_validation_참고_대조실패판.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(ref_header)
        w.writerows(ref_rows)
print("참고(대조 실패) 지표 행", len(ref_rows))
print("verify 판", len({r[0] for r in vrows}), "지표 행", len(mrows))
