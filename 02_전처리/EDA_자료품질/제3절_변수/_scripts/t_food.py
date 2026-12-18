# 제3절 2. 식품·검사 특성 표 - 원천 구성(T3-09), t_aw_cl 원문 해석(T3-10), 값 채우기 규칙별 건수(T3-11), 값 표기 범주(T3-12).
# 식품 특성 표 = 최종 모델(식품 갱신, 0-6_static_v2/식품_고정표.parquet), 시료 = 0-1 시료 표 676,150건 전부.
# 11-19 검수 반영: 시료 출처 표기('식품안전정보원 제공 시료 자료'), 좌표가 국내인 해외 78건 이동·나라 코드 원천, 용어.
# 11-19 2차 검수 반영: 범주 수 = 시료 범주 + 처음 보는 범주 1(번호표·이름표 같은 작업 말 안 씀 - 처음 보는 범주 = 학습 자료에 없던 범주,
# 최종 모델 학습에 없던 범주 수는 dl_preprocessor seen 으로 셈), T3-10 '원문 형식', T3-11b 단위 문구·코드 기준 분포,
# [A] '수분활성도 위험등급 기준' 자리 표 T3-12a(rg_aw_lim·rg_aw_opt_dist 변환 기준) 새로 만듦 - T3-12(값 표기 범주)는 부록 후보.
# 11-19 3차 검수 반영: 처음 보는 범주 수 = 모델 실제 동작(가중치 학습 행 = 학습 자료 중 조기 종료용 (sgg, d) 묶음 10% 를 제외한 행의
# 범주만 seen - lst/models_dl.py CatEmbedding.set_seen(x_cat[tr_idx])) 기준 시군구 2·품목 3단계 8개(서버 model_refit seen 버퍼를
# CPU 로 읽은 _src/model_seen_check.json), 본문 표에서 DB 테이블 이름 뺌('식품코드' 목록), sgg 원천 컬럼(legal_dong_code·addr) 밝힘,
# 식품 pH 띄어 씀, T3-11 비율 소수 2자리(0 이 아닌 작은 값은 '<0.01').
import sys, csv, json
from collections import Counter, defaultdict
import pyarrow.parquet as pq
sys.stdout.reconfigure(encoding="utf-8")
SRC = "../_src/"
OUT = "../tables/"


def w(name, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(OUT + name, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    print("저장", name, len(rows))


smp = pq.read_table("../../../src/results/s0/0-1/apply/samples.parquet",
                    columns=["lims_data_key", "y", "src_route", "sido", "sgg", "p2", "p3", "d", "nation_a3"]).to_pylist()
smp_mv = pq.read_table("../../../src/results/s0/0-1/apply/samples.parquet", columns=["src_route", "rr1_moved", "nation_src"]).to_pylist()
N = len(smp)
assert N == 676150
food = {r["p3"]: r for r in pq.read_table(SRC + "srv/results/s0/0-6_static_v2/식품_고정표.parquet").to_pylist()}
chk = json.load(open(SRC + "srv/results/s0/0-6_static_v2/점검.json", encoding="utf-8"))["FD1"]
pre = json.load(open(SRC + "final_lstm/dl_preprocessor.json", encoding="utf-8"))
ap = json.load(open(SRC + "final_lstm/applied_params_refit.json", encoding="utf-8"))
vocab = pre["vocab"]
seen = pre["seen"]
unseen = {c: len(vocab[c]) - len(set(seen[c]) & set(vocab[c])) for c in ("sido", "sgg", "p2", "p3")}
assert unseen == {"sido": 0, "sgg": 1, "p2": 0, "p3": 7}, unseen   # 학습 자료(d ≤ 2025-06-30)에 아예 없던 범주(dl_preprocessor seen 기준)
# 모델이 실제로 처음 보는 범주(0 벡터)로 보내는 범주 = 가중치 학습 행(조기 종료용 (sgg, d) 묶음 10% 제외)에 없던 범주
ms = json.load(open(SRC + "model_seen_check.json", encoding="utf-8"))
assert ms["fit_info"]["n_rows"] == 585102 and ms["fit_info"]["n_train"] == 526201 and ms["fit_info"]["n_es"] == 58901, ms["fit_info"]
assert {c: (ms[c]["buffer_true"], ms[c]["buffer_len"]) for c in ("sido", "sgg", "p2", "p3")} == {
    "sido": (17, 18), "sgg": (349, 352), "p2": (52, 53), "p3": (213, 222)}
MODEL_OOV = {c: ms[c]["model_unseen_total"] for c in ("sido", "sgg", "p2", "p3")}
ES_ONLY = {c: ms[c]["in_pre_seen_but_not_model"] for c in ("sido", "sgg", "p2", "p3")}
assert {c: len(v) for c, v in MODEL_OOV.items()} == {"sido": 0, "sgg": 2, "p2": 0, "p3": 8}, MODEL_OOV
assert ES_ONLY == {"sido": [], "sgg": ["OVPLW"], "p2": [], "p3": ["C0319070000000"]}, ES_ONLY
assert all(set(vocab[c]) - set(seen[c]) <= set(MODEL_OOV[c]) for c in MODEL_OOV)

# ---------------- T3-09 식품·검사 특성 원천자료 구성
dom = [r for r in smp if r["src_route"] == "domestic"]
ov = [r for r in smp if r["src_route"] == "overseas"]
pos = sum(r["y"] for r in smp)
dmin = min(r["d"] for r in smp); dmax = max(r["d"] for r in smp)
n_p2 = len({r["p2"] for r in smp}); n_p3 = len({r["p3"] for r in smp})
n_sido = len({r["sido"] for r in smp}); n_sgg = len({r["sgg"] for r in smp})
n_sgg_dom = len({r["sgg"] for r in dom}); n_nat = len({r["sgg"] for r in ov})
cs = dict(zip(ap["cat_columns"], ap["cat_sizes"]))
ed = dict(zip(ap["cat_columns"], ap["emb_dims"]))
# 시료 출처 표기 = '식품안전정보원 제공 시료 자료'(사용자 규칙 10-19 - DB 테이블 이름 쓰지 않음, 11-16 양식 대조 T01 행)
SRC_S = "식품안전정보원 제공 시료 자료"
mv = sum(1 for r in smp_mv if r["rr1_moved"])
ns = Counter(r["nation_src"] for r in smp_mv if r["src_route"] == "overseas")
assert mv == 78 and len(ov) == 47564 and len(dom) == 628586, (mv, len(ov), len(dom))
rows = [
    {"구분": "식품분류", "원천정보": "품목 2단계 코드(p2)",
     "원천 컬럼": f"{SRC_S}의 train_prdlst_code 컬럼(품목 코드 이름 = 기관 DB 의 '식품코드' 목록)",
     "주요 내용": f"범주 {n_p2}개('코드없음' 포함) + 처음 보는 범주 1개, 임베딩 {ed['p2']}차원"},
    {"구분": "식품분류", "원천정보": "품목 3단계 코드(p3)",
     "원천 컬럼": f"{SRC_S}의 train_prdlst_code_2 컬럼(품목 코드 이름 = 기관 DB 의 '식품코드' 목록)",
     "주요 내용": f"범주 {n_p3}개('코드없음' 포함) + 처음 보는 범주 1개, 임베딩 {ed['p3']}차원. 식품 특성 표(수분활성도·pH·염도)의 키"},
    {"구분": "생산구분", "원천정보": "국내·해외 구분(src_route)",
     "원천 컬럼": f"{SRC_S}의 src_route 컬럼(값 'domestic'·'overseas') - 해외 행 중 시료 좌표가 국내인 {mv}건을 국내로 옮긴 뒤 값",
     "주요 내용": (f"국내 {len(dom):,}건·해외 {len(ov):,}건(옮기기 전 원 컬럼 값: 국내 {len(dom) - mv:,}·해외 {len(ov) + mv:,}). "
                 f"해외 나라 코드(alpha-3) 원천: mnf_nation_cd {ns['mnf_nation_cd']:,}건·나라 코드가 없어 시료 좌표가 들어 있는 나라로 정한 {ns['coord_inside']}건·"
                 f"import_nation_code {ns['import_nation_code']}건. 딥러닝 입력 src_route01(해외 = 1)")},
    {"구분": "생산정보", "원천정보": "시도(sido)",
     "원천 컬럼": "국내 = 시군구 코드 앞 2자리, 해외 = 'OV' 범주 하나",
     "주요 내용": f"범주 {n_sido}개(국내 {n_sido - 1} + 'OV') + 처음 보는 범주 1개, 임베딩 {ed['sido']}차원"},
    {"구분": "생산정보", "원천정보": "시군구·나라(sgg)",
     "원천 컬럼": (f"국내 = {SRC_S}의 legal_dong_code(법정동 코드 10자리)·addr(주소) 컬럼으로 정한 현재 시군구 코드(5자리) - 해외 행 중 좌표가 국내인 "
                 f"{mv}건은 lat·lon 컬럼 좌표에서 가장 가까운 읍면동·리의 법정동 코드와 addr 로 같은 규칙을 씀, 해외 = 'OV'+나라 alpha-3 결합 코드(예: OVUSA)"),
     "주요 내용": f"범주 {n_sgg}개(국내 시군구 {n_sgg_dom} + 해외 'OV'+alpha-3 결합 코드 {n_nat}개) + 처음 보는 범주 1개, 임베딩 {ed['sgg']}차원. 기상·토양·지역 지표를 붙이는 키"},
    {"구분": "검사정보", "원천정보": "시료 기준일(d)",
     "원천 컬럼": f"{SRC_S}의 mnfctur_de 컬럼 그대로(date_basis 컬럼 값이 제조일·의뢰일·선적일로 섞임)",
     "주요 내용": f"{dmin} ~ {dmax}. 예측 기준일(T) = d − h, 예측 간격 h = 1~60일"},
    {"구분": "검사정보", "원천정보": "검출·불검출(y)",
     "원천 컬럼": f"{SRC_S}의 judge_result 컬럼('검출' = 1, '불검출' = 0)",
     "주요 내용": f"검출 {pos:,}건({pos / N * 100:.2f}%), 불검출 {N - pos:,}건"},
]
w("T3-09_식품검사특성_원천자료_구성.csv", rows)
assert all(cs[c] == len(vocab[c]) + 1 for c in cs) and (n_p2, n_p3, n_sido, n_sgg) == tuple(len(vocab[c]) for c in ("p2", "p3", "sido", "sgg"))

# ---------------- T3-10 t_aw_cl 원문 해석 규칙별 행 수
pr = chk["parse_rules"]
rules_order = ["숫자 그대로", "범위 → 가운데 값", "부등호 → 경계값", "해석 못 함 → 결측", "빈칸"]
lab = {"aw": "수분활성도(aw)", "ph": "식품 pH(ph)", "na": "염도(na)"}
rows = []
for r in rules_order:
    row = {"원문 형식": "빈 값" if r == "빈칸" else r}
    for c in ("aw", "ph", "na"):
        row[f"{lab[c]} 행 수"] = pr[c].get(r, 0)
    row["값 표기(aw_label 등)"] = {"숫자 그대로": "단일값", "범위 → 가운데 값": "중앙", "부등호 → 경계값": "이상·이하·초과·미만(부등호 방향대로)",
                              "해석 못 함 → 결측": "(값 없음)", "빈칸": "(값 없음)"}[r]
    rows.append(row)
tot = {"원문 형식": "합계(식품 특성 원천 테이블, 2026-11-12 갱신, 행 수)"}
for c in ("aw", "ph", "na"):
    tot[f"{lab[c]} 행 수"] = sum(pr[c].values())
tot["값 표기(aw_label 등)"] = ""
rows.append(tot)
w("T3-10_t_aw_cl_원문_해석규칙별_행수.csv", rows)
assert all(v == chk["t_aw_cl_rows"] for k, v in tot.items() if k.endswith("행 수"))

# ---------------- T3-11 값 채우기 규칙별 3단계 코드 수·시료 수
def pct2(n):
    """% 소수 2자리, 0 이 아닌데 0.00 으로 보이는 값은 '<0.01'."""
    v = n / N * 100
    return "<0.01" if 0 < v < 0.005 else f"{v:.2f}"


by = defaultdict(Counter)
for r in smp:
    f = food.get(r["p3"])
    for c in ("aw", "ph", "na"):
        rule = f[f"{c}_rule"] if f else "표에 없는 코드('코드없음')"
        by[(c, rule)]["n"] += 1
        by[(c, rule)]["pos"] += r["y"]
        by[(c, rule)][r["src_route"]] += 1
code_cnt = Counter()
for f in food.values():
    for c in ("aw", "ph", "na"):
        code_cnt[(c, f[f"{c}_rule"])] += 1
RULE_DESC = {"자기값": "그 3단계 코드 자기 값", "하위중앙": "자기 값이 없으면 기관 DB '식품코드' 목록의 상위 품목 코드 관계를 따라 내려간 모든 하위 코드 값의 중앙값",
             "2단계값": "하위 코드 값도 없으면 그 3단계와 짝인 2단계 코드의 자기 값", "결측": "셋 다 없으면 결측",
             "표에 없는 코드('코드없음')": "시료의 3단계 코드가 빈 시료 - 식품 특성 표에 없음, 결측"}
rows = []
for c in ("aw", "ph", "na"):
    for rule in ("자기값", "하위중앙", "2단계값", "결측", "표에 없는 코드('코드없음')"):
        b = by[(c, rule)]
        rows.append({"항목": lab[c], "채우는 순서·규칙": rule, "규칙 설명": RULE_DESC[rule],
                     "3단계 코드 수(표 220개 중)": code_cnt.get((c, rule), 0) if rule != "표에 없는 코드('코드없음')" else "-",
                     "시료 수": b["n"], "시료 비율(%)": pct2(b["n"]), "국내 시료": b["domestic"], "해외 시료": b["overseas"],
                     "검출 시료": b["pos"]})
w("T3-11_식품특성_값채우기규칙별_건수.csv", rows)
for c in ("aw", "ph", "na"):
    assert sum(code_cnt[(c, r)] for r in ("자기값", "하위중앙", "2단계값", "결측")) == 220
    assert sum(by[(c, r)]["n"] for r in RULE_DESC) == N
# 점검 파일과 대조
nan_aw = by[("aw", "결측")]["n"] + by[("aw", "표에 없는 코드('코드없음')")]["n"]
assert nan_aw == chk["missing_rows"]["food_aw"]["nan"], (nan_aw, chk["missing_rows"]["food_aw"])

# ---------------- T3-12 값 표기 범주(aw_label)
labcnt = Counter(); labpos = Counter(); labcode = Counter(f["aw_label"] for f in food.values())
for r in smp:
    f = food.get(r["p3"])
    l = f["aw_label"] if f else None
    labcnt[l] += 1; labpos[l] += r["y"]
MEAN = [("단일값", "원문이 숫자 하나 - 숫자 그대로"), ("중앙", "원문이 범위(a~b) - 가운데 값"),
        ("이상", "원문 '≥a'·'a 이상' - 경계값 a"), ("이하", "원문 '≤a'·'a 이하' - 경계값 a"),
        ("초과", "원문 '>a'·'a 초과' - 경계값 a"), ("미만", "원문 '<a'·'a 미만' - 경계값 a"),
        ("하위중앙", "자기 값이 없어 하위 코드 값의 중앙값을 씀"), ("결측", "수분활성도 값 없음(표 결측·'코드없음') - 모델에 넣을 때 '결측' 범주")]
rows = []
for k, m in MEAN:
    key = None if k == "결측" else k
    rows.append({"값 표기(aw_label)": k, "뜻(값 변환 규칙)": m,
                 "모델 입력 변수": f"aw_label_{k}(0/1 원핫)", "3단계 코드 수(표 220개)": labcode.get(key, 0),
                 "시료 수": labcnt.get(key, 0), "검출 시료": labpos.get(key, 0)})
w("T3-12_수분활성도_값표기범주_aw_label.csv", rows)
assert sum(r["시료 수"] for r in rows) == N

# 식품 값 범위(코드 기준, 점검 파일 그대로)
rc = chk["range_codes"]
rows = []
NA = "설명 없음 - 확인 필요"
for c, nm, unit in (("food_aw", "수분활성도", NA), ("food_ph", "식품 pH", "pH"), ("food_na", "염도", NA)):
    x = rc[c]
    rows.append({"변수명": c, "이름": nm, "단위": unit, "값 있는 3단계 코드 수": x["n"], "코드 기준 최솟값": x["min"], "코드 기준 1%": round(x["p1"], 4),
                 "코드 기준 중앙값": x["p50"], "코드 기준 99%": round(x["p99"], 4), "코드 기준 최댓값": x["max"],
                 "결측 시료 수(676,150건 중)": chk["missing_rows"][c]["nan"], "결측 검출 시료(1,969건 중)": chk["missing_rows"][c]["nan_pos"]})
w("T3-11b_식품특성_값범위와_결측.csv", rows)
# ---------------- T3-12a 수분활성도 생장 범위 변환 기준([A] '수분활성도 위험등급 기준' 자리 - 구분·범위·변환값·의미 꼴)
# 범위·뜻 = 생장범위_정의.csv(rg_aw_lim·rg_aw_opt_dist) 그대로, 경계 = 코드 static_feats.AW_LIM(0.90, 0.997)·AW_OPT 0.97(경계 포함)
import math
defs = {r["칸 이름"]: r for r in csv.DictReader(open(SRC + "srv/데이터/데이터셋/생장범위/생장범위_정의.csv", encoding="utf-8-sig"))}
assert defs["rg_aw_lim"]["범위 값"] == "0.90 ≤ aw ≤ 0.997" and defs["rg_aw_opt_dist"]["계산"] == "|aw − 0.97|"
def _isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))
lim_cnt = Counter(); lim_pos = Counter(); lim_code = Counter()
for f in food.values():
    lim_code["na" if _isnan(f["rg_aw_lim"]) else int(f["rg_aw_lim"])] += 1
for r in smp:
    f = food.get(r["p3"])
    k = "na" if (f is None or _isnan(f["rg_aw_lim"])) else int(f["rg_aw_lim"])
    lim_cnt[k] += 1; lim_pos[k] += r["y"]
assert sum(lim_cnt.values()) == N and lim_cnt["na"] == chk["missing_rows"]["food_aw"]["nan"]
rows = [
    {"구분": "생장 한계 안", "수분활성도(aw) 범위": "0.90 ≤ aw ≤ 0.997", "변환값": "rg_aw_lim = 1",
     "의미": "품목 3단계 대표 수분활성도가 리스테리아 모노사이토제네스 생장 한계 범위 안"},
    {"구분": "생장 한계 밖", "수분활성도(aw) 범위": "aw < 0.90 또는 aw > 0.997", "변환값": "rg_aw_lim = 0",
     "의미": "품목 3단계 대표 수분활성도가 생장 한계 범위 밖"},
    {"구분": "최적값과의 차이", "수분활성도(aw) 범위": "최적값 aw = 0.97(한 점)", "변환값": "rg_aw_opt_dist = |aw − 0.97|",
     "의미": "품목 3단계 대표 수분활성도와 최적값 0.97 의 차이(절댓값)"},
    {"구분": "결측", "수분활성도(aw) 범위": "수분활성도 값 없음", "변환값": "두 변수 모두 결측(0 으로 채우지 않음)",
     "의미": "품목 3단계 대표 수분활성도가 없는 품목('코드없음' 포함)"},
]
w("T3-12a_수분활성도_생장범위_변환기준.csv", rows)
T312A = {"codes": dict(lim_code), "samples": dict(lim_cnt), "pos": dict(lim_pos)}
print("T3-12a 코드 수", dict(lim_code), "시료", dict(lim_cnt), "검출", dict(lim_pos))
json.dump({str(k): v for k, v in T312A.items()}, open(SRC + "t3_12a_counts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print({str(k): dict(v) for k, v in by.items() if k[0] == "aw"})
print(labcnt)
json.dump({"학습 자료에 아예 없던 범주(dl_preprocessor seen)": {c: sorted(set(vocab[c]) - set(seen[c])) for c in vocab},
           "모델이 처음 보는 범주로 보내는 범주(model_refit seen 버퍼)": MODEL_OOV, "조기 종료 묶음에만 있던 범주": ES_ONLY,
           "fit_info": ms["fit_info"]}, open(SRC + "oov_counts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
import re as _re
for _f in ("T3-09_식품검사특성_원천자료_구성.csv", "T3-10_t_aw_cl_원문_해석규칙별_행수.csv", "T3-11_식품특성_값채우기규칙별_건수.csv", "T3-11b_식품특성_값범위와_결측.csv"):
    _t = open(OUT + _f, encoding="utf-8-sig").read()
    assert not _re.search(r"ba_data|t_prdlst_cl|t_aw_cl|hrnk_prdlst|식품pH", _t), _f
