"""제4절 6.가 표(관계분석 대상 변수 구성·시계열 요약통계 구성)·6.라 Cramér's V 본문 표·변수 목록 보조 표."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import BASE, save_csv  # noqa: E402
import varmeta as vm  # noqa: E402

GROUP_ORDER = ["기온", "강수", "바람", "일조·일사", "지중온도", "토양수분", "대기질"]

# 추가 수치형 71개 — 11-19 2차 검수: 한 칸에 변수 이름을 몰아 적지 않고 행을 나눔([A] 표처럼 한 행에 하나).
#   변수 하나인 변수군(단기 기상·습도·이슬점·식품 특성·토양·지역 지표·축사 밀도)은 변수마다 한 행,
#   생장식 지수·생장 범위·검출 이력은 '지표 하나 × 요약 종류(또는 집계 단위)' 한 행.
#   행마다 (분석 대상 변수, 관계분석용 구성, 그 행에 든 칼럼 목록) — 칼럼 목록으로 개수를 세고 varmeta 와 빠짐없이 대조.
_S2 = "60일 평균·최근 10일 평균"
_S3 = "60일 평균·최근 10일 평균·60일 최댓값"
_U3 = ("p3", "sgg", "u")
STATIC_ROWS = {
    "단기 기상": [("앞 3일 평균기온", "기준점 앞 3일 기준 산출값", ["t3"]),
              ("앞 7일 일교차 평균", "기준점 앞 7일 기준 산출값", ["trange7"]),
              ("2일 전 강수량", "기준점 2일 전 값", ["rain_lag2"]),
              ("앞 25일 평균 강수량", "기준점 앞 25일 기준 산출값", ["rain_mean25"]),
              ("2일 전 평균풍속", "기준점 2일 전 값", ["wind_lag2"]),
              ("2·3일 전 일사량 평균", "기준점 2·3일 전 기준 산출값", ["solar_23"])],
    "습도·이슬점": [("하루 전 상대습도", "기준점 하루 전 값", ["rh1"]),
               ("하루 전 이슬점", "기준점 하루 전 값", ["td1"])],
    "생장식 지수": [("온도 생장 적합도", "60일 평균·최근 10일 평균·60일 합계·0 초과 일수",
                 ["gr1_mean", "gr1_mean10", "gr1_sum", "gr1_npos"]),
                ("최대 성장 속도", _S3, ["gr2_mu_mean", "gr2_mu_mean10", "gr2_mu_max"]),
                ("성장 확률 Scott A 균주", _S3, ["gr2_pscotta_mean", "gr2_pscotta_mean10", "gr2_pscotta_max"]),
                ("성장 확률 L5 균주", _S3, ["gr2_pl5_mean", "gr2_pl5_mean10", "gr2_pl5_max"]),
                ("Listeria spp. 검출확률", _S3, ["gr3_mean", "gr3_mean10", "gr3_max"])],
    "생장 범위": [("최고기온 최적 범위 안 비율", _S2, ["rg_tmax_opt_mean", "rg_tmax_opt_mean10"]),
              ("평균기온 최적 범위까지 거리", _S2, ["rg_tavg_opt_dist_mean", "rg_tavg_opt_dist_mean10"]),
              ("기온 한계 범위 밖 비율", _S2, ["rg_t_out_lim_mean", "rg_t_out_lim_mean10"]),
              ("지중온도 최적 범위 안 비율", _S2, ["rg_soilt_opt_mean", "rg_soilt_opt_mean10"]),
              ("지중온도 한계 범위 안 비율", _S2, ["rg_soilt_lim_mean", "rg_soilt_lim_mean10"]),
              ("지중온도 최적 범위까지 거리", _S2, ["rg_soilt_opt_dist_mean", "rg_soilt_opt_dist_mean10"]),
              ("식품 수분활성도 한계 범위 안", "단일 수치값", ["rg_aw_lim"]),
              ("식품 수분활성도 최적값까지 거리", "단일 수치값", ["rg_aw_opt_dist"]),
              ("식품 pH 한계 범위 안", "단일 수치값", ["rg_ph_lim"]),
              ("식품 pH 최적값까지 거리", "단일 수치값", ["rg_ph_opt_dist"]),
              ("토양 pH 최적 범위 안", "단일 수치값", ["rg_soilph_opt"]),
              ("토양 pH 한계 범위 안", "단일 수치값", ["rg_soilph_lim"]),
              ("토양 pH 최적 범위까지 거리", "단일 수치값", ["rg_soilph_opt_dist"])],
    "검출 이력": [("5년 검출률", "집계 단위 3개", [f"hist_rate5y_{u}_k100" for u in _U3]),
              ("1년 검출률", "집계 단위 3개", [f"hist_rate1y_{u}_k100" for u in _U3]),
              ("5년 로그 검사 수", "집계 단위 3개", [f"hist_logn5y_{u}" for u in _U3]),
              ("1년 로그 검사 수", "집계 단위 3개", [f"hist_logn1y_{u}" for u in _U3]),
              ("1년 검출률 불확실성", "집계 단위 3개", [f"hist_unc1y_{u}_k100" for u in _U3]),
              ("WOE", "집계 단위 4개", ["woe_sido", "woe_sgg", "woe_p2", "woe_p3"])],
    "식품 특성": [("식품 수분활성도", "품목 3단계 단일 수치값", ["food_aw"]),
              ("식품 pH", "품목 3단계 단일 수치값", ["food_ph"]),
              ("식품 염도", "품목 3단계 단일 수치값", ["food_na"])],
    "토양": [("토양 pH", "예측 기준일 전 3년 토양검정 중앙값(해외는 나라 값)", ["soil_ph"]),
           ("토양 유기물", "예측 기준일 전 3년 토양검정 중앙값", ["soil_om"]),
           ("토양 유효인산", "예측 기준일 전 3년 토양검정 중앙값", ["soil_vldpha"])],
    "지역 지표": [("친환경 인증 면적 비율", "최근 5개 자료연도 평균", ["eco_ratio"]),
              ("지하수 정기수질검사 적합률", "최근 5개 자료연도 평균", ["gw_pass_rate"])],
    "축사 밀도": [("축사 밀도", "단일 수치값", ["L1"])],
}


def comp_table():
    rows = []
    n_ts = 0
    by_grp: dict = {}
    for ch in vm.WEATHER19:
        by_grp.setdefault(vm.WEATHER_GROUP[ch], []).append(ch)
    for g in GROUP_ORDER:
        for ch in by_grp[g]:
            k = 7 if ch in vm.CUM else 6
            n_ts += k
            rows.append({"변수유형": "수치형", "변수군": g, "분석 대상 변수": vm.channel_ko(ch),
                         "관계분석용 구성": "60일 시계열 요약통계 6종" + (" + 합계" if ch in vm.CUM else ""), "변수 수": k})
    for ch in vm.WEATHER19:
        n_ts += 6
        rows.append({"변수유형": "수치형", "변수군": "이동평균 차감", "분석 대상 변수": vm.channel_ko(ch + "_anom7"),
                     "관계분석용 구성": "60일 시계열 요약통계 6종", "변수 수": 6})
    for ch in ("spi3", "spi6"):
        n_ts += 6
        rows.append({"변수유형": "수치형", "변수군": "표준강수지수", "분석 대상 변수": vm.channel_ko(ch),
                     "관계분석용 구성": "60일 시계열 요약통계 6종", "변수 수": 6})
    rows.append({"변수유형": "시계열 요약변수 소계", "변수군": "", "분석 대상 변수": "40종",
                 "관계분석용 구성": "40종 × 요약통계 6종 + 누적 3종 합계", "변수 수": n_ts})
    fam: dict = {}
    for c, (ko, f, _) in vm.STATIC.items():
        fam.setdefault(f, []).append(c)
    n_st = 0
    seen: list = []
    for f in vm.STATIC_ORDER_FAMILY:
        for name, how, cols in STATIC_ROWS[f]:
            assert all(vm.STATIC[c][1] == f for c in cols), (f, name, cols)   # 칼럼이 그 변수군 것인지
            seen += cols
            n_st += len(cols)
            rows.append({"변수유형": "수치형", "변수군": f, "분석 대상 변수": name,
                         "관계분석용 구성": how, "변수 수": len(cols)})
        # 그 변수군 칼럼을 빠짐없이 한 번씩 담았는지(varmeta 변수 수와 대조)
        assert sorted(c for _, _, cs in STATIC_ROWS[f] for c in cs) == sorted(fam[f]), f
    assert len(seen) == len(set(seen)) == len(vm.STATIC) == 71
    rows.append({"변수유형": "추가 수치형 변수 소계", "변수군": "", "분석 대상 변수": "", "관계분석용 구성": "", "변수 수": n_st})
    rows.append({"변수유형": "수치형 변수 합계", "변수군": "", "분석 대상 변수": "", "관계분석용 구성": "", "변수 수": n_ts + n_st})
    K = vm.CAT_KO
    # 범주형은 변수마다 한 행([A] 표처럼). 범주 구성(17범주 등)은 표 아래 ※(MAP.md 6.가.1)
    cats = [("식품특성", "p2"), ("식품특성", "p3"), ("식품특성", "aw_label"),
            ("지역특성", "sido"), ("지역특성", "sgg"), ("지역특성", "src_route"), ("시기", "season")]
    for g, c in cats:
        rows.append({"변수유형": "범주형", "변수군": g, "분석 대상 변수": K[c], "관계분석용 구성": "범주형 변수", "변수 수": 1})
    rows.append({"변수유형": "범주형 변수 합계", "변수군": "", "분석 대상 변수": "", "관계분석용 구성": "", "변수 수": len(cats)})
    rows.append({"변수유형": "비교변수", "변수군": "검출정보", "분석 대상 변수": "검출·불검출(target)",
                 "관계분석용 구성": "불검출 0·검출 1", "변수 수": "-"})
    assert n_ts == 243 and n_st == 71
    save_csv(pd.DataFrame(rows), "t4_10_관계분석_대상변수_구성.csv")


def stat_table():
    rows = [
        ("평균", "mean", "window 60일", "기간 동안의 전반적인 환경수준"),
        ("표준편차", "std", "window 60일", "기간 내 값의 변동 정도"),
        ("최솟값", "min", "window 60일", "기간 중 가장 낮은 환경조건"),
        ("최댓값", "max", "window 60일", "기간 중 가장 높은 환경조건"),
        ("끝날 값", "last", "window 마지막 날", "window 끝날의 환경상태"),
        ("추세기울기", "slope", "window 60일", "기간 동안 값의 증가·감소 추세(단위/일)"),
        ("합계", "sum", "window 60일(누적 변수: 강수량·일조시간·일사량)", "기간 동안의 누적량"),
    ]
    save_csv(pd.DataFrame(rows, columns=["요약통계", "변수 표기", "산출대상", "주요 의미"]), "t4_11_시계열_요약통계_구성.csv")


def var_list():
    rows = []
    for c in vm.ordered_numeric():
        if "__" in c:
            ch, st = c.split("__")
            rows.append({"칼럼": c, "변수": vm.var_label(c), "변수군": vm.var_family(c), "구분": "시계열 요약",
                         "원 채널": ch, "요약": vm.STAT_KO[st], "단위": vm.UNIT.get(ch.replace("_anom7", ""), ""),
                         "설명": ("이동평균 차감 = 그날 값 − 앞 7일 평균" if ch.endswith("_anom7") else "")})
        else:
            ko, f, d = vm.STATIC[c]
            rows.append({"칼럼": c, "변수": ko, "변수군": f, "구분": "정적 수치", "원 채널": "", "요약": "", "단위": "", "설명": d})
    import pyarrow.parquet as pq
    from common import WORK, MIR
    f = pq.read_table(WORK / "feats/feats.parquet").to_pandas()
    sm = pq.read_table(MIR / "results/s0/0-1/apply/samples.parquet", columns=["lims_data_key", "src_route"]).to_pandas()
    f = sm.merge(f, on="lims_data_key")
    dom = f["src_route"] == "domestic"
    df = pd.DataFrame(rows)
    df["결측률 전체(%)"] = [round(f[c].isna().mean() * 100, 2) for c in df["칼럼"]]
    df["결측률 국내(%)"] = [round(f.loc[dom, c].isna().mean() * 100, 2) for c in df["칼럼"]]
    df["결측률 해외(%)"] = [round(f.loc[~dom, c].isna().mean() * 100, 2) for c in df["칼럼"]]
    df["평균(값 있는 행)"] = [float(f[c].astype("float64").mean()) for c in df["칼럼"]]
    df["표준편차(값 있는 행)"] = [float(f[c].astype("float64").std()) for c in df["칼럼"]]
    save_csv(df, "보조_관계분석_수치형변수_목록.csv")


def cramer_main():
    # '(표기)' 칸은 글자로 읽어 끝자리 0 을 지킴(숫자로 읽으면 0.180 → 0.18)
    t = pd.read_csv(BASE / "t4_16_CramersV_범주형_전체쌍.csv", encoding="utf-8-sig",
                    dtype={"칼럼 1": str, "칼럼 2": str, "Cramér's V(표기)": str})
    want = [("p2", "sido"), ("p2", "sgg"), ("p3", "sido"), ("p3", "sgg"), ("p2", "y"), ("p3", "y"), ("sido", "y"),
            ("sgg", "y"), ("src_route", "y"), ("season", "y"), ("aw_label", "y")]
    rows = []
    for a, b in want:
        r = t[(t["칼럼 1"] == a) & (t["칼럼 2"] == b)]
        assert len(r) == 1, (a, b)
        rows.append(r.iloc[0])
    out = pd.DataFrame(rows)[["변수 1", "변수 2", "Cramér's V(표기)", "Cramér's V", "칼럼 1", "칼럼 2", "범주 수 1", "범주 수 2", "행"]]
    save_csv(out, "t4_16a_CramersV_본문표.csv")


if __name__ == "__main__":
    comp_table(); stat_table(); var_list(); cramer_main()
    for f in ("t4_10_관계분석_대상변수_구성.csv", "t4_11_시계열_요약통계_구성.csv", "t4_16a_CramersV_본문표.csv"):
        print("===", f)
        print(open(BASE / f, encoding="utf-8-sig").read())
