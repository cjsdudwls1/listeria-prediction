# build_export_qual('리스테리아', 'listeria', 'ba_data.m_lims_listeria_judge', 'ba_data.s_lims_listeria_judge', 'ba_data.t_lims_listeria_judge')
# 의 CREATE TABLE AS 뒤 SELECT 를 format() 치환만 해서 그대로 옮김(%%→%, %5$L→'리스테리아'). 비교용으로 h.load_batch 를 맨 뒤에 덧붙임(저장 때 뺌).
SELECT_25 = r"""
        WITH s_key AS (
            SELECT COALESCE(sm.inspct_instt_cd,'NA') || '_' || sm.rcept_no || '_' ||
                   COALESCE(sm.sample_no,'NA') || '_' ||
                   COALESCE(to_char(sm.inspct_reqst_de,'YYYYMMDD'),'NODATE') || '_' ||
                   sm.test_item AS lims_data_key,
                   sm.lims_seq
            FROM staging_data.s_lims_hazard_merged sm
            WHERE sm.hazard_label = '리스테리아'
        )
        SELECT
            h.lims_data_key, h.hazard_label, h.judge_result,
            h.geo_route AS src_route,
            CASE WHEN h.lims_data_key LIKE 'AGRO\_%' THEN '농관원'
                 ELSE '식약처' END AS data_source,
            h.expr_iem_nm,
            h.result_value,
            round(CASE WHEN mv.lims_data_key IS NOT NULL THEN mv."수치"
                       WHEN sv.lims_seq      IS NOT NULL THEN sv."수치"
                       WHEN tv.lims_data_key IS NOT NULL THEN tv."수치"
                       ELSE ba_data.jz_num(h.result_value, 'micro')
                  END, 4)                             AS result_value_num,
            h.mxmm_value AS judge_stdr,
            round(ba_data.jz_stdr(h.mxmm_value), 4) AS judge_stdr_num,
            h.inspct_instt_code,
            h.prdlst_code, h.train_prdlst_code, h.train_prdlst_nm,
            h.train_prdlst_code_2, h.train_prdlst_nm_2,
            h.prduct_nm, h.mnfctur_cmpny_nm,
            h.mnfctur_de_or_fallback AS mnfctur_de,
            h.date_basis,
            h.addr, h.addr_source, h.legal_dong_code, h.lat, h.lon
            {extra}
        FROM staging_data.hazard_preprocessed_data h
        LEFT JOIN ba_data.m_lims_listeria_judge mv ON mv.lims_data_key = h.lims_data_key
        LEFT JOIN s_key sk ON sk.lims_data_key = h.lims_data_key
        LEFT JOIN ba_data.s_lims_listeria_judge sv ON sv.lims_seq = sk.lims_seq
        LEFT JOIN ba_data.t_lims_listeria_judge tv ON tv.lims_data_key = h.lims_data_key
        WHERE h.hazard_label = '리스테리아'
          AND h.lat IS NOT NULL
          AND (h.geo_route = 'overseas' OR h.addr_source <> '검사기관')
          AND (h.anals_se IS NULL OR h.anals_se LIKE '%농산물%')
          AND h.mnfctur_de_or_fallback BETWEEN DATE '2015-03-02' AND DATE '2026-09-30'
          AND NOT EXISTS (SELECT 1 FROM staging_data.dataset_exclude x
                          WHERE x.lims_data_key = h.lims_data_key)
          AND (h.train_prdlst_code_2 IS NULL
               OR left(h.train_prdlst_code_2, 1) = left(h.train_prdlst_code, 1))
"""
COLS = ["lims_data_key","hazard_label","judge_result","src_route","data_source","expr_iem_nm","result_value","result_value_num",
        "judge_stdr","judge_stdr_num","inspct_instt_code","prdlst_code","train_prdlst_code","train_prdlst_nm","train_prdlst_code_2",
        "train_prdlst_nm_2","prduct_nm","mnfctur_cmpny_nm","mnfctur_de","date_basis","addr","addr_source","legal_dong_code","lat","lon"]
def sql(extra=""):
    return SELECT_25.replace("{extra}", extra)
