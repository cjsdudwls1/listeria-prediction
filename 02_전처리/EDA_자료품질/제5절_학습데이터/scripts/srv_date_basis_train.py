# 서버에서 읽기만(CPU, 스레드 2): 시료 원본의 date_basis(기준일 유형)를 분석 대상(samples.parquet)에 키로 붙여
# 최종 학습 자료(기준일 d <= 2025-06-30)·평가 시료(d 2025-07-02 ~ 2026-06-30)·전체로 나눠 src_route x date_basis 건수·검출을 셈.
# 출력은 표준출력 CSV(서버에 파일을 쓰지 않음). 쓰는 법: <서버> 에서 python -I -B - 로 받아 실행 < 이 파일
import os
os.environ.setdefault("ARROW_NUM_THREADS", "2")
import datetime as dt
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
pa.set_cpu_count(2); pa.set_io_thread_count(2)
raw = pq.read_table("데이터/시료/listeria_data.parquet", columns=["lims_data_key", "date_basis"])
smp = pq.read_table("results/s0/0-1/apply/samples.parquet", columns=["lims_data_key", "src_route", "y", "d"])
smp = smp.set_column(0, "lims_data_key", pc.cast(smp["lims_data_key"], pa.large_string()))
raw = raw.set_column(0, "lims_data_key", pc.cast(raw["lims_data_key"], pa.large_string()))
raw = raw.set_column(1, "date_basis", pc.cast(raw["date_basis"], pa.string()))
j = smp.join(raw, "lims_data_key", join_type="left outer")
print("n_joined", j.num_rows, "missing_basis", j["date_basis"].null_count)
d = pc.cast(j["d"], pa.date32())
parts = {
    "train": pc.less_equal(d, pa.scalar(dt.date(2025, 6, 30), pa.date32())),
    "eval": pc.and_(pc.greater_equal(d, pa.scalar(dt.date(2025, 7, 2), pa.date32())),
                    pc.less_equal(d, pa.scalar(dt.date(2026, 6, 30), pa.date32()))),
    "all": pc.greater_equal(d, pa.scalar(dt.date(1900, 1, 1), pa.date32())),
}
print("part,src_route,date_basis,n,pos")
for name, m in parts.items():
    g = j.filter(m).group_by(["src_route", "date_basis"]).aggregate([("y", "count"), ("y", "sum")])
    for r in sorted(g.to_pylist(), key=lambda r: (r["src_route"], r["date_basis"] or "")):
        print(f"{name},{r['src_route']},{r['date_basis']},{r['y_count']},{r['y_sum']}")
