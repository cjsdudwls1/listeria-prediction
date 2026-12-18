# 서버에서 읽기만: 시료 원본의 date_basis(기준일 유형) × 분석 대상(samples.parquet) src_route 건수. 출력은 표준출력 CSV.
import os, sys
os.environ.setdefault("ARROW_NUM_THREADS", "2")
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
pa.set_cpu_count(2); pa.set_io_thread_count(2)
raw = pq.read_table("데이터/시료/listeria_data.parquet", columns=["lims_data_key", "date_basis", "judge_result", "src_route", "mnfctur_de"])
smp = pq.read_table("results/s0/0-1/apply/samples.parquet", columns=["lims_data_key", "src_route", "y", "d"])
smp = smp.set_column(0, "lims_data_key", pc.cast(smp["lims_data_key"], pa.large_string()))
raw = raw.rename_columns(["lims_data_key", "date_basis", "judge_result", "raw_route", "mnfctur_de"])
for c in ["date_basis", "judge_result", "raw_route"]:
    raw = raw.set_column(raw.schema.get_field_index(c), c, pc.cast(raw[c], pa.string()))
j = smp.join(raw, "lims_data_key", join_type="left outer")
print("n_joined", j.num_rows, "missing_basis", j["date_basis"].null_count)
g = j.group_by(["src_route", "date_basis"]).aggregate([("y", "count"), ("y", "sum")])
print("src_route,date_basis,n,pos")
for r in g.to_pylist():
    print(f"{r['src_route']},{r['date_basis']},{r['y_count']},{r['y_sum']}")
g2 = raw.group_by(["raw_route", "date_basis"]).aggregate([("lims_data_key", "count")])
print("RAW676520 raw_route,date_basis,n")
for r in g2.to_pylist():
    print(f"RAW,{r['raw_route']},{r['date_basis']},{r['lims_data_key_count']}")
# d 와 원본 mnfctur_de 가 같은지
dd = pc.cast(j["mnfctur_de"], pa.date32())
eq = pc.equal(dd, j["d"])
print("d_eq_mnfctur_de", pc.sum(pc.cast(eq, pa.int64())).as_py(), "of", j.num_rows)
print("judge_result vs y:", j.group_by(["judge_result", "y"]).aggregate([("y", "count")]).to_pylist())
