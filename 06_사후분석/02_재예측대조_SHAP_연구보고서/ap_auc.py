"""P-1 재실험: 교수님 최종 모델(5-LSTM-KO, refit) 저장 평가 예측으로 AP·ROC-AUC 계산. 읽기만, 결과는 작업 폴더에만 씀."""
from pathlib import Path
import sys, json, hashlib, datetime
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, auc
sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]          # 리스테리아 폴더
PRED = str(ROOT / '05_최종모델/연구보고서_5-LSTM-KO/예측/pred_refit.parquet')
SAMP = str(ROOT / '데이터/results/s0/0-1/apply/samples.parquet')
TEST = str(ROOT / '05_최종모델/연구보고서_5-LSTM-KO/test_scores.json')
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
rec = json.load(open(TEST, encoding='utf-8'))['report']
thr = rec['threshold_metrics']['threshold']
p = pd.read_parquet(PRED)
s = pd.read_parquet(SAMP, columns=['lims_data_key', 'y', 'src_route', 'd'])
m = p.merge(s, on='lims_data_key', how='left', validate='many_to_one')
assert m['y'].notna().all()
inc = (m['src_route'] == 'overseas') & (pd.to_datetime(m['d']).dt.strftime('%Y-%m') == '2026-06')
e = m.loc[~inc]
y = e['y'].astype(int).to_numpy(); sc = e['pred'].to_numpy(np.float64)
pr = sc >= thr
tp = int(((y == 1) & pr).sum()); fn = int(((y == 1) & ~pr).sum()); fp = int(((y == 0) & pr).sum()); tn = int(((y == 0) & ~pr).sum())
n = len(y)
P, R, _ = precision_recall_curve(y, sc, drop_intermediate=False)
res = {
 'run_date': datetime.date.today().isoformat(), 'pred_file': PRED, 'pred_md5': md5(PRED), 'samples_file': SAMP, 'samples_md5': md5(SAMP),
 'excluded_incomplete_pairs': int(inc.sum()), 'n_pairs': n, 'n_pos': int(y.sum()), 'threshold_recorded': thr,
 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
 'recall': tp / (tp + fn), 'precision': tp / (tp + fp), 'f1': 2 * tp / (2 * tp + fp + fn),
 'inspection_reduction': 1 - (tp + fp + fn) / n, 'tn_over_n': tn / n,
 'AP_average_precision_score': float(average_precision_score(y, sc)),
 'ROC_AUC_roc_auc_score': float(roc_auc_score(y, sc)),
 'check_trapz_pooled_sklearn_default': float(auc(R, P)), 'record_sklearn_default_pooled': rec['sklearn_default_pooled'],
 'record_n_pairs': rec['n_pairs'], 'record_n_pos': rec['n_pos'],
 'record_cm': {k: rec['threshold_metrics'][k] for k in ('tp', 'fp', 'fn', 'tn')},
}
json.dump(res, open(sys.argv[1], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
