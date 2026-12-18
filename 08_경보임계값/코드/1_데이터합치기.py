import pandas as pd, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]            # 리스테리아 폴더
R=str(ROOT/'05_최종모델/개별보고서_3-0-LSTM/예측')+'/'
SAMP=str(ROOT/'데이터/results/s0/0-1/apply/samples.parquet')
OUT=Path(__file__).resolve().parents[1]/'결과'       # 중간·결과 파일 자리
OUT.mkdir(parents=True, exist_ok=True)
s=pd.read_parquet(SAMP,columns=['lims_data_key','y','src_route','d'])
cv=pd.concat([pd.read_parquet(R+f'pred_fold{i}.parquet') for i in (1,2,3)])
cv=cv.merge(s,on='lims_data_key',how='left',validate='many_to_one'); assert cv.y.notna().all()
cv['d']=pd.to_datetime(cv.d); cv['T']=cv.d-pd.to_timedelta(cv.h,unit='D')
ev=pd.read_parquet(R+'pred_refit.parquet').merge(s,on='lims_data_key',how='left',validate='many_to_one')
ev['d']=pd.to_datetime(ev.d); inc=(ev.src_route=='overseas')&(ev.d.dt.strftime('%Y-%m')=='2026-06'); ev=ev[~inc].copy(); ev['T']=ev.d-pd.to_timedelta(ev.h,unit='D')
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]            # 리스테리아 폴더
OUT=Path(__file__).resolve().parents[1]/'결과'
(OUT/'중간').mkdir(parents=True, exist_ok=True)
thr=float(json.loads((ROOT/'05_최종모델/개별보고서_3-0-LSTM/cv_scores.json').read_text(encoding='utf-8'))['threshold']['threshold'])   # 0.0018081426…
for name,g in list(cv.groupby('fold'))+[('eval',ev)]:
    print(name,'pairs',len(g),'pos',int(g.y.sum()),'rate %.4f%%'%(100*g.y.mean()),'T',g['T'].min().date(),g['T'].max().date(),'d',g.d.min().date(),g.d.max().date(),
          'samples',g.lims_data_key.nunique(),'pos_samples',g.loc[g.y==1,'lims_data_key'].nunique(),'T1비율 %.2f%%'%(100*(g.pred>=thr).mean()),'T1재현율 %.4f'%((g.pred>=thr)[g.y==1].mean()))
print('cv total pairs',len(cv),'pos',int(cv.y.sum()),'pos_samples',cv.loc[cv.y==1,'lims_data_key'].nunique(), 'T1비율 %.2f%%'%(100*(cv.pred>=thr).mean()))
cv[['lims_data_key','h','fold','pred','y','src_route']].to_parquet(OUT/'중간/cv.parquet'); ev[['lims_data_key','h','pred','y','src_route']].to_parquet(OUT/'중간/ev.parquet')
