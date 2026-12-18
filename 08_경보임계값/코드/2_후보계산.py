import pandas as pd, numpy as np, sys, json
from scipy.stats import norm
sys.stdout.reconfigure(encoding='utf-8')
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]            # 리스테리아 폴더
OUT=Path(__file__).resolve().parents[1]/'결과'
(OUT/'중간').mkdir(parents=True, exist_ok=True)
thr=float(json.loads((ROOT/'05_최종모델/개별보고서_3-0-LSTM/cv_scores.json').read_text(encoding='utf-8'))['threshold']['threshold'])   # 0.0018081426…
cv=pd.read_parquet(OUT/'중간/cv.parquet'); ev=pd.read_parquet(OUT/'중간/ev.parquet')
cv['q']=cv.groupby('fold')['pred'].rank(ascending=False,method='average',pct=True)
ev['q']=ev['pred'].rank(ascending=False,method='average',pct=True); ev['fold']='eval'
mean=cv.groupby('fold').y.mean().to_dict(); mean['eval']=ev.y.mean()
def stage(df,t2,t3):
    st=np.where(df.pred<thr,0,np.where(df.q<=t3,3,np.where(df.q<=t2,2,1)))
    return st
def table(df,t2,t3):
    df=df.assign(st=stage(df,t2,t3)); P=df.y.sum(); rows=[]
    cum=0
    for k,nm in [(3,'위험'),(2,'경고'),(1,'주의'),(0,'관심')]:
        g=df[df.st==k]; n=len(g); o=int(g.y.sum()); E=sum(len(gg)*mean[f] for f,gg in g.groupby('fold')); cum+=o
        rows.append(dict(단계=nm,건수=n,비율=n/len(df),검출=o,검출검체=g.loc[g.y==1,'lims_data_key'].nunique(),검출률=o/n if n else np.nan,배수=o/E if E else np.nan,누적재현율=cum/P))
    return pd.DataFrame(rows)[::-1].reset_index(drop=True)
def ca(df,t2,t3):
    st=stage(df,t2,t3); y=df.y.to_numpy()
    n=np.bincount(st,minlength=4).astype(float); x=np.bincount(st,weights=y,minlength=4); t=np.arange(4.)
    N=n.sum(); p=x.sum()/N; T=(t*(x-n*p)).sum(); V=p*(1-p)*((n*t*t).sum()-(n*t).sum()**2/N); z=T/np.sqrt(V)
    return z, 2*norm.sf(abs(z)), norm.logsf(abs(z))/np.log(10)+np.log10(2)
# fine-grid crossing (pooled, per-fold rank; E(top q)=q*P)
P=cv.y.sum(); qs=np.sort(cv.q.to_numpy()); ys=cv.y.to_numpy()[np.argsort(cv.q.to_numpy())]; cy=np.cumsum(ys)
def captured(q): return cy[np.searchsorted(qs,q,side='right')-1] if q>=qs[0] else 0
grid=np.round(np.arange(0.001,0.301,0.001),3)
lift_top={q:captured(q)/P/q for q in grid}
t3=max(q for q in grid if lift_top[q]>=4); print('T3 crossing (top q lift>=4):',t3, 'lift',round(lift_top[t3],3))
band=lambda a,b:(captured(b)-captured(a))/P/(b-a)
c2=[q for q in grid if q>t3 and band(t3,q)>=2]; t2=max(c2) if c2 else None   # T3 아래에 배수 2 이상인 구간이 없으면 None
print('T2 crossing (band lift>=2 given T3):',*((t2,'band lift',round(band(t3,t2),3)) if c2 else ('없음',)))
for q in [0.01,0.03,0.05,0.08,0.1,0.15,0.2,0.25,0.3]: print('top',q,'lift %.2f'%lift_top[round(q,3)])
json.dump(dict(t2=t2,t3=t3),open(OUT/'중간/cross.json','w',encoding='utf-8'))
pd.to_pickle((cv,ev,mean),str(OUT/'중간/data.pkl'))
