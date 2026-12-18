import pandas as pd, numpy as np, sys, json
from scipy.stats import norm, gaussian_kde
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='Malgun Gothic'; plt.rcParams['axes.unicode_minus']=False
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
NM=['관심','주의','경고','위험']
def st(df,t2,t3): return np.where(df.pred.to_numpy()<thr,0,np.where(df.q.to_numpy()<=t3,3,np.where(df.q.to_numpy()<=t2,2,1)))
def tab(df,t2,t3):
    s=st(df,t2,t3); y=df.y.to_numpy(); fold=df.fold.to_numpy(); key=df.lims_data_key.to_numpy()
    n=np.bincount(s,minlength=4); x=np.bincount(s,weights=y,minlength=4); E=np.zeros(4)
    for f in np.unique(fold): m=fold==f; E+=np.bincount(s[m],minlength=4)*mean[f]
    ps=[len(np.unique(key[(s==k)&(y==1)])) for k in range(4)]
    cum=np.cumsum(x[::-1])[::-1]/x.sum()
    t=np.arange(4.);N=n.sum();p=x.sum()/N;T=(t*(x-n*p)).sum();V=p*(1-p)*((n*t*t).sum()-(n*t).sum()**2/N);z=T/np.sqrt(V)
    return dict(rows=[dict(단계=NM[k],건수=int(n[k]),비율=n[k]/N,검출=int(x[k]),검출검체=ps[k],검출률=x[k]/n[k],배수=x[k]/E[k],누적재현율=cum[k]) for k in range(4)],
                z=z,log10p=(norm.logsf(abs(z))+np.log(2))/np.log(10),N=int(N),P=int(x.sum()),mean=x.sum()/N)
def ca_one_per_sample(df,t2,t3,seed=0):
    g=df.sample(frac=1,random_state=seed).drop_duplicates('lims_data_key')
    s=st(g,t2,t3); y=g.y.to_numpy(); n=np.bincount(s,minlength=4); x=np.bincount(s,weights=y,minlength=4)
    t=np.arange(4.);N=n.sum();p=x.sum()/N;T=(t*(x-n*p)).sum();V=p*(1-p)*((n*t*t).sum()-(n*t).sum()**2/N);z=T/np.sqrt(V)
    return dict(n=n.tolist(),x=x.tolist(),z=z,p=2*norm.sf(abs(z)),rate=(x/n).tolist())
out={}
for t2,t3 in [(0.15,0.01),(0.10,0.02),(0.15,0.05)]:
    k=f'{t2:.0%}/{t3:.0%}'; out[k]=dict(pooled=tab(cv,t2,t3),folds={f:tab(cv[cv.fold==f],t2,t3) for f in ['fold1','fold2','fold3']},eval=tab(ev,t2,t3),
        eval_one_per_sample=ca_one_per_sample(ev,t2,t3),val_one_per_sample=ca_one_per_sample(cv,t2,t3))
# 운영 점수 컷 참고: 비율에 해당하는 점수값(구간별·평가)
cuts={f:{p:float(g.pred.quantile(1-p)) for p in (0.01,0.15)} for f,g in list(cv.groupby('fold'))+[('eval',ev)]}
out['cuts']=cuts
json.dump(out,open(OUT/'중간/final.json','w',encoding='utf-8'),ensure_ascii=False,indent=1,default=float)
# 분포 그림
T2,T3=0.15,0.01
fig,axes=plt.subplots(2,4,figsize=(20,8.5))
for j,(f,g) in enumerate(list(cv.groupby('fold'))+[('eval',ev)]):
    p=np.clip(g.pred.to_numpy(),1e-9,1-1e-9); lg=np.log(p/(1-p))
    c2=np.quantile(p,1-T2); c3=np.quantile(p,1-T3)
    smp=np.random.default_rng(0).choice(len(p),200000,replace=False)
    for i,(v,lab,cs) in enumerate([(p,'예측 점수',(thr,c2,c3)),(lg,'logit(예측 점수)',tuple(np.log(np.array([thr,c2,c3])/(1-np.array([thr,c2,c3])))))]):
        ax=axes[i,j]
        if i==0:
            hi=np.quantile(v,0.999); ax.hist(v[v<=hi],bins=200,density=True,color='#9bb7d4'); xs=np.linspace(0,hi,400)
        else:
            ax.hist(v,bins=200,density=True,color='#9bb7d4'); xs=np.linspace(v.min(),v.max(),400)
        kde=gaussian_kde(v[smp]); ax.plot(xs,kde(xs),color='#1f3b73',lw=1.2)
        for cval,nm,col in zip(cs,['T1','T2','T3'],['#2a9d8f','#e9a23b','#d1495b']): ax.axvline(cval,color=col,ls='--',lw=1.3,label=f'{nm}')
        ax.set_title(f"{ {'fold1':'검증 1구간(2022.7~2023.5)','fold2':'검증 2구간(2023.7~2024.5)','fold3':'검증 3구간(2024.7~2025.5)','eval':'평가(2025.7~2026.5)'}[f]} — {lab}",fontsize=10)
        if j==0 and i==0: ax.legend()
fig.suptitle('리스테리아 모노사이토제네스 예측 점수 분포와 경보 임계값 (T1 = 0.0018, T2 = 상위 15%, T3 = 상위 1%, 점수는 99.9% 분위까지 표시)',fontsize=12)
fig.tight_layout(); fig.savefig(str(OUT/'리스테리아_경보4단계_점수분포_20261215.png'),dpi=130)
print(json.dumps({k:{kk:(vv if kk!='folds' else None) for kk,vv in v.items()} if k!='cuts' else v for k,v in out.items()},ensure_ascii=False,default=float)[:200])
