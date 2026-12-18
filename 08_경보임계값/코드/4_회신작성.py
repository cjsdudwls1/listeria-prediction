import pandas as pd, numpy as np, sys, itertools, json, shutil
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
NM=['관심','주의','경고','위험']; FN={'fold1':'검증 1구간','fold2':'검증 2구간','fold3':'검증 3구간'}
def st(df,t2,t3): q=df.q.to_numpy(); return np.where(df.pred.to_numpy()<thr,0,np.where(q<=t3,3,np.where(q<=t2,2,1)))
def tab(df,t2,t3):
    s=st(df,t2,t3); y=df.y.to_numpy(); fold=df.fold.to_numpy(); key=df.lims_data_key.to_numpy()
    n=np.bincount(s,minlength=4); x=np.bincount(s,weights=y,minlength=4); E=np.zeros(4)
    for f in np.unique(fold): m=fold==f; E+=np.bincount(s[m],minlength=4)*mean[f]
    ps=[len(np.unique(key[(s==k)&(y==1)])) for k in range(4)]; cum=np.cumsum(x[::-1])[::-1]/x.sum()
    return dict(n=n,x=x,ps=ps,rate=x/n,mul=x/E,cum=cum)
def ok(t): return bool(all(np.diff(t['mul'])>0) and t['mul'][2]>=2 and t['mul'][3]>=4 and t['x'].min()>=10 and t['n'][3]/t['n'].sum()<=0.10)
pct=lambda v:f'{100*v:.2f}%'
def block(t,t2,t3,first=True):
    L=[]
    for k in (0,1,2,3):
        a=f'{t2:.0%}' if k==0 else ''; b=f'{t3:.0%}' if k==0 else ''
        L.append(f'| {a} | {b} | {NM[k]} | {t["n"][k]:,} | {int(t["x"][k]):,} | {t["ps"][k]:,} | {100*t["rate"][k]:.3f}% | {t["mul"][k]:.2f} | {t["cum"][k]:.4f} |')
    return L
H='| T2 후보 (상위 %) | T3 후보 (상위 %) | 단계 | 건수(쌍) | 검출 건수(쌍) | 검출 검체 수 | 검출률 | 평균 대비 배수 | 누적 재현율 |\n|---|---|---|---|---|---|---|---|---|'
cands=[(a,b) for a,b in itertools.product([0.05,0.10,0.15,0.20,0.25],[0.01,0.02,0.03,0.05,0.10]) if b<a]
T2,T3=0.15,0.01
res={c:dict(p=tab(cv,*c),f={f:tab(cv[cv.fold==f],*c) for f in FN},e=tab(ev,*c)) for c in cands}
def ca(df,t2,t3,one=False):
    g=df.sample(frac=1,random_state=0).drop_duplicates('lims_data_key') if one else df
    s=st(g,t2,t3); y=g.y.to_numpy(); n=np.bincount(s,minlength=4).astype(float); x=np.bincount(s,weights=y,minlength=4)
    t=np.arange(4.);N=n.sum();p=x.sum()/N;T=(t*(x-n*p)).sum();V=p*(1-p)*((n*t*t).sum()-(n*t).sum()**2/N);z=T/np.sqrt(V)
    lp=(norm.logsf(abs(z))+np.log(2))/np.log(10); return z,lp,int(N)
zc,lpc,_=ca(ev,T2,T3); zs,lps,ns=ca(ev,T2,T3,True); zvs,lpvs,nvs=ca(cv,T2,T3,True)
ppow=lambda lp:f'1×10^{int(np.floor(lp))} 미만' if lp<-300 else f'{10**(lp-np.floor(lp)):.1f}×10^{int(np.floor(lp))}'
C=res[(T2,T3)]; E=C['e']
cut={f:(float(g.pred.quantile(1-T2)),float(g.pred.quantile(1-T3)),float((g.pred>=thr).mean())) for f,g in list(cv.groupby('fold'))+[('eval',ev)]}
md=[]
md+=['# 리스테리아 모노사이토제네스 경보 4단계 임계값 회신','',
'| 항목 | 내용 |','|---|---|',
'| 요청 문서 | `위해요소별 경보 4단계 임계값 산정 기준.md` (10절: 양식 A·B와 분포 그림) |',
'| 대상 모델 | 보고서 최종 모델(LSTM, 식품 특성 갱신 자료 재학습, 검증 PR-AUC 0.0319). MLflow `artifacts/6/455ea87115834c05a015e25ed2053801` |',
'| 검증 예측 | `예측/pred_fold1~3.parquet` (워크포워드 3구간, 12,266,043쌍) |',
'| 평가 예측 | `예측/pred_refit.parquet` (해외 2026년 6월 미완료 2,079쌍 제외, 4,609,526쌍) |',
'| 정답 | `artifacts/1/441f36acb43645bcbb9f16b732ae3b1a/artifacts/결과/apply/samples.parquet`의 y |',
'| 집계 단위 | (검체, 예측 일수) 쌍. 검출 검체 수는 해당 단계에 검출 쌍이 1개 이상 있는 검체 수 |','',
'## 1. 확정 결과','',
'| 임계값 | 나누는 단계 | 값 | 검증 3구간 기준 지표 |','|---|---|---|---|',
f'| T1 | 관심 / 주의 | 예측 점수 0.0018 (0.0018081426, 기존 판정 임계값) | 검사 대상 비율 40.15% (구간별 {100*cut["fold1"][2]:.2f}%·{100*cut["fold2"][2]:.2f}%·{100*cut["fold3"][2]:.2f}%) |',
'| T2 | 주의 / 경고 | **구간 내 상위 15%** | 경고 단계 배수 2.96 (구간별 3.77·2.11·2.93) |',
'| T3 | 경고 / 위험 | **구간 내 상위 1%** | 위험 단계 배수 17.63 (구간별 13.00·29.92·9.79) |','',
'- 산정 방식은 **배수 방식**임(검증 검출 30,359쌍, 검출 검체 635건). 배수 기준은 2배·4배를 그대로 썼고, 바꾸지 않았음',
'- 7장 절차대로 구간마다 예측 점수를 구간 내 순위(상위 %)로 바꾼 뒤 합쳤고, 배수는 구간별 평균 검출률(0.2873%·0.2482%·0.2130%)로 계산한 기대 검출 수 대비 실제 검출 수임',
'',
'### 위치를 고른 근거',
'',
'- 리스테리아는 검출이 점수 최상위에 몰려 있음. 검증 합산 기준 상위 1%의 배수는 17.63, 상위 10%는 5.27임',
'- 그래서 2배·4배 정의를 그대로 적용하면 위험 단계는 상위 14.6%까지 4배를 넘음. 그런데 T3를 상위 10%(위험 상한)로 두면 그 아래 경고 단계의 배수가 1.27~1.75로 떨어져 2배를 넘는 T2가 없음',
'- 이 때문에 T2·T3를 한쪽씩 끝까지 밀 수 없어, 후보표(양식 A)에서 다음 조건을 모두 만족하는 조합을 골랐음',
'  1. 검증 합산: 계단 모양, 경고 2배 이상, 위험 4배 이상, 단계별 검출 10건 이상, 위험 10% 이내 (6장)',
'  2. 검증 3구간 각각: 계단 모양, 경고 2배 이상, 위험 4배 이상 (7장 3항보다 엄격하게 3구간 모두 적용)',
'  3. 위 두 조건을 만족하는 조합 중 경고 이상 범위(T2)가 가장 넓은 것. T2가 같으면 T3가 큰 것',
'- 1·2를 만족하는 조합은 15%/1%, 10%/2%, 10%/1%, 5%/3%, 5%/2%, 5%/1%였고, 3에 따라 **15%/1%**로 정함. T2는 고정 비율 방식 기본값(15%)과 같고, T3는 기본값(5%)에서 경고 단계가 3구간 모두 2배를 넘는 위치까지 낮춘 값임',
'- 차순위 10%/2%는 위험 단계가 2배 넓지만(검증 검출의 30.4% 포함) 경고 이상 범위가 10%로 좁음. 두 조합 모두 평가셋에서 계단 모양이 유지됨(양식 A 끝 요약표)','',
'## 2. 양식 B. 확정표 및 평가셋 확인','',
'| 항목 | 내용 |','|---|---|',
'| 위해요소 | 리스테리아 모노사이토제네스 |',
'| 검증셋 검출 건수 | 30,359쌍 (검출 검체 635건: 1구간 232건, 2구간 212건, 3구간 191건) |',
'| 적용 방식 | 배수 (여러 구간 합산, 7장) |',
f'| T1 (값, 비율) | 0.0018 / 검증 40.15%, 평가 {100*cut["eval"][2]:.2f}% |',
'| T2 (비율) | 상위 15% |','| T3 (비율) | 상위 1% |',
'| 배수를 2배·4배에서 바꿨다면 그 이유 | 바꾸지 않음 |',
f'| 평가셋 단계별 검출률 | 관심 {100*E["rate"][0]:.3f}% / 주의 {100*E["rate"][1]:.3f}% / 경고 {100*E["rate"][2]:.3f}% / 위험 {100*E["rate"][3]:.3f}% (평균 대비 {E["mul"][0]:.2f} / {E["mul"][1]:.2f} / {E["mul"][2]:.2f} / {E["mul"][3]:.2f}배) |',
f'| 추세 검정 유의확률 (Cochran-Armitage) | 평가 {len(ev):,}쌍: Z = {zc:.1f}, p < 1×10^-300. 검체마다 쌍 1개만 무작위로 남긴 {ns:,}건: Z = {zs:.2f}, p = {ppow(lps)} |',
'| 분포 그림 (히스토그램·KDE) 첨부 여부 | 첨부 `리스테리아_경보4단계_점수분포_20261215.png` |','',
'### 평가셋 단계별 지표 (T2·T3 비율을 평가 예측에 그대로 적용)','',H]
md+=block(E,T2,T3)
md+=['','- 같은 검체가 예측 일수마다 여러 쌍으로 들어가므로, 쌍 단위 검정은 유의확률이 작게 나옴. 검체마다 쌍 1개만 남긴 검정도 함께 적었음',
f'- 검증으로 정한 비율을 그대로 적용했을 때 평가 위험 단계 배수는 {E["mul"][3]:.2f}로 검증({C["p"]["mul"][3]:.2f})보다 낮지만 4배 이상이 유지되었고, 경고 단계는 {E["mul"][2]:.2f}배임','',
'### 참고: 비율에 해당하는 점수값','',
'| 구간 | T1 점수(고정) | T1 비율 | T2 점수(상위 15%) | T3 점수(상위 1%) |','|---|---|---|---|---|']
for f,lab in list(FN.items())+[('eval','평가')]:
    md.append(f'| {lab} | 0.0018 | {100*cut[f][2]:.2f}% | {cut[f][0]:.4f} | {cut[f][1]:.4f} |')
md+=['','- 같은 상위 1%라도 구간마다 점수값이 0.0378~0.1081로 달라, 점수값이 아니라 비율로 정해야 함(3장 2항). 모든 구간에서 T2 비율(15%)이 T1 비율보다 작음(3장 3항)','',
'## 3. 양식 A. 후보표 (검증셋)','','### 3-1. 합산표 (검증 3구간, 구간 내 순위 변환 후 합산)','',H]
for c in cands: md+=block(res[c]['p'],*c)
md+=['','### 3-2. 후보별 요약 (합산·구간별·평가)','',
'| T2 | T3 | 합산 배수 (관심/주의/경고/위험) | 합산 조건 | 1구간 경고·위험 | 2구간 경고·위험 | 3구간 경고·위험 | 3구간 모두 충족 | 평가 배수 (관심/주의/경고/위험) |','|---|---|---|---|---|---|---|---|---|']
for c in cands:
    r=res[c]; fs=[]; allok=True
    for f in FN:
        t=r['f'][f]; good=all(np.diff(t['mul'])>0) and t['mul'][2]>=2 and t['mul'][3]>=4; allok&=good
        fs.append(f'{t["mul"][2]:.2f}·{t["mul"][3]:.2f}'+('' if all(np.diff(t['mul'])>0) else ' (계단 깨짐)'))
    mark='**' if c==(T2,T3) else ''
    md.append(f'| {mark}{c[0]:.0%}{mark} | {mark}{c[1]:.0%}{mark} | '+' / '.join(f'{v:.2f}' for v in r['p']['mul'])+f' | {"충족" if ok(r["p"]) else "미충족"} | '+' | '.join(fs)+f' | {"충족" if allok and ok(r["p"]) else "미충족"} | '+' / '.join(f'{v:.2f}' for v in r['e']['mul'])+('' if all(np.diff(r['e']['mul'])>0) else ' (계단 깨짐)')+' |')
md+=['','### 3-3. 구간별 표 (확정 15% / 1%)','']
for f,lab in FN.items():
    md+=[f'**{lab}** (예측 기준일 T {"2022.7.1~2023.5.1" if f=="fold1" else "2023.7.1~2024.5.1" if f=="fold2" else "2024.7.1~2025.5.1"}, 평균 검출률 {100*mean[f]:.4f}%)','',H]+block(C['f'][f],T2,T3)+['']
md+=['## 4. 분포 교차 확인 (4장 ⑤)','',
'- 검증 3구간과 평가의 원래 점수·logit 점수 히스토그램과 KDE에 T1·T2·T3 위치를 표시함(첨부 그림)',
'- logit 분포에서 T2(상위 15%)는 주된 봉우리의 오른쪽 어깨에, T3(상위 1%)는 오른쪽 꼬리가 시작되는 곳(1·3구간은 작은 두 번째 봉우리 부근)에 있어, 분포상 어색한 위치가 아니므로 조정하지 않았음','',
'## 5. 8장 표 확인 (리스테리아 행)','',
'| 항목 | 문서 내용 | 실제 | 판정 |','|---|---|---|---|',
'| 분할 방식 | 워크포워드 3구간 | 워크포워드 3구간 (학습 검체 기준일 d ≤ 2022.6.30 / 2023.6.30 / 2024.6.30) | 맞음 |',
'| T2·T3 산정 구간 | 검증 2022·2023·2024년 (각 7.1~다음 해 5.1) | 예측 기준일 T 2022.7.1~2023.5.1, 2023.7.1~2024.5.1, 2024.7.1~2025.5.1 | 맞음 |',
'| T1 | 3구간 합친 검증 재현율 0.80 이상 중 정밀도 최대 (0.0018) | 0.0018081426, 검증 재현율 0.8034, 정밀도 0.0050 | 맞음 |',
'| 확인·주의 사항 | 완충 구간 약 2개월 유지 | **완충 구간 없음.** 학습 끝(6.30) 다음 날(7.1)부터 검증 예측 기준일이 시작됨(보고서: "학습 끝과 검증‧평가 시작 사이에 완충 기간을 두지 않았음"). 검증 T를 5.1에서 끊은 것은 검체 기준일 d(= T + h, h ≤ 60)가 6.30을 넘지 않게 하기 위함 | **수정 필요** |','']
open(str(OUT/'리스테리아_경보4단계_임계값_회신_20261215.md'),'w',encoding='utf-8',newline='\n').write('\n'.join(md)+'\n')
print('ok', len(md))
