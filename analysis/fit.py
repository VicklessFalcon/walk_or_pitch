# Fit walk-branch and pitch-branch models for Bowser PAs; export coefficients for the page.
import pandas as pd, numpy as np, json
from sklearn.linear_model import Ridge, LogisticRegression
F='/mnt/project-files/stars_off/walk_or_pitch/'
D=pd.read_csv(F+'bowser_pa.csv')
gl=pd.read_csv('/mnt/project-files/stars_off/glicko/glicko_lifetime.csv').set_index('u').rating
D['br']=D.bu.map(gl); D['pr']=D.pu.map(gl)
LV=['top','good','avg','newer']  # each player's level: 1700+, 1500-1699, 1400-1499, under 1400
lvl=lambda r: np.select([r>=1700,r>=1500,r>=1400],LV[:3],'newer')
D['bl']=lvl(D.br); D['pl']=lvl(D.pr)
D['tier']=np.select([(D.br>=1700)&(D.pr>=1700),(D.br>=1500)&(D.pr>=1500),(D.br<1400)|(D.pr<1400)],['top','good','newer'],'mixed')
W=pd.read_csv(F+'we_counts.csv'); W['we']=(W['sum']+2.5)/(W['size']+5)
D=D.merge(W[['inn','half_inning','diff','outs','bases','we']],on=['inn','half_inning','diff','outs','bases'],how='left')
D['lwe']=np.log(D.we/(1-D.we))
NEXT=[n for n,c in D['next'].value_counts().items() if c>=900]
D['nx']=D['next'].where(D['next'].isin(NEXT),'Other')
D['chem']=D.chem.clip(upper=2)
def feats(df):
    cols={}
    for b in range(8):
        for o in range(3): cols[f'so_{b}_{o}']=((df.bases==b)&(df.outs==o)).astype(float)
    for i in range(1,10): cols[f'inn_{i}']=(df.inn==i).astype(float)
    for n in NEXT+['Other']: cols[f'nx_{n}']=(df.nx==n).astype(float)
    for s in range(7): cols[f'st_{s}']=(df.stadium_id==s).astype(float)
    # Dec 23 (players' asks): each player's own level instead of a shared tier, and both teams' stars
    for t in LV: cols[f'bl_{t}']=(df.bl==t).astype(float); cols[f'pl_{t}']=(df.pl==t).astype(float)
    for k in range(6): cols[f'bs_{k}']=(df.bst==k).astype(float); cols[f'fs_{k}']=(df.fst==k).astype(float)
    cols['ncap']=df.ncap.astype(float); cols['ncap_bs0']=((df.ncap==1)&(df.bst==0)).astype(float)
    cols['chem1']=(df.chem==1).astype(float); cols['chem2']=(df.chem>=2).astype(float)
    cols['lwe']=df.lwe.astype(float); cols['diff']=df['diff'].astype(float)
    return pd.DataFrame(cols)
out={'next':NEXT+['Other'],'stadiums':['Mario Stadium','Bowser Castle','Wario Palace','Yoshi Park','Peach Garden','DK Jungle','Toy Field']}
for w,name in [(1,'walk'),(0,'pitch')]:
    df=D[D.walk==w]; X=feats(df)
    r=Ridge(alpha=3).fit(X.values,df.rte.values)
    out[name]={'cols':list(X.columns),'runs_b':r.coef_.round(5).tolist(),'runs_a':round(float(r.intercept_),5),'n':int(len(df))}
# Win chance (Dec 21, v3): from RUNS, not a separate win regression. Fitted win models (separate or joint) gave walks
# win swings far bigger than their run cost (e.g. down 6 in the 2nd: walk 15.6% vs pitch 4.0%), because the pitchers who
# walk Bowser while way ahead tend to face stronger opponents (+100 Glicko on average) and similar selection.
# Now: for each branch take the real distribution of rest-of-inning runs at those outs x bases (keeps the variance:
# a loaded walk never scores 0), shift it to the model's expected runs, and score each outcome with the win-expectancy
# table at the end of the half-inning (walk-offs and game-ending halves handled).
K=7  # 0..6+ runs
out['dist']={}
for w,name in [(1,'walk'),(0,'pitch')]:
    dd={}
    for (o,b),g in D[D.walk==w].groupby(['outs','bases']):
        p=np.bincount(g.rte.clip(upper=K-1).astype(int),minlength=K)+0.5
        p=p/p.sum(); dd[f"{o}|{b}"]={'p':p.round(4).tolist(),'m':round(float((p*np.arange(K)).sum()),4)}
    out['dist'][name]=dd
# WE table for baseline lookup in page
out['we']={f"{r.inn}|{r.half_inning}|{r.diff}|{r.outs}|{r.bases}":round(float(r.we),4) for r in W.itertuples()}
json.dump(out,open(F+'site_model.json','w'))
# situational table: average over real PAs of predicted (walk - pitch), runs at the PA's features, skill gap 0 like the page
WE=out['we']
def we_b(inn,half,d):
    # Bowser team's win chance at the end of his half-inning with lead d
    d=max(-6,min(6,d))
    if inn>=9 and half==1: return 1.0 if d>0 else 0.0 if d<0 else 1-WE.get(f"9|0|0|0|0",0.5)
    if inn>=9 and half==0 and d<0: return 0.0
    ni,nh=(inn,1) if half==0 else (min(inn+1,9),0)
    return 1-WE.get(f"{ni}|{nh}|{-d}|0|0",0.5)
def win_from(inn,half,diff,outs,bases,name,mean):
    # real run spread at these outs x bases, nudged one run at a time to the model's expected runs
    q=out['dist'][name][f"{outs}|{bases}"]; p=q['p']; t=mean-q['m']
    v=[we_b(inn,half,diff+k) for k in range(-1,K+1)]  # v[k+1] = win if k runs score
    base=sum(p[k]*v[k+1] for k in range(K))
    if t>=0: adj=t*sum(p[k]*(v[k+2]-v[k+1]) for k in range(K))
    else: adj=-t*sum(p[k]*(v[k]-v[k+1]) for k in range(1,K))/max(1e-6,1-p[0])
    return min(0.999,max(0.001,base+adj))
X=feats(D)
def pred(name,X):
    m=out[name]; Xv=X[m['cols']].values
    return np.maximum(0,Xv@np.array(m['runs_b'])+m['runs_a'])
rw=pred('walk',X); rp=pred('pitch',X)
ww=np.array([win_from(r.inn,r.half_inning,r.diff,r.outs,r.bases,'walk',m) for r,m in zip(D.itertuples(),rw)])
wp=np.array([win_from(r.inn,r.half_inning,r.diff,r.outs,r.bases,'pitch',m) for r,m in zip(D.itertuples(),rp)])
D['d_runs']=rw-rp; D['d_win']=(ww-wp)*100
D['first_open']=np.where(D.bases%2==0,'1st open','1st taken')
t=D.groupby(['outs','bases']).agg(PA=('d_runs','size'),walked=('walk','mean'),runs=('d_runs','mean'),win=('d_win','mean')).round(3)
print(t.to_string())
print(D.groupby(['bl','pl'])[['d_runs','d_win']].mean().round(3).unstack()); print(D.groupby('bst')[['d_runs','d_win']].mean().round(3)); print(D.groupby('fst')[['d_runs','d_win']].mean().round(3)); print(D.groupby(['ncap','bst'])[['d_runs','d_win']].mean().round(3).unstack(0))
print(D.groupby('nx')[['d_runs','d_win']].mean().round(3).sort_values('d_runs'))
print('share of PAs where walk is better (runs):',(D.d_runs<0).mean().round(3),'(win):',(D.d_win<0).mean().round(3))
D[['outs','bases','tier','nx','d_runs','d_win','inn','diff']].to_csv(F+'pred.csv',index=False)
# sample of real situations for the guess mode (mixed so both answers come up)
S=D.assign(dr=rw-rp).copy()
S=pd.concat([S[S.dr<0].sample(150,random_state=1),S[S.dr>=0].sample(250,random_state=1)]).sample(frac=1,random_state=2)
S['tier']=S.tier; S['nx']=S.nx
json.dump(S[['capt','inn','half_inning','diff','outs','bases','chem','nx','stadium_id','tier','walk','res','rte']].astype({'stadium_id':int}).to_dict('records'),open(F+'site_situations.json','w'))
print('situations',len(S))
# ALL real situations (Dec 21) for Daily + Unlimited Play, compact columnar
A=D.copy(); A['tier']=A.tier.astype(str); A['nx']=A.nx.astype(str)
NX=sorted(A.nx.unique()); TI=['top','good','mixed','newer']
cols=['capt','inn','half_inning','diff','outs','bases','chem','nx','stadium_id','tier','walk','res','rte','bl','pl','bst','fst','ncap']
A['bl']=A.bl.map({t:i for i,t in enumerate(LV)}); A['pl']=A.pl.map({t:i for i,t in enumerate(LV)})
A['nx']=A.nx.map({n:i for i,n in enumerate(NX)}); A['tier']=A.tier.map({t:i for i,t in enumerate(TI)})
A['rte']=A.rte.astype(int)
CH=sorted(set(pd.concat([A.c1,A.c2,A.c3]).dropna()))
for c in ['c1','c2','c3']: A[c]=A[c].map({n:i for i,n in enumerate(CH)}).fillna(-1)
cols=cols+['c1','c2','c3']
out={'cols':cols,'nx':NX,'tier':TI,'lv':LV,'chars':CH,'rows':A[cols].astype(int).values.tolist()}
json.dump(out,open(F+'site_spots.json','w'),separators=(',',':'))
print('all spots',len(A))
