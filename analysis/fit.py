# Fit walk-branch and pitch-branch models for Bowser PAs; export coefficients for the page.
import pandas as pd, numpy as np, json
from sklearn.linear_model import Ridge, LogisticRegression
F='/mnt/project-files/stars_off/walk_or_pitch/'
D=pd.read_csv(F+'bowser_pa.csv')
gl=pd.read_csv('/mnt/project-files/stars_off/glicko/glicko_lifetime.csv').set_index('u').rating
D['br']=D.bu.map(gl); D['pr']=D.pu.map(gl)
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
    for t in ['top','good','mixed','newer']: cols[f't_{t}']=(df.tier==t).astype(float)
    cols['chem1']=(df.chem==1).astype(float); cols['chem2']=(df.chem>=2).astype(float)
    cols['lwe']=df.lwe.astype(float); cols['diff']=df['diff'].astype(float)
    return pd.DataFrame(cols)
out={'next':NEXT+['Other'],'stadiums':['Mario Stadium','Bowser Castle','Wario Palace','Yoshi Park','Peach Garden','DK Jungle','Toy Field']}
for w,name in [(1,'walk'),(0,'pitch')]:
    df=D[D.walk==w]; X=feats(df)
    r=Ridge(alpha=3).fit(X.values,df.rte.values)
    l=LogisticRegression(C=0.5,max_iter=4000).fit(X.values,df.won.values)
    out[name]={'cols':list(X.columns),'runs_b':r.coef_.round(5).tolist(),'runs_a':round(float(r.intercept_),5),'win_b':l.coef_[0].round(5).tolist(),'win_a':round(float(l.intercept_[0]),5),'n':int(len(df))}
# WE table for baseline lookup in page
out['we']={f"{r.inn}|{r.half_inning}|{r.diff}|{r.outs}|{r.bases}":round(float(r.we),4) for r in W.itertuples()}
json.dump(out,open(F+'site_model.json','w'))
# situational table: average over real PAs of predicted (walk - pitch) using every PA's own features
X=feats(D)
def pred(name,X):
    m=out[name]; Xv=X[m['cols']].values
    return Xv@np.array(m['runs_b'])+m['runs_a'], 1/(1+np.exp(-(Xv@np.array(m['win_b'])+m['win_a'])))
rw,ww=pred('walk',X); rp,wp=pred('pitch',X)
D['d_runs']=rw-rp; D['d_win']=(ww-wp)*100
D['first_open']=np.where(D.bases%2==0,'1st open','1st taken')
t=D.groupby(['outs','bases']).agg(PA=('d_runs','size'),walked=('walk','mean'),runs=('d_runs','mean'),win=('d_win','mean')).round(3)
print(t.to_string())
print(D.groupby('tier')[['d_runs','d_win']].mean().round(3))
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
cols=['capt','inn','half_inning','diff','outs','bases','chem','nx','stadium_id','tier','walk','res','rte']
A['nx']=A.nx.map({n:i for i,n in enumerate(NX)}); A['tier']=A.tier.map({t:i for i,t in enumerate(TI)})
A['rte']=A.rte.astype(int)
CH=sorted(set(pd.concat([A.c1,A.c2,A.c3]).dropna()))
for c in ['c1','c2','c3']: A[c]=A[c].map({n:i for i,n in enumerate(CH)}).fillna(-1)
cols=cols+['c1','c2','c3']
out={'cols':cols,'nx':NX,'tier':TI,'chars':CH,'rows':A[cols].astype(int).values.tolist()}
json.dump(out,open(F+'site_spots.json','w'),separators=(',',':'))
print('all spots',len(A))
