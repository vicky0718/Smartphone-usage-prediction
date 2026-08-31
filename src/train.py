import sys, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0,'src')
from common import load, prep, TARGET, CAT

tr, te = load()
tr, te, feats = prep(tr, te)
X = tr[feats]; y = tr[TARGET].values; Xte = te[feats]
N=5
skf = StratifiedKFold(N, shuffle=True, random_state=2026)
cat_idx = [feats.index(c) for c in CAT]

def run_lgb():
    oof=np.zeros(len(X)); pred=np.zeros(len(Xte))
    p=dict(objective='binary',metric='auc',learning_rate=0.03,num_leaves=80,
           feature_fraction=0.75,bagging_fraction=0.8,bagging_freq=1,
           min_data_in_leaf=120,lambda_l1=0.5,lambda_l2=2.0,verbosity=-1,n_jobs=-1)
    for f,(i0,i1) in enumerate(skf.split(X,y)):
        for s in (11,222):
            pp=dict(p,seed=s)
            m=lgb.train(pp,lgb.Dataset(X.iloc[i0],y[i0]),5000,
                valid_sets=[lgb.Dataset(X.iloc[i1],y[i1])],
                callbacks=[lgb.early_stopping(150,verbose=False)])
            oof[i1]+=m.predict(X.iloc[i1],num_iteration=m.best_iteration)/2
            pred+=m.predict(Xte,num_iteration=m.best_iteration)/(2*N)
        print('lgb fold',f,roc_auc_score(y[i1],oof[i1]),flush=True)
    print('LGB OOF',roc_auc_score(y,oof)); return oof,pred

def run_xgb():
    oof=np.zeros(len(X)); pred=np.zeros(len(Xte))
    Xn=X.copy(); Xtn=Xte.copy()
    for c in CAT: Xn[c]=Xn[c].cat.codes; Xtn[c]=Xtn[c].cat.codes
    for f,(i0,i1) in enumerate(skf.split(X,y)):
        m=xgb.XGBClassifier(n_estimators=5000,learning_rate=0.03,max_depth=7,
            subsample=0.8,colsample_bytree=0.7,min_child_weight=5,reg_lambda=2.0,
            eval_metric='auc',early_stopping_rounds=150,tree_method='hist',
            enable_categorical=False,n_jobs=-1,random_state=42)
        m.fit(Xn.iloc[i0],y[i0],eval_set=[(Xn.iloc[i1],y[i1])],verbose=False)
        oof[i1]=m.predict_proba(Xn.iloc[i1])[:,1]
        pred+=m.predict_proba(Xtn)[:,1]/N
        print('xgb fold',f,roc_auc_score(y[i1],oof[i1]),flush=True)
    print('XGB OOF',roc_auc_score(y,oof)); return oof,pred

def run_cat():
    oof=np.zeros(len(X)); pred=np.zeros(len(Xte))
    Xc=X.copy(); Xtc=Xte.copy()
    for c in CAT:
        Xc[c]=Xc[c].astype(str).fillna('NA'); Xtc[c]=Xtc[c].astype(str).fillna('NA')
    for f,(i0,i1) in enumerate(skf.split(X,y)):
        m=CatBoostClassifier(iterations=5000,learning_rate=0.03,depth=7,l2_leaf_reg=3.0,
            eval_metric='AUC',cat_features=cat_idx,random_seed=42,verbose=0,
            early_stopping_rounds=150,task_type='CPU')
        m.fit(Pool(Xc.iloc[i0],y[i0],cat_features=cat_idx),
              eval_set=Pool(Xc.iloc[i1],y[i1],cat_features=cat_idx))
        oof[i1]=m.predict_proba(Xc.iloc[i1])[:,1]
        pred+=m.predict_proba(Xtc)[:,1]/N
        print('cat fold',f,roc_auc_score(y[i1],oof[i1]),flush=True)
    print('CAT OOF',roc_auc_score(y,oof)); return oof,pred

ol,pl=run_lgb(); ox,px=run_xgb(); oc,pc=run_cat()
np.savez('preds.npz',ol=ol,pl=pl,ox=ox,px=px,oc=oc,pc=pc,y=y)

from scipy.optimize import minimize
def neg(w):
    w=np.clip(w,0,None); w=w/w.sum()
    return -roc_auc_score(y,w[0]*ol+w[1]*ox+w[2]*oc)
r=minimize(neg,[1,1,1],method='Nelder-Mead')
w=np.clip(r.x,0,None); w=w/w.sum()
print('weights',w.round(3),'ens OOF',roc_auc_score(y,w[0]*ol+w[1]*ox+w[2]*oc))
ptest=w[0]*pl+w[1]*px+w[2]*pc
sub=pd.DataFrame({'id':te['id'],'addicted_label':ptest})
sub.to_csv('submission.csv',index=False)
print(sub.head())
