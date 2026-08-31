import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0,'src')
from common import load, prep, TARGET, NUM, CAT

mode = sys.argv[1] if len(sys.argv)>1 else 'fe'
tr, te = load()
if mode == 'raw':
    for c in CAT:
        cats = sorted(set(tr[c].dropna().unique()))
        tr[c] = pd.Categorical(tr[c], categories=cats); te[c] = pd.Categorical(te[c], categories=cats)
    feats = NUM + CAT
else:
    tr, te, feats = prep(tr, te)

X = tr[feats]; y = tr[TARGET].values
skf = StratifiedKFold(5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
params = dict(objective='binary', metric='auc', learning_rate=0.05, num_leaves=64,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              min_data_in_leaf=100, lambda_l2=1.0, verbosity=-1, n_jobs=-1, seed=42)
for f,(i0,i1) in enumerate(skf.split(X,y)):
    dtr = lgb.Dataset(X.iloc[i0], y[i0]); dva = lgb.Dataset(X.iloc[i1], y[i1])
    m = lgb.train(params, dtr, 3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[i1] = m.predict(X.iloc[i1], num_iteration=m.best_iteration)
    print(f'fold{f} auc={roc_auc_score(y[i1],oof[i1]):.6f} iters={m.best_iteration}', flush=True)
print(f'{mode} OOF AUC = {roc_auc_score(y,oof):.6f}')
if mode!='raw':
    imp = pd.Series(m.feature_importance('gain'), index=feats).sort_values(ascending=False)
    print(imp.head(25).round(0))
