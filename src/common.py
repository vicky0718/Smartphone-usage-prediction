import numpy as np, pandas as pd

NUM = ['age','daily_screen_time_hours','social_media_hours','gaming_hours',
       'work_study_hours','sleep_hours','notifications_per_day','app_opens_per_day',
       'weekend_screen_time']
CAT = ['gender','stress_level','academic_work_impact']
TARGET = 'addicted_label'

def load():
    tr = pd.read_csv('data/train.csv')
    te = pd.read_csv('data/test.csv')
    return tr, te

def add_features(df):
    d = df.copy()
    st = d['daily_screen_time_hours']; sm = d['social_media_hours']
    gm = d['gaming_hours']; ws = d['work_study_hours']; sl = d['sleep_hours']
    nt = d['notifications_per_day']; ao = d['app_opens_per_day']; we = d['weekend_screen_time']

    d['leisure'] = sm + gm
    d['tracked'] = sm + gm + ws
    d['untracked'] = st - d['tracked']
    d['tracked_ratio'] = d['tracked'] / st
    d['sm_ratio'] = sm / st
    d['gm_ratio'] = gm / st
    d['ws_ratio'] = ws / st
    d['leisure_ratio'] = d['leisure'] / st
    d['awake'] = 24 - sl
    d['screen_per_awake'] = st / d['awake']
    d['free_time'] = 24 - sl - st
    d['we_minus_wd'] = we - st
    d['we_ratio'] = we / st
    d['notif_per_open'] = nt / ao
    d['opens_per_hour'] = ao / st
    d['notif_per_hour'] = nt / st
    d['mins_per_open'] = st * 60 / ao
    d['sleep_screen'] = sl * st
    d['sleep_deficit'] = 8 - sl
    d['age_screen'] = st / d['age']
    d['total_week'] = st * 5 + we * 2
    d['engagement'] = (nt + ao) / st
    d['n_missing'] = df[NUM + CAT].isna().sum(axis=1)
    return d

def prep(tr, te):
    tr = add_features(tr); te = add_features(te)
    for c in CAT:
        cats = sorted(set(tr[c].dropna().unique()) | set(te[c].dropna().unique()))
        tr[c] = pd.Categorical(tr[c], categories=cats)
        te[c] = pd.Categorical(te[c], categories=cats)
    feats = [c for c in tr.columns if c not in ('id', TARGET)]
    return tr, te, feats
