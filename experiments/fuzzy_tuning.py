"""Leakage-safe tuning probe for UnimPA and UnimSafe (branch vika-fuzzy-tuning).

Validation mirrors the notebook's rule-budget section: thresholds, imputation and scaling
are fitted on 2016 only; models learn 2016 and are scored prequentially on 2017.
Selected settings are then checked once on 2018-2025 with the notebook's frozen
warm-up preprocessing. Run from the repository root:
    python experiments/fuzzy_tuning.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA  # noqa: E402
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe  # noqa: E402
from stream_features import LOCAL_TZ, REP_A, REP_B  # noqa: E402

CITIES = {'Portimão': ('city_A', 'portimao'), 'Covilhã': ('city_B', 'covilha')}
REPS = {'A': REP_A, 'B': REP_B}
SEED = 42
FIT_END = pd.Timestamp('2016-12-31 23:00', tz='UTC')
EVAL_START = pd.Timestamp('2018-01-01', tz='UTC')
OUT = ROOT / 'experiments' / 'results'
OUT.mkdir(parents=True, exist_ok=True)

C_GRID = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
FORGET_GRID = [0.99, 0.995, 0.999]
THRESH_GRID = [round(t, 2) for t in np.arange(0.05, 0.51, 0.01)]


def macro(y, p):
    return f1_score(y, p, average='macro', zero_division=0)


def safe_prob(model, x):
    """Event probability exactly as UnimSafe aggregates it before its argmax."""
    if model.n_rules_ == 0:
        return 0.0
    acts, _ = model._compute_rule_activations_and_dists(x)
    if np.all(acts <= 0.0):
        return 0.0
    s = float(acts.sum())
    w = acts / s if s > 0 else acts
    agg = np.zeros(model.n_classes)
    for wi, r in zip(w, model.rules):
        agg += wi * r.class_probs()
    return float(agg[1])


def replay(family, X, y, n_learn, **params):
    """Learn n_learn rows, then predict -> record -> learn. Returns PA labels or Safe probabilities."""
    cls = EvolvingNeuroFuzzyUnimPA if family == 'UnimPA' else EvolvingNeuroFuzzyUnimSafe
    m = cls(n_features=X.shape[1], n_classes=2, max_rules=5, random_state=SEED, **params)
    m.partial_fit(X[:n_learn], y[:n_learn])
    out = np.zeros(len(y) - n_learn)
    for i in range(n_learn, len(y)):
        out[i - n_learn] = m._predict_one(X[i]) if family == 'UnimPA' else safe_prob(m, X[i])
        m.partial_fit(X[i:i + 1], y[i:i + 1])
    return out


# ---------- data ----------
streams, raw_temp = {}, {}
for city, (stem, raw) in CITIES.items():
    df = pd.read_csv(ROOT / 'data' / 'processed' / f'{stem}_model_stream.csv', index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    streams[city] = df
    parts = []
    for year in range(2016, 2018):
        h = json.loads((ROOT / 'data' / 'raw' / f'{raw}_{year}_era5.json').read_text())['hourly']
        parts.append(pd.Series(h['temperature_2m'], index=pd.to_datetime(h['time'], utc=True)))
    raw_temp[city] = pd.concat(parts)

idx = streams['Portimão'].index
warm_times = idx[idx < EVAL_START]
fit_times = warm_times[warm_times <= FIT_END]
n_fit = len(fit_times)

# 2016-only thresholds and labels for the validation loop
pooled_t = pd.concat([raw_temp[c].loc[fit_times] for c in CITIES])
inner_thr = pooled_t.groupby(pooled_t.index.tz_convert(LOCAL_TZ).month).quantile(0.8)
val_y = {}
for c in CITIES:
    t = raw_temp[c].loc[warm_times]
    val_y[c] = (t.values >= pd.Index(warm_times.tz_convert(LOCAL_TZ).month).map(inner_thr).values).astype(int)

pooled_2016 = pd.concat([streams[c].loc[fit_times, REP_B] for c in CITIES])
med16 = pooled_2016.median()
val_X = {}
for rep, feats in REPS.items():
    sc = StandardScaler().fit(pooled_2016[feats].fillna(med16))
    for c in CITIES:
        val_X[(c, rep)] = sc.transform(streams[c].loc[warm_times, feats].fillna(med16))

# ---------- validation ----------
t0 = time.time()
rows = []
for rep in REPS:
    for c in CITIES:
        X, y = val_X[(c, rep)], val_y[c]
        yv = y[n_fit:]
        for C in C_GRID:
            p = replay('UnimPA', X, y, n_fit, C=C)
            rows.append(dict(model='UnimPA', representation=rep, city=c, C=C, forget=None,
                             threshold=None, macro_f1=macro(yv, p)))
        for fg in FORGET_GRID:
            prob = replay('UnimSafe', X, y, n_fit, forget_counts=fg)
            for th in THRESH_GRID:
                rows.append(dict(model='UnimSafe', representation=rep, city=c, C=None, forget=fg,
                                 threshold=th, macro_f1=macro(yv, (prob > th).astype(int))))
        print(f'validation {rep} {c} done ({time.time() - t0:.0f}s)', flush=True)
val = pd.DataFrame(rows)
val.to_csv(OUT / 'validation.csv', index=False)

# selection: best mean Macro-F1 over cities; ties -> default-like (larger C, smaller forget, higher threshold)
sel = {}
for (mod, rep), g in val.groupby(['model', 'representation']):
    keys = ['C'] if mod == 'UnimPA' else ['forget', 'threshold']
    mean = g.groupby(keys, dropna=False)['macro_f1'].mean().round(4).reset_index()
    mean = mean.sort_values(['macro_f1'] + keys, ascending=[False] + ([False] if mod == 'UnimPA' else [True, False]))
    sel[(mod, rep)] = mean.iloc[0].to_dict()
    print('selected', mod, rep, sel[(mod, rep)])

# ---------- held-out 2018-2025 with the notebook's frozen warm-up preprocessing ----------
pre = json.loads((ROOT / 'results' / 'preprocessing.json').read_text())
imp = pd.read_csv(ROOT / 'results' / 'tables' / 'feature_missingness_imputation.csv')
med = imp.drop_duplicates('feature').set_index('feature')['pooled_warmup_imputation_median']
held = []
n_warm = len(warm_times)
for rep, feats in REPS.items():
    mu, sd = np.array(pre[rep]['means']), np.array(pre[rep]['scales'])
    for c in CITIES:
        df = streams[c]
        X = (df[feats].fillna(med[feats]).values - mu) / sd
        y = df['y_event'].astype(int).values
        yt = y[n_warm:]
        prev = np.r_[y[n_warm - 1], yt[:-1]]
        def score(name, p):
            held.append(dict(representation=rep, city=c, setting=name, macro_f1=round(macro(yt, p), 4),
                             precision=round(precision_score(yt, p, zero_division=0), 4),
                             recall=round(recall_score(yt, p, zero_division=0), 4),
                             agree_prev_label=round(float((p == prev).mean()), 4)))
        score('persistence (label)', prev)
        score('UnimPA default (C=1)', replay('UnimPA', X, y, n_warm))
        s = sel[('UnimPA', rep)]
        score(f"UnimPA tuned (C={s['C']})", replay('UnimPA', X, y, n_warm, C=s['C']))
        score('UnimSafe default (forget=0.99, argmax)', (replay('UnimSafe', X, y, n_warm) > 0.5).astype(int))
        s = sel[('UnimSafe', rep)]
        prob = replay('UnimSafe', X, y, n_warm, forget_counts=s['forget'])
        score(f"UnimSafe tuned (forget={s['forget']}, t={s['threshold']})", (prob > s['threshold']).astype(int))
        print(f'held-out {rep} {c} done ({time.time() - t0:.0f}s)', flush=True)
held = pd.DataFrame(held)
held.to_csv(OUT / 'held_out.csv', index=False)
pd.set_option('display.width', 200)
print(held.to_string(index=False))
