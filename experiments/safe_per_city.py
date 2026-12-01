"""UnimSafe with a decision threshold selected per city on 2017 validation (forget=0.99)."""
import runpy, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
val = pd.read_csv(ROOT / 'experiments/results/validation.csv')
s = val[(val.model == 'UnimSafe') & (val.forget == 0.99)]
best = s.sort_values(['macro_f1', 'threshold'], ascending=[False, False]).groupby(['representation', 'city']).head(1)
print(best[['representation', 'city', 'threshold', 'macro_f1']].to_string(index=False))

# held-out 2018-2025 check, same preprocessing as experiments/fuzzy_tuning.py
import json
from sklearn.metrics import f1_score, precision_score, recall_score
sys.path.insert(0, str(ROOT / 'src'))
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from stream_features import REP_A, REP_B
pre = json.loads((ROOT / 'results/preprocessing.json').read_text())
imp = pd.read_csv(ROOT / 'results/tables/feature_missingness_imputation.csv')
med = imp.drop_duplicates('feature').set_index('feature')['pooled_warmup_imputation_median']
stem = {'Portimão': 'city_A', 'Covilhã': 'city_B'}
rows = []
for _, b in best.iterrows():
    feats = REP_A if b.representation == 'A' else REP_B
    df = pd.read_csv(ROOT / f'data/processed/{stem[b.city]}_model_stream.csv', index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    X = (df[feats].fillna(med[feats]).values - np.array(pre[b.representation]['means'])) / np.array(pre[b.representation]['scales'])
    y = df['y_event'].astype(int).values
    n = int((df.index < pd.Timestamp('2018-01-01', tz='UTC')).sum())
    m = EvolvingNeuroFuzzyUnimSafe(n_features=X.shape[1], n_classes=2, max_rules=5, random_state=42)
    m.partial_fit(X[:n], y[:n])
    prob = []
    for i in range(n, len(y)):
        acts, _ = m._compute_rule_activations_and_dists(X[i])
        w = acts / acts.sum() if acts.sum() > 0 else acts
        prob.append(sum(wi * r.class_probs()[1] for wi, r in zip(w, m.rules)))
        m.partial_fit(X[i:i + 1], y[i:i + 1])
    p = (np.array(prob) > b.threshold).astype(int); yt = y[n:]
    rows.append(dict(representation=b.representation, city=b.city, threshold=b.threshold,
                     macro_f1=round(f1_score(yt, p, average='macro'), 4),
                     precision=round(precision_score(yt, p, zero_division=0), 4), recall=round(recall_score(yt, p), 4)))
out = pd.DataFrame(rows); out.to_csv(ROOT / 'experiments/results/safe_per_city_held_out.csv', index=False)
print(out.to_string(index=False))
