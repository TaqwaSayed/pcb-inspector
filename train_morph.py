"""Morphological-fingerprint classifier (RandomForest) + few-shot test. usage: python train_morph.py  (after make_patches.py)"""
import os, json, numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from core.metrics_cls import evaluate
NAMES = ['background', 'open', 'short', 'mousebite', 'spur', 'pin-hole', 'spurious copper']
def load(s): d = np.load(f'data/{s}.npz'); return d['F'], d['Y'], d['G'].sum(0)
if __name__ == '__main__':
    if not os.path.exists('data/test.npz'): raise SystemExit('Run first: python make_patches.py DeepPCB/PCBData')
    (Ftr, ytr, _), (Fte, yte, G) = load('trainval'), load('test')
    rf = RandomForestClassifier(150, min_samples_leaf=3, max_depth=18, class_weight='balanced_subsample', n_jobs=-1, random_state=0).fit(Ftr, ytr)
    res = dict(rule=evaluate(Fte[:, 13].astype(int), yte, G, NAMES), morph=evaluate(rf.predict(Fte), yte, G, NAMES))
    fs = {}
    for k in (5, 10, 50):
        a = []
        for seed in range(3):
            rng = np.random.default_rng(seed)
            idx = np.concatenate([rng.choice(np.where(ytr == c)[0], min(k, (ytr == c).sum()), replace=False) for c in range(7)])
            e = evaluate(RandomForestClassifier(100, n_jobs=-1, random_state=seed).fit(Ftr[idx], ytr[idx]).predict(Fte), yte, G, NAMES)
            a.append((e['type_accuracy'], e['class_aware']['f1']))
        m = np.mean(a, 0); fs[str(k)] = dict(type_accuracy=float(m[0]), f1=float(m[1]))
    os.makedirs('models', exist_ok=True); joblib.dump(rf, 'models/morph_rf.joblib', compress=3)
    p = 'results/classification_metrics.json'; old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(rule=res['rule'], morph=res['morph']); old.setdefault('fewshot', {})['morph'] = fs
    json.dump(old, open(p, 'w'), indent=1)
    for k in ('rule', 'morph'): print(k, 'type_acc=%.3f' % res[k]['type_accuracy'], 'P/R/F1 =', *['%.3f' % res[k]['class_aware'][q] for q in ('precision', 'recall', 'f1')])
    print('fewshot', fs)
