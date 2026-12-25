"""Shared classification metrics (used by train_morph.py and the Colab notebook)."""
import numpy as np
def prf(tp, fp, fn): return dict(precision=tp / (tp + fp + 1e-9), recall=tp / (tp + fn + 1e-9), f1=2 * tp / (2 * tp + fp + fn + 1e-9))
def evaluate(pred, y, G, names):
    """pred/y: 0=background(false alarm), 1..6 = defect types. G: ground-truth count per class (index 0..6)."""
    pred, y, G = np.asarray(pred).astype(int), np.asarray(y).astype(int), np.asarray(G).astype(int)
    conf = np.zeros((7, 7), int); np.add.at(conf, (y, pred), 1)
    per, TP, FP = {}, 0, 0
    for c in range(1, 7):
        tp = int(((pred == c) & (y == c)).sum()); fp = int((pred == c).sum()) - tp
        per[names[c]] = prf(tp, fp, int(G[c]) - tp); TP += tp; FP += fp
    dtp = int(((pred > 0) & (y > 0)).sum()); m = y > 0
    return dict(type_accuracy=float((pred[m] == y[m]).mean()) if m.any() else 0.,
                detection=prf(dtp, int(((pred > 0) & (y == 0)).sum()), int(G.sum()) - dtp),
                class_aware=prf(TP, FP, int(G.sum()) - TP), per_class=per, confusion=conf.tolist(), names=list(names))
