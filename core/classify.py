"""Second-stage classifier: re-labels each detection (and drops false alarms = class 0).
modes: rule (morphology rules only) | morph (fingerprint + RandomForest) | cnn | fusion (morph + cnn probabilities)"""
import os, cv2, numpy as np
from . import pipeline as P
MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
NAMES = ['background'] + [P.CLS[i] for i in range(1, 7)]
_c = {}

def make_patch(gs, gt, bbox, size=64):
    """3 channels centred on the defect: test, template, |test-template|."""
    cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2; h = size // 2
    ch = [np.pad(im, h, mode='edge')[cy:cy + size, cx:cx + size] for im in (gs, gt)]
    return np.stack(ch + [cv2.absdiff(ch[0], ch[1])])

def _rf():
    if 'rf' not in _c:
        f = os.path.join(MODELS, 'morph_rf.joblib')
        if os.path.exists(f):
            import joblib; _c['rf'] = joblib.load(f)
        else: _c['rf'] = None
    return _c['rf']

def _cnn():
    if 'cnn' not in _c:
        f = os.path.join(MODELS, 'cnn.pt'); _c['cnn'] = None
        if os.path.exists(f):
            try:
                import torch; from .cnn import Classifier
                m = Classifier(); m.load_state_dict(torch.load(f, map_location='cpu')); _c['cnn'] = m.eval()
            except Exception as e: print('CNN unavailable:', e)
    return _c['cnn']

def _full(pr, classes):
    out = np.zeros((len(pr), 7)); out[:, list(classes)] = pr; return out

def refine(r, mode='rule'):
    if mode == 'rule' or not r['dets']: return r
    parts = []
    if mode in ('morph', 'fusion') and _rf() is not None:
        parts.append(_full(_rf().predict_proba(np.array([d['feat'] for d in r['dets']])), _rf().classes_))
    if mode in ('cnn', 'fusion') and _cnn() is not None:
        import torch
        x = torch.from_numpy(np.stack([make_patch(r['gs'], r['gt'], d['bbox']) for d in r['dets']])).float() / 255
        with torch.no_grad(): parts.append(torch.softmax(_cnn()(x), 1).numpy())
    if not parts: return r            # model file missing -> keep rule-based result
    p, keep = np.mean(parts, 0), []
    for d, row in zip(r['dets'], p):
        k = int(row.argmax())
        if k == 0: continue           # classifier says: false alarm
        d.update(rule_name=d['name'], conf=round(float(row[k]), 3), cls=k, name=P.CLS[k]); keep.append(d)
    r['dets'], r['counts'] = keep, P.tally(keep)
    r['images']['overlay'] = P.draw(r['base'], keep)
    return r
