"""Evaluate detection on DeepPCB test split. IoU>0.33 => TP. usage: python eval_detection.py PCBData [limit]"""
import sys, json, cv2, numpy as np, os
from core.pipeline import inspect, CLS
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
def run(root, limit=None, save=True):
    lines = [l.split() for l in open(os.path.join(root, 'test.txt')) if l.strip()][:limit]
    tp = {k: 0 for k in CLS}; fp = dict(tp); fn = dict(tp); dtp = dfp = dfn = 0; errs = []
    for jpg, txt in lines:
        t = cv2.imread(os.path.join(root, jpg.replace('.jpg', '_temp.jpg'))); s = cv2.imread(os.path.join(root, jpg.replace('.jpg', '_test.jpg')))
        gt = [list(map(int, l.replace(',', ' ').split())) for l in open(os.path.join(root, txt)) if l.strip()]
        r = inspect(t, s); used = set(); errs.append((r['align']['err_before'], r['align']['err_after']))
        for d in r['dets']:
            best, bj = 0, -1
            for j, g in enumerate(gt):
                if j in used: continue
                v = iou(d['bbox'], g[:4])
                if v > best: best, bj = v, j
            if best > .33:
                used.add(bj); dtp += 1
                if gt[bj][4] == d['cls']: tp[d['cls']] += 1
                else: fp[d['cls']] += 1; fn[gt[bj][4]] += 1
            else: dfp += 1; fp[d['cls']] += 1
        for j, g in enumerate(gt):
            if j not in used: dfn += 1; fn[g[4]] += 1
    f = lambda t, p, n: dict(precision=t/(t+p+1e-9), recall=t/(t+n+1e-9), f1=2*t/(2*t+p+n+1e-9))
    res = dict(images=len(lines), detection=f(dtp, dfp, dfn), per_class={CLS[k]: f(tp[k], fp[k], fn[k]) for k in CLS},
               class_aware=f(sum(tp.values()), sum(fp.values()), sum(fn.values())),
               alignment=dict(err_before=float(np.mean([e[0] for e in errs])), err_after=float(np.mean([e[1] for e in errs]))))
    if save: json.dump(res, open('results/detection_metrics.json', 'w'), indent=1)
    return res
if __name__ == '__main__': print(json.dumps(run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None), indent=1))
