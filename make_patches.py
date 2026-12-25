"""Runs the detector on DeepPCB and labels every detection (0 = false alarm, 1..6 = matched GT type).
usage: python make_patches.py PCBData [trainval|test|both] [limit]   -> data/<split>.npz  (patches X, fingerprints F, labels Y, GT counts G)"""
import sys, os, numpy as np, cv2
from multiprocessing import Pool
from core.pipeline import inspect
from core.classify import make_patch
from eval_detection import iou
def work(a):
    root, jpg, txt = a
    t = cv2.imread(os.path.join(root, jpg.replace('.jpg', '_temp.jpg'))); s = cv2.imread(os.path.join(root, jpg.replace('.jpg', '_test.jpg')))
    gt = [list(map(int, l.replace(',', ' ').split())) for l in open(os.path.join(root, txt)) if l.strip()]
    r = inspect(t, s); used, X, F, Y = set(), [], [], []
    for d in r['dets']:
        best, bj = 0, -1
        for j, g in enumerate(gt):
            if j in used: continue
            v = iou(d['bbox'], g[:4])
            if v > best: best, bj = v, j
        if best > .33: used.add(bj)
        X.append(make_patch(r['gs'], r['gt'], d['bbox'])); F.append(d['feat']); Y.append(gt[bj][4] if best > .33 else 0)
    return (np.array(X, np.uint8).reshape(-1, 3, 64, 64), np.array(F, np.float32).reshape(-1, 21), np.array(Y, np.int64),
            np.bincount([g[4] for g in gt], minlength=7)[:7])
if __name__ == '__main__':
    root = sys.argv[1]; which = sys.argv[2] if len(sys.argv) > 2 else 'both'; lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    os.makedirs('data', exist_ok=True)
    for split in (['trainval', 'test'] if which == 'both' else [which]):
        ls = [l.split() for l in open(os.path.join(root, split + '.txt')) if l.strip()][:lim]
        with Pool(os.cpu_count()) as p: res = p.map(work, [(root, a, b) for a, b in ls], chunksize=4)
        np.savez_compressed(f'data/{split}.npz', X=np.concatenate([r[0] for r in res]), F=np.concatenate([r[1] for r in res]),
                            Y=np.concatenate([r[2] for r in res]), G=np.stack([r[3] for r in res]))
        print(split, len(ls), 'images ->', sum(len(r[2]) for r in res), 'detections,', int(sum((r[2] > 0).sum() for r in res)), 'matched')
