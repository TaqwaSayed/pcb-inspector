"""Ablation: switch off one pipeline module at a time, measure detection on the first N test pairs. usage: python ablation.py PCBData [N]"""
import sys, os, json
from multiprocessing import Pool
CFGS = [('Full pipeline', {}), ('- Top-Hat/Bottom-Hat', dict(tophat=False)), ('- Opening/Closing cleanup', dict(clean=False)),
        ('- Alignment (ORB+RANSAC)', dict(align=False)), ('- Difference opening', dict(diff_open=False)), ('- Area filter (min_area=12)', dict(min_area=12))]
def job(a):
    root, limit, name, cfg = a
    import core.pipeline as P, eval_detection as E
    P.CONFIG.update(cfg); r = E.run(root, limit, save=False)
    return dict(name=name, images=r['images'], **r['detection'], class_f1=r['class_aware']['f1'])
if __name__ == '__main__':
    root, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
    with Pool(min(len(CFGS), os.cpu_count())) as p: out = p.map(job, [(root, limit, n, c) for n, c in CFGS])
    json.dump(out, open('results/ablation.json', 'w'), indent=1)
    for o in out: print('%-30s P=%.3f R=%.3f F1=%.3f' % (o['name'], o['precision'], o['recall'], o['f1']))
