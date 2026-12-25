"""FastAPI backend. Run: python -m uvicorn api:app --reload  (frontend served at /)"""
import base64, json, os, cv2, numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from core import pipeline as P, classify, mesh as M, shape3d as S
app = FastAPI(title='PCB Inspector')
DATA = os.environ.get('PCB_DATA', 'DeepPCB/PCBData'); _last = {}
def dec(f): return cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR)
def b64(i): return 'data:image/png;base64,' + base64.b64encode(cv2.imencode('.png', i)[1]).decode()
def jload(p): return json.load(open(p)) if os.path.exists(p) else {}
def pack(r):
    _last['r'] = r                                   # remembered for the 3D view / STL export
    return dict(defects=[{k: v for k, v in d.items() if k != 'feat'} for d in r['dets']], counts=r['counts'], align=r['align'],
                skeleton=r['skeleton_stats'], status='Defects Found' if r['dets'] else 'Clean', images={k: b64(v) for k, v in r['images'].items()})
@app.post('/api/inspect')
async def inspect(template: UploadFile = File(...), test: UploadFile = File(...), min_area: int = Form(30), mode: str = Form('rule')):
    t, s = dec(await template.read()), dec(await test.read())
    if t is None or s is None: raise HTTPException(400, 'invalid image')
    return pack(classify.refine(P.inspect(t, s, min_area), mode))
@app.get('/api/sample/{i}')
def sample(i: int, mode: str = 'rule'):
    ls = [l.split() for l in open(f'{DATA}/test.txt') if l.strip()]; j = ls[i % len(ls)][0]
    t, s = cv2.imread(f'{DATA}/' + j.replace('.jpg', '_temp.jpg')), cv2.imread(f'{DATA}/' + j.replace('.jpg', '_test.jpg'))
    return pack(classify.refine(P.inspect(t, s), mode))
@app.post('/api/lab')
async def lab(image: UploadFile = File(...), op: str = Form('open'), shape: str = Form('rect'), size: int = Form(3)):
    return dict(image=b64(P.lab(P.to_gray(dec(await image.read())), op, shape, size)))
@app.get('/api/metrics')
def metrics(): return jload('results/detection_metrics.json')
@app.get('/api/cls_metrics')
def cls_metrics():
    out = jload('results/classification_metrics.json'); ab = jload('results/ablation.json')
    if ab: out['ablation'] = ab
    return out
def _need():
    if 'r' not in _last: raise HTTPException(400, 'run an inspection first')
    return _last['r']
@app.get('/api/mesh/last')
def mesh_last(defect: int = -1, method: str = 'hybrid', zoom: int = 4, res: int = 128):
    d = S.build(_need(), defect, method, zoom, res); out = M.to_json(*d['mesh'])
    out['info'] = d['info']; out['images'] = {k: b64(v) for k, v in d['images'].items()}; return out
@app.get('/api/stl/last')
def stl_last(defect: int = -1, method: str = 'hybrid', zoom: int = 4, res: int = 256):
    v, f = S.build(_need(), defect, method, zoom, res)['mesh'][:2]
    return Response(M.stl_bytes(v, f), media_type='model/stl', headers={'Content-Disposition': 'attachment; filename=pcb.stl'})
app.mount('/', StaticFiles(directory='frontend', html=True), name='fe')
