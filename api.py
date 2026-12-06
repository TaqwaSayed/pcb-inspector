"""FastAPI backend. Run: uvicorn api:app --reload  (frontend served at /)"""
import base64, json, os, cv2, numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from core import pipeline as P
app = FastAPI(title='PCB Inspector')
DATA = os.environ.get('PCB_DATA', 'DeepPCB/PCBData')
def dec(f): return cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR)
def b64(i): return 'data:image/png;base64,' + base64.b64encode(cv2.imencode('.png', i)[1]).decode()
def pack(r):
    return dict(defects=r['dets'], counts=r['counts'], align=r['align'], skeleton=r['skeleton_stats'],
                status='Defects Found' if r['dets'] else 'Clean', images={k: b64(v) for k, v in r['images'].items()})
@app.post('/api/inspect')
async def inspect(template: UploadFile = File(...), test: UploadFile = File(...), min_area: int = Form(30)):
    t, s = dec(await template.read()), dec(await test.read())
    if t is None or s is None: raise HTTPException(400, 'invalid image')
    return pack(P.inspect(t, s, min_area))
@app.get('/api/sample/{i}')
def sample(i: int):
    ls = [l.split() for l in open(f'{DATA}/test.txt') if l.strip()]
    j = ls[i % len(ls)][0]
    return pack(P.inspect(cv2.imread(f'{DATA}/' + j.replace('.jpg', '_temp.jpg')), cv2.imread(f'{DATA}/' + j.replace('.jpg', '_test.jpg'))))
@app.post('/api/lab')
async def lab(image: UploadFile = File(...), op: str = Form('open'), shape: str = Form('rect'), size: int = Form(3)):
    g = P.to_gray(dec(await image.read()))
    return dict(image=b64(P.lab(g, op, shape, size)))
@app.get('/api/metrics')
def metrics():
    p = 'results/detection_metrics.json'
    return json.load(open(p)) if os.path.exists(p) else {}
# --- Person 2 hooks: add /api/classify (CNN/SimCLR) and /api/mesh (2.5D + STL) here ---
app.mount('/', StaticFiles(directory='frontend', html=True), name='fe')
