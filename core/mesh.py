"""Heightfield -> closed solid mesh (Marching Cubes) -> JSON for the viewer / binary STL."""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

def from_height(Hg, cu, boxes, size_mm=100.0, layers=30, base=4):
    """Hg: (n,n) relief in 0..1, cu: (n,n) bool copper, boxes: [(x1,y1,x2,y2,cls)] in grid coords."""
    n = Hg.shape[0]; Z = base + layers + 3
    vol = (np.arange(Z)[:, None, None] < (base + Hg * layers)[None]).astype(np.float32)   # solid voxels under the surface
    v, f, _, _ = marching_cubes(gaussian_filter(np.pad(vol, 1), 0.8), 0.5); v = v - 1
    s = size_mm / n
    verts = np.stack([v[:, 2] * s, (n - v[:, 1]) * s, v[:, 0] * s * 0.35], 1).astype(np.float32)
    ix, iy = np.clip(np.round(v[:, 2]).astype(int), 0, n - 1), np.clip(np.round(v[:, 1]).astype(int), 0, n - 1)
    hh = cu[iy, ix].astype(np.uint8); cls = np.zeros(len(v), np.uint8)
    for x1, y1, x2, y2, c in boxes:
        cls[(v[:, 2] >= x1) & (v[:, 2] <= x2) & (v[:, 1] >= y1) & (v[:, 1] <= y2)] = c
    return verts, f.astype(np.int32), cls, hh, size_mm

def to_json(verts, faces, cls, hh, size):
    return dict(v=np.round(verts, 2).ravel().tolist(), f=faces.ravel().tolist(), c=cls.tolist(), h=hh.tolist(), size=size)

def stl_bytes(verts, faces):
    tri = verts[faces]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(faces), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]); rec['n'], rec['v'] = n, tri
    return b'\0' * 80 + np.uint32(len(faces)).tobytes() + rec.tobytes()
