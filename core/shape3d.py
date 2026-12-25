"""3D from ONE PCB photo.
 - Zoom: crop around a defect (or whole board) and enlarge it.
 - Shape from Shading (Pentland linear method, Lambertian surface, known light) -> relief from image brightness.
 - Shape from Texture: texel size (trace/pad width) varies across the image -> gradient of log(texel size) gives the surface tilt.
 - Copper mask step (copper raised) is blended in because single-image SfS alone is ambiguous (convex/concave, albedo)."""
import cv2, numpy as np
from skimage.morphology import skeletonize
from . import mesh as M

def region(r, defect=-1, zoom=4, min_side=96):
    g, m = r['gs'], r['ms']; H, W = g.shape
    if 0 <= defect < len(r['dets']):
        b = r['dets'][defect]['bbox']; cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
        s = min(max(min_side, b[2] - b[0], b[3] - b[1]) // 2, min(H, W) // 2)
        x0, y0 = int(np.clip(cx - s, 0, W - 2 * s)), int(np.clip(cy - s, 0, H - 2 * s)); x1, y1, z = x0 + 2 * s, y0 + 2 * s, int(zoom)
    else: x0, y0, x1, y1, z = 0, 0, W, H, 1
    up = lambda a, k: cv2.resize(a[y0:y1, x0:x1], None, fx=z, fy=z, interpolation=k)   # the "enlarge" step
    return up(g, cv2.INTER_CUBIC), up(m, cv2.INTER_LINEAR) > 127, (x0, y0, x1, y1), z

def sfs(g, slant=0.9, tilt=0.8, smooth=1.0, lam=0.05):
    """Pentland linear SfS: I - mean ~ (p cos(tilt) + q sin(tilt)) sin(slant)  ->  Z in the Fourier domain (regularised inverse)."""
    I = cv2.GaussianBlur(g.astype(np.float32) / 255, (0, 0), smooth); I = (I - I.mean()) / (I.std() + 1e-6)
    h, w = I.shape; WX, WY = np.meshgrid(np.fft.fftfreq(w) * 2 * np.pi, np.fft.fftfreq(h) * 2 * np.pi)
    A = -1j * np.sin(slant) * (WX * np.cos(tilt) + WY * np.sin(tilt))
    Z = np.fft.ifft2(np.fft.fft2(I) * np.conj(A) / (np.abs(A) ** 2 + lam)).real
    return np.clip(Z / (np.percentile(np.abs(Z), 99) + 1e-9), -1, 1)

def texture_gradient(ms):
    """Shape from Texture: fit log(texel size) = a*x + b*y + c over the whole board; texel size = local trace/pad width."""
    dt = cv2.distanceTransform(ms, cv2.DIST_L2, 3); ys, xs = np.nonzero(skeletonize(ms > 0)); w = 2 * dt[ys, xs]; ok = (w >= 2) & (w <= 40)
    if ok.sum() < 50: return 0., 0., 0.
    X = np.stack([xs[ok] / ms.shape[1] - .5, ys[ok] / ms.shape[0] - .5, np.ones(ok.sum())], 1); y = np.log(w[ok])
    c = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ c; k = np.abs(e) < 2 * e.std()
    c = np.linalg.lstsq(X[k], y[k], rcond=None)[0]; e = y[k] - X[k] @ c
    r2 = 1 - e.var() / (y[k].var() + 1e-9)           # how much of the texel-size variation the tilt plane explains
    return float(c[0]), float(c[1]), float(r2)

def build(r, defect=-1, method='hybrid', zoom=4, grid=128, size_mm=100.0):
    g, cu, (x0, y0, x1, y1), z = region(r, defect, zoom); h, w = g.shape
    step = cv2.GaussianBlur(cu.astype(np.float32), (0, 0), 1.2 * z)                    # copper raised, soft edges
    relief = sfs(g, smooth=1.0 * z)
    if np.corrcoef(relief.ravel(), step.ravel())[0, 1] < 0: relief = -relief           # fix the convex/concave ambiguity
    b, c, r2 = texture_gradient(r['ms']); gp = float(np.hypot(b, c)); conf = float(np.clip((r2 - .3) / .4, 0, 1))   # texel size also varies with the DESIGN, so low R2 => treat as flat
    yy, xx = np.mgrid[0:h, 0:w]; xn = (x0 + xx / z) / r['ms'].shape[1] - .5; yn = (y0 + yy / z) / r['ms'].shape[0] - .5
    plane = (b * xn + c * yn) / (gp + 1e-9) * min(1., gp / .15) * .12 * conf                  # tilt plane from the texel-size gradient (relative)
    r01 = .5 + .5 * relief
    H = step if method == 'mask' else (r01 + plane if method == 'sfs' else .6 * step + .3 * r01 + plane)
    H = (H - H.min()) / (np.ptp(H) + 1e-9)
    rs = lambda a: cv2.resize(a.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
    boxes = []
    for d in r['dets']:
        bx = d['bbox']; q = [(bx[0] - x0) * z * grid / w, (bx[1] - y0) * z * grid / h, (bx[2] - x0) * z * grid / w, (bx[3] - y0) * z * grid / h]
        if q[2] > 0 and q[3] > 0 and q[0] < grid and q[1] < grid: boxes.append((*q, d['cls']))
    cmap = lambda a: cv2.applyColorMap((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return dict(mesh=M.from_height(rs(H), rs(cu) > .5, boxes, size_mm),
                images=dict(zoomed_photo=g, shape_from_shading=cmap(r01), copper_mask=(cu * 255).astype(np.uint8), final_height=cmap(H)),
                info=dict(method=method, region='defect #%d' % (defect + 1) if 0 <= defect < len(r['dets']) else 'whole board', zoom=z,
                          texture_gradient_pct=round(100 * gp, 2), texture_tilt_deg=round(float(np.degrees(np.arctan2(-c, -b))), 1),
                          est_slant_deg=round(float(np.degrees(np.arctan(gp))) * conf, 2), texture_fit_r2=round(r2, 3),
                          texture_verdict='tilted' if conf > 0 else 'flat board (texture gradient not significant)'))
