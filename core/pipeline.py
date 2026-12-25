"""PCB Inspector - Person 1 core: preprocessing, alignment, morphological detection, skeleton."""
import cv2, numpy as np
from skimage.morphology import skeletonize

CLS = {1: 'open', 2: 'short', 3: 'mousebite', 4: 'spur', 5: 'pin-hole', 6: 'spurious copper'}
COLORS = {1: (60, 60, 230), 2: (40, 150, 250), 3: (90, 200, 60), 4: (230, 110, 150), 5: (240, 150, 40), 6: (30, 210, 250)}  # BGR
CONFIG = dict(tophat=True, align=True, clean=True, diff_open=True, min_area=30)   # switches used by the ablation study
_SH = {'rect': cv2.MORPH_RECT, 'ellipse': cv2.MORPH_ELLIPSE, 'cross': cv2.MORPH_CROSS}
def K(shape, n): return cv2.getStructuringElement(_SH[shape], (n, n))
def to_gray(i): return cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) if i.ndim == 3 else i

# ---------- 1. Preprocessing ----------
def binarize(g):
    """Top-Hat/Bottom-Hat illumination flattening -> Otsu -> Opening/Closing."""
    g = cv2.GaussianBlur(g, (3, 3), 0); k = K('ellipse', 31)
    f = cv2.subtract(cv2.add(g, cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)), cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)) if CONFIG['tophat'] else g
    _, m = cv2.threshold(f, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if m.mean() > 127: m = 255 - m            # copper is the minority class
    if CONFIG['clean']:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K('rect', 3)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K('rect', 3))
    return m

# ---------- 2. Alignment (ORB + RANSAC homography) ----------
def align(tmpl, test):
    info = dict(matches=0, inliers=0, err_before=0.0, err_after=0.0, applied=False)
    o = cv2.ORB_create(2000); k1, d1 = o.detectAndCompute(tmpl, None); k2, d2 = o.detectAndCompute(test, None)
    if d1 is None or d2 is None: return test, info
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d2, d1)
    if len(m) < 12: return test, info
    s = np.float32([k2[x.queryIdx].pt for x in m]); d = np.float32([k1[x.trainIdx].pt for x in m])
    H, mk = cv2.findHomography(s, d, cv2.RANSAC, 3.0)
    if H is None: return test, info
    mk = mk.ravel() > 0; p = cv2.perspectiveTransform(s[None], H)[0]
    info.update(matches=len(m), inliers=int(mk.sum()),
                err_before=float(np.linalg.norm(s - d, axis=1)[mk].mean()), err_after=float(np.linalg.norm(p - d, axis=1)[mk].mean()))
    if abs(H[0, 0] - 1) > .1 or abs(H[1, 1] - 1) > .1 or abs(H[0, 2]) > 40 or abs(H[1, 2]) > 40: return test, info  # reject degenerate H
    if info['err_after'] > .9 * info['err_before']: return test, info   # only warp if it really helps
    info['applied'] = True
    return cv2.warpPerspective(test, H, (tmpl.shape[1], tmpl.shape[0])), info

def _box(x, y, w, h, m=15):
    cx, cy = x + w / 2, y + h / 2; hx, hy = max(m, w / 2 + 4), max(m, h / 2 + 4)   # context box ~ annotation style
    return [int(cx - hx), int(cy - hy), int(cx + hx), int(cy + hy)]

# ---------- 3. Morphological defect detection ----------
def _topo(m):
    sk = skeletonize(m > 0).astype(np.uint8); nb = _nb(sk)
    return int(((sk == 1) & (nb == 1)).sum()), int(((sk == 1) & (nb >= 3)).sum())   # endpoints, branches

def detect(mt, ms, min_area=None):
    """XOR difference -> connected components -> morphological rules per type + a morphological fingerprint (feat)."""
    min_area = CONFIG['min_area'] if min_area is None else min_area
    diff = cv2.bitwise_xor(mt, ms)
    if CONFIG['diff_open']: diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, K('rect', 3))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(diff)
    _, tl = cv2.connectedComponents(mt)
    dt = cv2.distanceTransform(mt, cv2.DIST_L2, 3)       # trace half-width map
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area: continue
        c = (lab_ == i).astype(np.uint8); cb = c > 0
        dil = cv2.dilate(c, K('rect', 5)) > 0; ring = dil & ~cb
        add = int((cb & (ms > 0) & (mt == 0)).sum()); mis = int((cb & (mt > 0) & (ms == 0)).sum())
        ids = set(np.unique(tl[dil])) - {0}
        ring_frac = float((ms[ring] > 0).mean()) if ring.sum() else 0.
        tw = float(2 * dt[cb & (mt > 0)].max()) if (cb & (mt > 0)).any() else 0.
        (_, _), (rw, rh), _ = cv2.minAreaRect(cv2.findNonZero(c))
        if add >= mis: cls = 2 if len(ids) >= 2 else 4 if len(ids) == 1 else 6     # short / spur / spurious copper
        elif ring_frac > .9: cls = 5                                                 # hole fully enclosed by copper
        else: cls = 1 if max(rw, rh) >= .8 * (tw if tw > 0 else 1) else 3          # spans trace width -> open, else mousebite
        cnt = max(cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        hull = cv2.contourArea(cv2.convexHull(cnt)); sol = float(cv2.contourArea(cnt) / hull) if hull else 1.
        bb = _box(x, y, w, h); cx, cy = (bb[0] + bb[2]) // 2, (bb[1] + bb[3]) // 2
        p = (slice(max(0, cy - 24), cy + 24), slice(max(0, cx - 24), cx + 24))
        ta, tb = _topo(mt[p]); sa, sb = _topo(ms[p])        # local topology change: endpoints / branches
        hu = cv2.HuMoments(cv2.moments(c, binaryImage=True)).ravel(); hu = (-np.sign(hu) * np.log10(np.abs(hu) + 1e-30)).tolist()
        feat = [a, sol, w, h, w / max(h, 1), add / (add + mis + 1e-9), len(ids), tw, ring_frac,
                float((mt[p] > 0).mean()), float((ms[p] > 0).mean()), sa - ta, sb - tb, cls] + hu   # 14 + 7 Hu = 21
        out.append(dict(cls=cls, name=CLS[cls], bbox=bb, area=int(a), solidity=round(sol, 3), feat=[float(v) for v in feat]))
    return out, diff

# ---------- 4. Skeleton analysis ----------
def _nb(s): return cv2.filter2D(s, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - s
def skeleton(m, prune_n=0):
    sk = skeletonize(m > 0).astype(np.uint8)
    for _ in range(prune_n): sk[(sk == 1) & (_nb(sk) <= 1)] = 0   # pruning: iteratively remove endpoints
    nb = _nb(sk)
    return sk * 255, int(((sk == 1) & (nb == 1)).sum()), int(((sk == 1) & (nb >= 3)).sum())

# ---------- Morphology Lab ----------
def lab(g, op, shape='rect', size=3):
    size = max(1, int(size)); k = K(shape, size)
    if op == 'thin': return skeleton(binarize(g))[0]
    M = cv2.morphologyEx
    ops = {'erode': lambda: cv2.erode(g, k), 'dilate': lambda: cv2.dilate(g, k),
           'open': lambda: M(g, cv2.MORPH_OPEN, k), 'close': lambda: M(g, cv2.MORPH_CLOSE, k),
           'gradient': lambda: M(g, cv2.MORPH_GRADIENT, k), 'tophat': lambda: M(g, cv2.MORPH_TOPHAT, k),
           'blackhat': lambda: M(g, cv2.MORPH_BLACKHAT, k), 'thicken': lambda: cv2.dilate(binarize(g), k),
           'otsu': lambda: binarize(g)}
    return ops[op]()

# ---------- Full run ----------
def draw(img, dets):
    o = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for d in dets:
        x1, y1, x2, y2 = d['bbox']; cv2.rectangle(o, (x1, y1), (x2, y2), COLORS[d['cls']], 2)
    return o

def tally(dets):
    cnt = {n: 0 for n in CLS.values()}
    for d in dets: cnt[d['name']] += 1
    return cnt

def inspect(tmpl_bgr, test_bgr, min_area=None):
    gt, gs = to_gray(tmpl_bgr), to_gray(test_bgr)
    if CONFIG['align']: gs_al, ainfo = align(gt, gs)
    else: gs_al, ainfo = gs, dict(matches=0, inliers=0, err_before=0.0, err_after=0.0, applied=False)
    mt, ms = binarize(gt), binarize(gs_al)
    dets, diff = detect(mt, ms, min_area)
    sk, ends, br = skeleton(ms, prune_n=3)
    base = cv2.cvtColor(gs_al, cv2.COLOR_GRAY2BGR) if ainfo['applied'] else test_bgr
    return dict(dets=dets, counts=tally(dets), align=ainfo, skeleton_stats=dict(endpoints=ends, branches=br),
                gt=gt, gs=gs_al, mt=mt, ms=ms, base=base,
                images=dict(overlay=draw(base, dets), original=test_bgr, processed=ms, difference=diff, skeleton=sk))
