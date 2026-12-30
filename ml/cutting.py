"""The same two-look cut-out as the web page (web/js/cut.js), written for many photos at once."""
import os, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1); POOL = ThreadPoolExecutor(os.cpu_count() or 2)
N, MEAN = 256, (0.485, 0.456, 0.406)
NAMES = ["area", "soft", "sure", "agree", "whole", "round", "touch", "pet"]

def window(im, cx, cy, side, out=N):
    f = side/out; sub = int(max(1, min(4, np.ceil(f)))); S = out*sub; k = S/side
    M = np.array([[k, 0, S/2-cx*k-.5+.5*k], [0, k, S/2-cy*k-.5+.5*k]], np.float32)
    big = cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=tuple(255*m for m in MEAN)).astype(np.float32)/255
    return big if sub == 1 else big.reshape(out, sub, out, sub, 3).mean((1, 3))

def blobs(on):
    """Number the 4-connected blobs. Returns labels (0 = outside) and sizes."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=4); size = st[:, cv2.CC_STAT_AREA].copy(); size[0] = 0; return lab, size
def tidy(m, keep=.2, hole=.006):
    lab, size = blobs(m > .5)
    if len(size) < 2: return m.copy(), 0.
    m = m.copy(); best = size.max(); share = best/size.sum(); small = size < keep*best; small[0] = False
    if small.any(): q = small[lab]; m[q] = np.minimum(m[q], .05)
    near, ns = blobs(m > .1); has = np.zeros(len(ns), bool); has[np.unique(near[m > .5])] = True; has[0] = True; m[~has[near]] = 0
    H, hs = blobs(m < .5); fill = hs < hole*m.size; fill[np.unique(np.concatenate([H[0], H[-1], H[:, 0], H[:, -1]]))] = False; fill[0] = False
    if fill.any(): m[fill[H]] = 1
    return m, share

def second_window(first, h, w):
    side = max(h, w); k = side/N; on = first > .5
    if not on.any(): return None
    ys, xs = np.where(on.any(1))[0], np.where(on.any(0))[0]; x0, x1, y0, y1 = xs[0], xs[-1]+1, ys[0], ys[-1]+1
    ox, oy = w/2-side/2, h/2-side/2; z = min(side*1.05, max((x1-x0)*k, (y1-y0)*k)*1.22+8); return ox+(x0+x1)/2*k, oy+(y0+y1)/2*k, z

def facts(p1, p2, win, h, w, pet):
    cx, cy, z = win; side = max(h, w); k, k2 = side/N, z/N; X, Y = cx-z/2, cy-z/2; ox, oy = w/2-side/2, h/2-side/2; on = p2 > .5; area = on.sum()
    q = np.pad(on, 1, constant_values=True); per = (on & ~(q[:-2, 1:-1] & q[2:, 1:-1] & q[1:-1, :-2] & q[1:-1, 2:])).sum(); soft = ((p2 > .1) & (p2 < .9)).sum()
    M = np.array([[k2/k, 0, (X-ox)/k+.5*k2/k-.5], [0, k2/k, (Y-oy)/k+.5*k2/k-.5]], np.float32); a = cv2.warpAffine(p1.astype(np.float32), M, (N, N), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) > .5
    x0, y0, x1, y1 = -X/k2, -Y/k2, (w-X)/k2, (h-Y)/k2; r = lambda v: int(np.floor(v+.5)); L, T, R, B = max(0, r(x0)), max(0, r(y0)), min(N-1, r(x1)-1), min(N-1, r(y1)-1); t = 0; fr = 0
    if y0 >= 0: fr += 1; t += on[min(N-1, T+1), L:R+1].sum()
    if y1 <= N: fr += 1; t += on[max(0, B-1), L:R+1].sum()
    if x0 >= 0: fr += 1; t += on[T:B+1, min(N-1, L+1)].sum()
    if x1 <= N: fr += 1; t += on[T:B+1, max(0, R-1)].sum()
    s = blobs(on)[1]
    return [area/N**2, soft/max(1, per), p2[on].mean() if area else 0, (on & a).sum()/max(1, (on | a).sum()), s.max()/max(1, s.sum()), per/np.sqrt(area) if area else 0, t/(R-L+B-T+2) if fr else 0, pet]

def sharp(x2, m):
    g = x2 @ np.array([.299, .587, .114], np.float32); c = m[1:-1, 1:-1]; ok = (np.minimum.reduce([c, m[1:-1, :-2], m[1:-1, 2:], m[:-2, 1:-1], m[2:, 1:-1]]) >= .9); l = (4*g[1:-1, 1:-1]-g[1:-1, :-2]-g[1:-1, 2:]-g[:-2, 1:-1]-g[2:, 1:-1])[ok]
    return float(l.std()) if l.size >= 50 else 0.

def two_looks(run, ims, bs=32, keep_masks=True):
    """run: batch (n,3,256,256) in 0..1 -> mask, kind, head, feat. ims: list of RGB uint8 arrays."""
    out = []
    for s in range(0, len(ims), bs):
        B = ims[s:s+bs]; hw = [i.shape[:2] for i in B]; put = lambda x: np.stack(list(x)).transpose(0, 3, 1, 2).copy()
        m1, k1, _, f1 = run(put(POOL.map(lambda i: window(i, i.shape[1]/2, i.shape[0]/2, max(i.shape[:2])), B))); t1 = list(POOL.map(lambda m: tidy(m[0])[0], m1)); W = [second_window(t, h, w) for t, (h, w) in zip(t1, hw)]
        x2 = put(POOL.map(lambda q: window(q[0], *(q[1] or (q[0].shape[1]/2, q[0].shape[0]/2, max(q[0].shape[:2])))), zip(B, W))); m2, k2, hb, f2 = run(x2)
        def one(j):
            h, w = hw[j]; kd = (k1[j]+k2[j])/2
            if W[j] is None: return dict(found=False, kind=k1[j], first=t1[j] if keep_masks else None, win=None, facts=[0]*7+[1-k1[j][2]], sharp=0., head=hb[j], feat=f2[j])
            sec, _ = tidy(m2[j, 0]); return dict(found=True, kind=kd, first=t1[j] if keep_masks else None, second=sec if keep_masks else None, win=W[j], facts=facts(m1[j, 0], m2[j, 0], W[j], h, w, 1-kd[2]), sharp=sharp(x2[j].transpose(1, 2, 0), sec), head=hb[j], feat=f2[j])
        out += list(POOL.map(one, range(len(B))))
    return out

def back(p, win, h, w):
    """Put a 256 window back on the photo."""
    cx, cy, z = win if win else (w/2, h/2, max(h, w)); f = N/z; M = np.array([[f, 0, N/2-cx*f+.5*f-.5], [0, f, N/2-cy*f+.5*f-.5]], np.float32)
    return cv2.warpAffine(p.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)

def iou(p, T): u = T != 3; a, b = (p > .5) & u, T == 1; return float((a & b).sum()/max(1, (a | b).sum()))

def onnx_run(path, threads=0):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    def f(x): r = [s.run(None, {"photo": x[i:i+1].astype(np.float32)}) for i in range(len(x))]; return [np.concatenate(v) for v in zip(*r)]
    return f
