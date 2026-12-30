"""Tests and small models around the cut-out network. Everything here is also used by the web page."""
import json, numpy as np, cv2
from cutting import N, NAMES, back, iou, window

# ---------- simple ways to cut out a pet, to compare with
def mean_mask(I_hw, T, idx):
    """The average pet outline of the training photos. No looking at the photo at all."""
    a = np.zeros((N, N), np.float64)
    for i in idx:
        h, w = I_hw[i]; t = np.zeros((h, w, 3), np.uint8); t[np.asarray(T[i][:h, :w]) != 2] = 255; f = N/max(h, w); M = np.array([[f, 0, N/2-w/2*f], [0, f, N/2-h/2*f]], np.float32); a += cv2.warpAffine(t, M, (N, N))[:, :, 0]/255
    return (a/len(idx)).astype(np.float32)
def grabcut(im, side=160):
    """A classic method with no training: guess that the pet is in the middle 84% of the photo."""
    h, w = im.shape[:2]; k = side/max(h, w); s = cv2.resize(im, (max(8, round(w*k)), max(8, round(h*k))), interpolation=cv2.INTER_AREA); H, W = s.shape[:2]; m = np.zeros((H, W), np.uint8)
    try: cv2.setRNGSeed(1); cv2.grabCut(s, m, (int(.08*W), int(.08*H), int(.84*W), int(.84*H)), np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error: pass
    return cv2.resize(((m == 1) | (m == 3)).astype(np.float32), (w, h))

def boot(x, f=np.mean, n=2000, seed=0):
    x = np.asarray(x); r = np.random.default_rng(seed); v = [f(x[r.integers(0, len(x), len(x))]) for _ in range(n)]; return float(f(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

# ---------- the cut-out checker: is this cut-out clean enough to sell?
class Line:
    """Logistic regression with safe input ranges, small enough to ship as a few numbers."""
    def __init__(s, names, C=1.0): s.names, s.C = list(names), C
    def fit(s, X, y):
        from sklearn.linear_model import LogisticRegression
        X = np.asarray(X, float); s.lo, s.hi = np.percentile(X, 1, 0), np.percentile(X, 99, 0); Z = np.clip(X, s.lo, s.hi); s.mean, s.sd = Z.mean(0), Z.std(0)+1e-9; m = LogisticRegression(C=s.C, max_iter=2000).fit((Z-s.mean)/s.sd, y); s.w, s.bias = m.coef_[0], float(m.intercept_[0]); return s
    def p(s, X): return 1/(1+np.exp(-(((np.clip(np.asarray(X, float), s.lo, s.hi)-s.mean)/s.sd)@s.w+s.bias)))
    def dump(s, path=None, **extra):
        d = dict(names=s.names, w=s.w.round(5).tolist(), bias=round(s.bias, 5), mean=s.mean.round(6).tolist(), sd=s.sd.round(6).tolist(), lo=s.lo.round(6).tolist(), hi=s.hi.round(6).tolist(), **extra)
        if path: json.dump(d, open(path, "w"))
        return d

# ---------- the photo picker: which photo of this pet should come first?
def pairs(pet, first, rng):
    """(better, worse) index pairs: the photo a rescuer put first against each other photo of the same pet."""
    a, b = [], []
    for p in np.unique(pet):
        i = np.where(pet == p)[0]; f = i[first[i]]
        if len(f) != 1 or len(i) < 2: continue
        for j in i[~first[i]]: a.append(f[0]); b.append(j)
    return np.array(a), np.array(b)
def folds(groups, k=5):
    """Split whole groups into k parts of about the same size. Ties are sorted the same way on every machine, which GroupKFold does not promise."""
    g, at, n = np.unique(groups, return_inverse=True, return_counts=True); load, part = np.zeros(k), np.zeros(len(g), int)
    for i in np.argsort(-n, kind="stable"): j = int(np.argmin(load)); load[j] += n[i]; part[i] = j
    return [(np.where(part[at] != j)[0], np.where(part[at] == j)[0]) for j in range(k)]
def fit_rank(X, a, b, w=None, C=.05, seed=0):
    from sklearn.linear_model import LogisticRegression
    r = np.random.default_rng(seed); s = r.choice([-1, 1], len(a)); D = (X[a]-X[b])*s[:, None]; return LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(D, s > 0, sample_weight=w).coef_[0]
def top1(score, pet, first):
    """How often the photo with the best score is the one the rescuer put first. Ties share the win. Also gives plain luck."""
    hit, luck = [], []
    for p in np.unique(pet):
        i = np.where(pet == p)[0]
        if len(i) < 2 or first[i].sum() != 1: continue
        s = score[i]; best = s >= s.max()-1e-12; hit.append(float((best & first[i]).sum()/best.sum())); luck.append(1/len(i))
    return np.array(hit), np.array(luck)

# ---------- stickers for the friends' vote
def plain_sticker(im, r, size=320, edge=8):
    h, w = im.shape[:2]; cx, cy, z = r["win"]; R = min(640, max(64, int(round(z)))); big = window(im, cx, cy, z, R); a = cv2.resize(r["second"], (R, R), interpolation=cv2.INTER_LINEAR); a = np.clip((a-.25)/.5, 0, 1)
    k = R/z; yy, xx = np.mgrid[0:R, 0:R]; X, Y = cx-z/2+(xx+.5)/k, cy-z/2+(yy+.5)/k; a[(X < 0) | (Y < 0) | (X > w) | (Y > h)] = 0; on = a > .3; ys, xs = np.where(on.any(1))[0], np.where(on.any(0))[0]
    if not len(ys): return None
    c, ca = big[ys[0]:ys[-1]+1, xs[0]:xs[-1]+1], a[ys[0]:ys[-1]+1, xs[0]:xs[-1]+1]; f = (size-2*edge-8)/max(ca.shape); nh, nw = max(1, round(ca.shape[0]*f)), max(1, round(ca.shape[1]*f)); it = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC; c, ca = np.clip(cv2.resize(c, (nw, nh), interpolation=it), 0, 1), cv2.resize(ca, (nw, nh), interpolation=cv2.INTER_LINEAR)
    C, A = np.ones((size, size, 3), np.float32), np.zeros((size, size), np.float32); y, x = (size-nh)//2, (size-nw)//2; C[y:y+nh, x:x+nw] = c; A[y:y+nh, x:x+nw] = ca; d = cv2.distanceTransform((A <= .5).astype(np.uint8), cv2.DIST_L2, 5); E = np.clip(edge+.5-d, 0, 1)
    al = np.maximum(E, A); rgb = C*A[..., None]+(1-A[..., None]); return (np.dstack([rgb, al])*255).round().astype(np.uint8)

# ---------- friends' votes
AL = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
def read_code(code, n_pairs):
    """Vote code from the page: SWM1.<friend>.<packed picks>.<check>. Returns (friend, [(pair, picked_left)])."""
    k, who, body, chk = code.strip().upper().split("."); assert k == "SWM1"; v = 7
    for ch in who+body: v = (v*31+AL.index(ch)) % 1024
    assert AL[v >> 5]+AL[v & 31] == chk, "the code was not copied whole"; out = []
    for i in range(0, len(body), 2): q = AL.index(body[i])*32+AL.index(body[i+1]); out.append((q >> 1, bool(q & 1)))
    assert all(p < n_pairs for p, _ in out); return who, out

# ---------- money
def money(n=20000, seed=0, **over):
    """Money per 1,000 people who open a pet's page in a month. Every range is a guess written down, not a fact."""
    r = np.random.default_rng(seed); tri = lambda k, d: r.triangular(*over.get(k, d), n)
    pay = tri("share_who_pay", (.003, .01, .03)); gift = tri("average_gift_rm", (5, 7, 12)); fpx = tri("share_paying_by_fpx", (.05, .2, .5)); own = tri("share_buying_own_pet_pack", (.001, .004, .012)); own_rm = tri("own_pet_pack_rm", (8, 10, 15))
    a = 1000*pay; b = 1000*own; gross = a*gift+b*own_rm; fee = (a+b)*fpx*1.0+gross*(1-fpx)*.012; mb = tri("mb_per_new_person", (5, 6, 9)); host = tri("usd_per_gb", (0, .01, .09))*mb*1000/1024*4.1; server = tri("server_rm_per_1000", (.1, .5, 2.0))
    return dict(gross=gross, fee=fee, running=host+server, net=gross-fee-host-server)
