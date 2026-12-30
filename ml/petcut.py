"""PetCut: a small network that cuts the pet out of a phone photo.
One pass gives: a soft mask, cat / dog / no pet, and a box around the head."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def cbr(i, o, k=3, s=1, g=1): return nn.Sequential(nn.Conv2d(i, o, k, s, k//2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU6(inplace=True))
def _div(v, d=8):
    n = max(d, int(v + d/2)//d*d); return n + d if n < .9*v else n

class Inv(nn.Module):
    def __init__(s, i, o, st, t):
        super().__init__(); h = round(i*t); s.identity = st == 1 and i == o; R = lambda: nn.ReLU6(inplace=True)
        a = [] if t == 1 else [nn.Conv2d(i, h, 1, bias=False), nn.BatchNorm2d(h), R()]
        s.conv = nn.Sequential(*a, nn.Conv2d(h, h, 3, st, 1, groups=h, bias=False), nn.BatchNorm2d(h), R(), nn.Conv2d(h, o, 1, bias=False), nn.BatchNorm2d(o))
    def forward(s, x): return x + s.conv(x) if s.identity else s.conv(x)

class Encoder(nn.Module):
    """MobileNetV2 without its classifier. Layer names match the public ImageNet weights."""
    def __init__(s, w=1.0):
        super().__init__(); c = _div(32*w); L = [cbr(3, c, 3, 2)]; s.taps, s.ch = [], []
        for t, o, n, st in ((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)):
            o = _div(o*w)
            for j in range(n): L.append(Inv(c, o, st if j == 0 else 1, t)); c = o
            if o in (_div(16*w), _div(24*w), _div(32*w), _div(96*w), _div(320*w)) and (t, n) in ((1, 1), (6, 2), (6, 3), (6, 1)) and len(L) in (2, 4, 7, 14, 18):
                s.taps.append(len(L)-1); s.ch.append(o)
        s.features = nn.Sequential(*L)
    def forward(s, x):
        out = []
        for i, m in enumerate(s.features):
            x = m(x)
            if i in s.taps: out.append(x)
        return out  # strides 2, 4, 8, 16, 32

class Up(nn.Module):
    def __init__(s, i, k, o): super().__init__(); s.lat = cbr(k, o, 1); s.inp = cbr(i, o, 1); s.mix = nn.Sequential(cbr(o, o, 3, g=o), cbr(o, o, 1), cbr(o, o, 3, g=o), cbr(o, o, 1))
    def forward(s, x, k): return s.mix(F.interpolate(s.inp(x), scale_factor=2., mode="bilinear", align_corners=False) + s.lat(k))

class PetCut(nn.Module):
    def __init__(s, w=1.0, d=(96, 64, 40, 24)):
        super().__init__(); s.enc = Encoder(w); c = s.enc.ch
        s.ctx = nn.Sequential(cbr(c[4], d[0], 1), cbr(d[0], d[0], 5, g=d[0]), cbr(d[0], d[0], 1))
        s.u4 = Up(d[0], c[3], d[0]); s.u3 = Up(d[0], c[2], d[1]); s.u2 = Up(d[1], c[1], d[2]); s.u1 = Up(d[2], c[0], d[3])
        s.rgb = cbr(3, 8, 3); s.last = nn.Sequential(cbr(d[3]+8, 16, 3), nn.Conv2d(16, 1, 1))
        s.kind = nn.Sequential(nn.Dropout(.2), nn.Linear(c[4], 3)); s.head = nn.Sequential(nn.Conv2d(d[1], 32, 1), nn.ReLU6(inplace=True), nn.Conv2d(32, 1, 1))
        s.size = nn.Sequential(nn.Linear(c[4], 64), nn.ReLU6(inplace=True), nn.Linear(64, 2))
    def forward(s, x, feat=False):
        f1, f2, f3, f4, f5 = s.enc(x); g = f5.mean((2, 3)); y = s.u4(s.ctx(f5), f4); y3 = s.u3(y, f3); y = s.u1(s.u2(y3, f2), f1)
        y = F.interpolate(y, scale_factor=2., mode="bilinear", align_corners=False); m = s.last(torch.cat([y, s.rgb(x)], 1))
        h = s.head(y3); n = h.shape[-1]; p = torch.softmax(h.flatten(1)*1.0, 1).view(-1, n, n)  # where the head is
        a = (torch.arange(n, device=x.device, dtype=x.dtype) + .5)/n; cx, cy = (p.sum(1)*a).sum(1), (p.sum(2)*a).sum(1); wh = torch.sigmoid(s.size(g))
        b = torch.cat([cx[:, None], cy[:, None], wh], 1)
        return (m, s.kind(g), b, g) if feat else (m, s.kind(g), b)  # box = centre x, centre y, width, height (0..1)

class _Safe:
    """The public weight files use an old format. Read them with a reader that only accepts plain tensors, never code."""
    import pickle as _p
    OK = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_tensor"), ("torch", "FloatStorage"), ("torch", "LongStorage")}
    class Unpickler(_p.Unpickler):
        def find_class(s, m, n):
            if (m, n) not in _Safe.OK: raise ValueError(f"refused {m}.{n}")
            return super().find_class(m, n)
    @staticmethod
    def load(f, **k): return _Safe.Unpickler(f, **k).load()

def load_imagenet(net, path):
    sd = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_Safe); sd = {k: v for k, v in sd.items() if k.startswith("features.")}
    r = net.enc.load_state_dict(sd, strict=True); return len(sd)

def alpha_target(T):
    """The dataset marks a thin 'not sure' ring around each pet. Ramp the target across it from background (0) to pet (1)."""
    import cv2
    fg, bg = (T == 1), (T == 2)
    if not fg.any() or not bg.any(): return fg.astype(np.float32)
    df = cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, 3); db = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, 3)
    return np.where(fg, 1, np.where(T == 3, db/(df+db+1e-6), 0)).astype(np.float32)
