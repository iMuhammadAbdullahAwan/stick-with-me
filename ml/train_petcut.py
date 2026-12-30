"""Train PetCut. Val photos choose the checkpoint. Test photos are never touched here."""
import sys, os, time, json, argparse, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from petcut import PetCut, load_imagenet, alpha_target, MEAN, STD
cv2.setNumThreads(1); FILL = tuple(int(255*m) for m in MEAN)

class Data(torch.utils.data.Dataset):
    def __init__(s, d, idx, size, train, neg=0.0):
        s.I = np.load(f"{d}/I.npy", mmap_mode="r"); s.T = np.load(f"{d}/T.npy", mmap_mode="r"); s.m = dict(np.load(f"{d}/meta.npz"))
        s.idx, s.size, s.train, s.neg = idx, size, train, neg
        if neg: s.NI = np.load(f"{d}/NI.npy", mmap_mode="r"); q = np.load(f"{d}/nmeta.npz"); s.nh = q["hw"]; s.ni = np.where(q["split"] == "train")[0]
    def __len__(s): return len(s.idx)
    def window(s, r, h, w, A):
        side = max(h, w)
        if not s.train: return w/2, h/2, side
        tot = A.sum() if A is not None else 0
        for _ in range(8):
            z = side*r.uniform(.5, 1.12); cx, cy = r.uniform(min(z/2, w/2), max(w-z/2, w/2)), r.uniform(min(z/2, h/2), max(h-z/2, h/2))
            if tot == 0: break
            x0, y0 = int(max(0, cx-z/2)), int(max(0, cy-z/2)); a = A[y0:int(cy+z/2)+1, x0:int(cx+z/2)+1].sum()
            if a > .35*tot: break
        else: cx, cy, z = w/2, h/2, side
        return cx, cy, z
    def __getitem__(s, k):
        r = np.random.default_rng((int(torch.randint(2**31, (1,))), k)) if s.train else None; S = s.size
        isneg = s.train and r.random() < s.neg
        if isneg:
            i = r.choice(s.ni); h, w = s.nh[i]; im = np.asarray(s.NI[i][:h, :w]); A = None; T = np.full((h, w), 2, np.uint8); box = np.full(4, -1.); kind = 2
        else:
            i = s.idx[k]; h, w = s.m["hw"][i]; im = np.asarray(s.I[i][:h, :w]); T = np.asarray(s.T[i][:h, :w]); A = T != 2; box = s.m["box"][i].copy(); kind = int(s.m["species"][i])-1
        al = alpha_target(T); known = np.where(T == 3, .5, 1.).astype(np.float32); cx, cy, z = s.window(r, h, w, A); f = S/z
        M = np.array([[f, 0, S/2-cx*f], [0, f, S/2-cy*f]], np.float32)
        if s.train and r.random() < .5: M[0] = -M[0]; M[0, 2] += S
        inter = cv2.INTER_AREA if f < .8 else cv2.INTER_LINEAR
        im = cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=FILL); al = cv2.warpAffine(al, M, (S, S), flags=cv2.INTER_LINEAR); known = cv2.warpAffine(known, M, (S, S), flags=cv2.INTER_NEAREST, borderValue=.15)
        if box[0] >= 0:
            q = np.array([[box[0], box[1], 1], [box[2], box[3], 1]]) @ M.T; x = np.sort(q[:, 0]); y = np.sort(q[:, 1]); ok = x[0] > -.05*S and y[0] > -.05*S and x[1] < 1.05*S and y[1] < 1.05*S
            box = np.array([x.mean(), y.mean(), x[1]-x[0], y[1]-y[0]])/S if ok else np.full(4, -1.)
        im = im.astype(np.float32)/255
        if s.train:
            im = im*r.uniform(.65, 1.35) + r.uniform(-.08, .08); g = im.mean(2, keepdims=True); im = g + (im-g)*r.uniform(.4, 1.5); m = im.mean(); im = m + (im-m)*r.uniform(.7, 1.3); im = im*r.uniform(.9, 1.1, (1, 1, 3))
            if r.random() < .2: im = cv2.GaussianBlur(im.astype(np.float32), (0, 0), r.uniform(.5, 1.6))
            if r.random() < .2: im = im + r.normal(0, r.uniform(.01, .05), im.shape)
        im = (np.clip(im, 0, 1)-MEAN)/STD
        return im.transpose(2, 0, 1).astype(np.float32), al[None], known[None], kind, box.astype(np.float32)

def loss_fn(o, y, kn, kind, box):
    m, k, b = o; p = torch.sigmoid(m); bce = (F.binary_cross_entropy_with_logits(m, y, reduction="none")*kn).sum()/kn.sum()
    pet = kind < 2; P, Y = (p*kn)[pet].flatten(1), (y*kn)[pet].flatten(1); dice = (1-(2*(P*Y).sum(1)+1)/((P*P).sum(1)+(Y*Y).sum(1)+1)).mean() if pet.any() else 0
    ok = box[:, 0] >= 0; hb = F.smooth_l1_loss(b[ok], box[ok], beta=.03) if ok.any() else 0
    return bce + dice + .25*F.cross_entropy(k, kind) + 2*hb

@torch.no_grad()
def evaluate(net, dl):
    net.eval(); I, K, B = [], [], []; dev = next(net.parameters()).device
    for x, y, kn, kind, box in dl:
        m, k, b = (t.cpu() for t in net(x.to(dev))); p, t, u = m > 0, y > .5, kn > .9; I += [((p & t & u).sum((1, 2, 3))/((p | t) & u).sum((1, 2, 3)).clamp(min=1))]; K += [(k[:, :2].argmax(1) == kind).float()]
        ok = box[:, 0] >= 0; B += [((b[ok, :2]-box[ok, :2]).norm(dim=1)/box[ok, 2:].mean(1))]
    I = torch.cat(I); return dict(iou=float(I.mean()), med=float(I.median()), bad=float((I < .8).float().mean()), species=float(torch.cat(K).mean()), head_off=float(torch.cat(B).median()))

def split(d, seed=7):
    m = np.load(f"{d}/meta.npz"); g = np.load(f"{d}/dups.npz")["group"]; tv = np.where(m["split"] == "trainval")[0]; r = np.random.default_rng(seed); u = np.unique(g[tv]); r.shuffle(u); v = set(u[:len(u)//10])
    return np.array([i for i in tv if g[i] not in v]), np.array([i for i in tv if g[i] in v])

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data"); a.add_argument("--weights"); a.add_argument("--out"); a.add_argument("--width", type=float, default=.5); a.add_argument("--plan", default="192x8,256x5"); a.add_argument("--bs", type=int, default=24); a.add_argument("--lr", type=float, default=2e-3); a.add_argument("--limit", type=int, default=0); a.add_argument("--workers", type=int, default=2)
    a = a.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(7); dev = "cuda" if torch.cuda.is_available() else "cpu"
    dec = (96, 64, 40, 24) if a.width >= 1 else (64, 48, 32, 16); net = PetCut(a.width, dec); load_imagenet(net, a.weights); net = net.to(dev, memory_format=torch.channels_last)
    tr, va = split(a.data); tr = tr[:a.limit] if a.limit else tr; plan = [tuple(map(int, p.split("x"))) for p in a.plan.split(",")]; per = len(tr)//a.bs; total = sum(e for _, e in plan)*per
    enc = [p for n, p in net.named_parameters() if n.startswith("enc.")]; rest = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([dict(params=enc, lr=a.lr*.3), dict(params=rest, lr=a.lr)], weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr*.3, a.lr], total_steps=total+1, pct_start=.12)
    ema = PetCut(a.width, dec); ema.load_state_dict(net.state_dict()); ema = ema.to(dev).eval(); best = 0; ep = 0; t0 = time.time(); log = []
    print("train", len(tr), "val", len(va), "steps", total, flush=True)
    for size, E in plan:
        dl = torch.utils.data.DataLoader(Data(a.data, tr, size, True, .14), a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
        for _ in range(E):
            net.train(); L = 0
            for n, (x, y, kn, kind, box) in enumerate(dl):
                x = x.to(dev, memory_format=torch.channels_last); l = loss_fn(net(x), y.to(dev), kn.to(dev), kind.to(dev), box.to(dev)); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step(); sch.step(); L += float(l.detach())
                with torch.no_grad():
                    for p, q in zip(ema.state_dict().values(), net.state_dict().values()):
                        if p.dtype.is_floating_point: p.lerp_(q.detach(), .01 if sch.last_epoch > 200 else .1)
                        else: p.copy_(q)
                if n % 40 == 39: print(f"  ep{ep} {n+1}/{per} loss {L/(n+1):.3f} {time.time()-t0:.0f}s", flush=True)
            ep += 1; ve = evaluate(ema, torch.utils.data.DataLoader(Data(a.data, va, 256, False), 32, num_workers=a.workers)); log.append(dict(epoch=ep, size=size, loss=L/per, **ve)); print(json.dumps(log[-1]), f"{time.time()-t0:.0f}s", flush=True)
            if ve["iou"] > best: best = ve["iou"]; torch.save(dict(width=a.width, dec=dec, sd={k: v.cpu() for k, v in ema.state_dict().items()}, val=ve, epoch=ep), f"{a.out}/petcut.pt")
            json.dump(log, open(f"{a.out}/log.json", "w"))
