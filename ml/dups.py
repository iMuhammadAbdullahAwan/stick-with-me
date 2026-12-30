"""Find near-identical photos so that no copy sits in both training and test."""
import sys, numpy as np, cv2
def dhash(im, hw):
    g = cv2.cvtColor(im[:hw[0], :hw[1]], cv2.COLOR_RGB2GRAY); s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).ravel())
if __name__ == "__main__":
    d = sys.argv[1]; I = np.load(f"{d}/I.npy", mmap_mode="r"); m = np.load(f"{d}/meta.npz")
    H = np.stack([dhash(np.asarray(I[i]), m["hw"][i]) for i in range(len(I))])
    B = np.unpackbits(H, axis=1).astype(np.float32); D = (B @ (1-B).T) + ((1-B) @ B.T)
    iu = np.triu_indices(len(B), 1); dd = D[iu]; print("pairs by distance", {t: int((dd <= t).sum()) for t in (0, 5, 10, 16, 20, 26, 32)})
    par = np.arange(len(B))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in zip(*(u[dd <= 20] for u in iu)): par[f(a)] = f(b)
    g = np.array([f(i) for i in range(len(B))]); tr = m["split"] == "trainval"
    cross = [i for i in range(len(B)) if not tr[i] and tr[g == g[i]].any()]
    print("test photos with a copy in training:", len(cross)); np.savez(f"{d}/dups.npz", group=g, leak=np.array(cross))
    k = np.argsort(dd)[::1][:0]
