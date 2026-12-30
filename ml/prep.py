"""Load Oxford-IIIT Pet once, resize, and keep it as compact arrays."""
import sys, os, re, json
import numpy as np, cv2
from multiprocessing import Pool
S = 320  # long side after resize, stored letterboxed top-left

def one(a):
    root, name = a
    im = cv2.imread(f"{root}/images/{name}.jpg", cv2.IMREAD_COLOR)
    tr = cv2.imread(f"{root}/annotations/trimaps/{name}.png", cv2.IMREAD_GRAYSCALE)
    if im is None or tr is None or im.shape[:2] != tr.shape: return None
    h, w = tr.shape; k = S / max(h, w); nw, nh = max(1, round(w*k)), max(1, round(h*k))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)[:, :, ::-1]
    tr = cv2.resize(tr, (nw, nh), interpolation=cv2.INTER_NEAREST)
    I = np.zeros((S, S, 3), np.uint8); T = np.zeros((S, S), np.uint8)  # 0 = padding
    I[:nh, :nw] = im; T[:nh, :nw] = tr
    box = [-1.0]*4
    x = f"{root}/annotations/xmls/{name}.xml"
    if os.path.exists(x):
        t = open(x).read()
        try: box = [float(re.search(f"<{k2}>(.*?)</{k2}>", t).group(1))*k for k2 in ("xmin", "ymin", "xmax", "ymax")]
        except Exception: pass
    return I, T, np.array([nh, nw]), np.array(box, np.float32)

def main(root, out):
    rows = []
    for split in ("trainval", "test"):
        for l in open(f"{root}/annotations/{split}.txt"):
            n, c, sp, b = l.split(); rows.append((n, int(c)-1, int(sp), split))
    with Pool(4) as p: res = p.map(one, [(root, r[0]) for r in rows], chunksize=64)
    empty = [i for i, r in enumerate(res) if r is not None and not (r[1] == 1).any()]  # a few outlines in the dataset mark no pet at all
    keep = [i for i, r in enumerate(res) if r is not None and i not in set(empty)]
    print("photos", len(rows), "usable", len(keep), "could not be read", sum(r is None for r in res), "empty outline in the dataset", len(empty), [rows[i][0] for i in empty])
    np.save(f"{out}/I.npy", np.stack([res[i][0] for i in keep])); np.save(f"{out}/T.npy", np.stack([res[i][1] for i in keep]))
    np.savez(f"{out}/meta.npz", hw=np.stack([res[i][2] for i in keep]), box=np.stack([res[i][3] for i in keep]),
             name=np.array([rows[i][0] for i in keep]), breed=np.array([rows[i][1] for i in keep]),
             species=np.array([rows[i][2] for i in keep]), split=np.array([rows[i][3] for i in keep]), empty=np.array([rows[i][3] for i in empty]))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
