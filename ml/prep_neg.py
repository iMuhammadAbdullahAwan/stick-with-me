"""Photos with no cat or dog (Caltech-101, CC BY 4.0). Split by class, so test objects are new kinds of thing."""
import sys, os, zlib, numpy as np, cv2
S = 320
PETLIKE = {"dalmatian", "wild_cat", "Leopards", "cougar_face", "cougar_body", "BACKGROUND_Google", "snoopy", "garfield"}
def main(root, out, per=40):
    X, HW, N, C = [], [], [], []
    for c in sorted(os.listdir(root)):
        if not os.path.isdir(f"{root}/{c}"): continue
        for f in sorted(os.listdir(f"{root}/{c}"))[:per]:
            im = cv2.imread(f"{root}/{c}/{f}")
            if im is None: continue
            h, w = im.shape[:2]; k = S/max(h, w); nw, nh = round(w*k), round(h*k)
            I = np.zeros((S, S, 3), np.uint8); I[:nh, :nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)[:, :, ::-1]
            X.append(I); HW.append((nh, nw)); N.append(f); C.append(c)
    C = np.array(C); sp = np.array(["petlike" if c in PETLIKE else ("test" if zlib.crc32(c.encode()) % 10 < 3 else "train") for c in C])
    np.save(f"{out}/NI.npy", np.stack(X)); np.savez(f"{out}/nmeta.npz", hw=np.array(HW), cls=C, split=sp)
    print({s: (int((sp == s).sum()), len(set(C[sp == s]))) for s in set(sp)})
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
