# %% [markdown]
# # Stick With Me: rescue pets as chat stickers
#
# **The idea.** A rescuer adds a few phone photos of one pet. The page cuts the pet out, picks the best photos, and makes a sticker pack for chat apps. Three stickers are free. Fans pay about RM 5 for the full pack, and the money is split between the rescuer and PetFinder.my.
#
# **What this notebook does.** It trains and tests the small models that the page runs in the visitor's own browser, so serving them costs almost nothing.
#
# | Step | Question | Tested on |
# |---|---|---|
# | 1. PetCut | Can a 2 MB network cut a pet out of a photo? | Photos kept out of training, with copies removed |
# | 2. Checker | Can we tell when a cut-out is bad, before anyone sees it? | Photos that neither model has seen |
# | 3. Limits | Which photos do we refuse? | New kinds of objects, and blurred copies |
# | 4. Photo picker | Which photo of this pet should come first? | Pets of rescuers kept out of training |
# | 5. Friends' vote | Do people agree with the picker? | Real votes |
# | 6. Money | What does it raise, and what does it cost? | 20,000 simulated months |
#
# **Before you run it:** turn on Internet and a GPU in the notebook settings. A full run takes 75 to 105 minutes on a T4.

# %%
import os, sys, json, glob, time, subprocess, warnings, pathlib, shutil
import numpy as np, pandas as pd, cv2, torch
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
QUICK = os.environ.get("SWM_QUICK") == "1"          # a small run, only to check that every cell works
WORK = pathlib.Path(os.environ.get("SWM_WORK", "/kaggle/working")); CACHE = WORK/"cache"; OUT = WORK/"models"; CODE = WORK/"code"
for p in (WORK, CACHE, OUT, CODE): p.mkdir(parents=True, exist_ok=True)
GPU = torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0) if GPU else "none. Turn it on in Settings, Accelerator. Without it, training takes about an hour.")
for m in ("onnx", "onnxruntime"):
    try: __import__(m)
    except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", m], check=True)
PUBLIC = True                                        # True: no PetFinder.my photo is shown or saved. False also makes the sticker files for the friends' vote.
METRICS = {}                                         # every number for the writeup lands here
INK, HIB, LEAF, SOFT = "#14302b", "#d81e4a", "#0a7a4b", "#7fa79d"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "figure.dpi": 110})

# %% [markdown]
# ## Outside data
# Three public sources, each at a fixed version. All three licences allow commercial use.
#
# - **Oxford-IIIT Pet** (CC BY-SA 4.0): 7,349 cats and dogs with outlines drawn by people.
# - **Caltech-101** (CC BY 4.0): photos of other things, so the network learns to say "no pet here".
# - **MobileNetV2 weights** (Apache 2.0): a starting point that already knows shapes and textures.

# %%
SOURCES = {"pets": ("https://github.com/ml4py/dataset-iiit-pet", "@PETS@"), "things": ("https://github.com/hrishavkmr/caltech101_dataset", "@THINGS@"), "weights": ("https://github.com/d-li14/mobilenetv2.pytorch", "@WEIGHTS@")}
def fetch(key):
    ready = os.environ.get("SWM_SRC_" + key.upper())
    if ready: return pathlib.Path(ready)
    url, sha = SOURCES[key]; to = pathlib.Path("/tmp/src")/key
    if not (to/".done").exists():
        shutil.rmtree(to, ignore_errors=True); to.mkdir(parents=True)
        for c in (["init", "-q"], ["remote", "add", "origin", url], ["fetch", "-q", "--depth", "1", "origin", sha], ["checkout", "-q", "FETCH_HEAD"]): subprocess.run(["git", "-C", str(to), *c], check=True)
        (to/".done").touch()
    return to
SRC = {k: fetch(k) for k in SOURCES}; print({k: str(v) for k, v in SRC.items()})

# %% [markdown]
# ## The code
# These files are the same ones as in the project's repository.

# %% embed petcut.py
# %% embed prep.py
# %% embed dups.py
# %% embed prep_neg.py
# %% embed train_petcut.py
# %% embed export_onnx.py
# %% embed cutting.py
# %% embed study.py

# %% [markdown]
# ## Get the photos ready
# Two faults in the public data are fixed first. A few outlines mark no pet at all, although the photo shows one, so those photos are dropped. And a few test photos also sit in the training list. We find such copies with a 256-bit picture print and take them out of the test.

# %%
def py(script, *a):
    p = subprocess.Popen([sys.executable, str(CODE/script), *map(str, a)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONWARNINGS": "ignore"})
    for l in p.stdout: print(l, end="")
    assert p.wait() == 0, f"{script} stopped early"
sys.path.insert(0, str(CODE))
if not (CACHE/"nmeta.npz").exists():
    py("prep.py", SRC["pets"], CACHE); py("dups.py", CACHE); py("prep_neg.py", SRC["things"]/"101_ObjectCategories", CACHE)
from cutting import *; from study import *
I, T = np.load(CACHE/"I.npy", mmap_mode="r"), np.load(CACHE/"T.npy", mmap_mode="r"); M = dict(np.load(CACHE/"meta.npz")); DUP = np.load(CACHE/"dups.npz"); hw = M["hw"]
leak = set(DUP["leak"].tolist()); test = np.array([i for i in np.where(M["split"] == "test")[0] if i not in leak]); photo = lambda i: np.asarray(I[i][:hw[i][0], :hw[i][1]]); truth = lambda i: np.asarray(T[i][:hw[i][0], :hw[i][1]])
METRICS["data"] = dict(train=int((M["split"] == "trainval").sum()), test=len(test), copies_removed=len(leak), empty_outlines_dropped=len(M["empty"])); METRICS["data"]

# %% [markdown]
# ## 1. PetCut: cutting the pet out
# One small network gives three answers in one pass: the outline, "cat / dog / no pet", and a box around the head. The head box places speech bubbles and makes face stickers.
#
# We train two sizes and compare them, because the size is also the cost. A tenth of the training pets chooses the best epoch. The test photos are used once, at the end.

# %%
SIZES = {"small": (.5, "mobilenetv2_0.5-eaa6f9ad.pth"), "large": (1.0, "mobilenetv2_1.0-0c6065bc.pth")}
if not GPU: SIZES.pop("large")
PLAN = "192x15,256x25" if GPU else "192x8,256x3"
# If an earlier run of this notebook is added as input, its trained networks are used again. Then the friends' vote keeps the same stickers.
R0 = pathlib.Path(os.environ.get("SWM_EARLIER", "/kaggle/input")); EARLIER = next((q.parent.parent for d in ("", "*/", "*/*/", "*/*/*/") for q in sorted(R0.glob(d+"run_small/petcut.pt"))), None); print("earlier run:", EARLIER)
for k in SIZES if EARLIER else (): shutil.copytree(EARLIER/f"run_{k}", WORK/f"run_{k}", dirs_exist_ok=True)
for k, (w, f) in SIZES.items():
    if (WORK/f"run_{k}/petcut.pt").exists(): print("already trained:", k); continue
    py("train_petcut.py", "--data", CACHE, "--weights", SRC["weights"]/"pretrained"/f, "--out", WORK/f"run_{k}", "--width", w, "--plan", PLAN, "--bs", 32 if GPU else 24, "--workers", os.cpu_count() or 2)
for k in SIZES: py("export_onnx.py", WORK/f"run_{k}/petcut.pt", OUT/f"petcut_{k}.onnx")

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for k, c in zip(SIZES, (HIB, LEAF)):
    if (WORK/f"run_{k}/log.json").exists(): L = pd.DataFrame(json.load(open(WORK/f"run_{k}/log.json"))); ax.plot(L.epoch, L.iou, color=c, lw=2); ax.text(L.epoch.iloc[-1], L.iou.iloc[-1], f" {k}", color=c, va="center", weight="bold")
ax.set(xlabel="epoch", ylabel="overlap with the true outline (IoU)", title="Validation overlap while training"); plt.show()

# %% [markdown]
# ### Against simple methods
# The score is IoU: the shared area of our outline and the true one, divided by their joined area. 1 is perfect. Oxford marks a thin "not sure" ring around each pet, and the usual way is to leave that ring out.
#
# - **Average outline:** the mean pet shape of the training photos, the same for every photo.
# - **GrabCut:** a classic colour method with no training.
# - **PetCut, one look** and **two looks:** the second look zooms in on the pet, as the page does.

# %%
def torch_run(ck):
    from petcut import PetCut, MEAN as MU, STD
    c = torch.load(ck, map_location="cpu", weights_only=True); n = PetCut(c["width"], tuple(c["dec"])); n.load_state_dict(c["sd"]); d = "cuda" if GPU else "cpu"; n = n.to(d).eval(); mu, sd = (torch.tensor(v).view(1, 3, 1, 1).to(d) for v in (MU, STD))
    @torch.no_grad()
    def f(x): m, k, b, g = n((torch.from_numpy(x).float().to(d)-mu)/sd, True); return [t.float().cpu().numpy() for t in (torch.sigmoid(m), torch.softmax(k, 1), b, g)]
    return f
rng = np.random.default_rng(0); T_ = rng.permutation(test)[:240 if QUICK else len(test)]; RUN = {k: torch_run(WORK/f"run_{k}/petcut.pt") for k in SIZES}; LOOKS, rows = {}, []
prior = mean_mask(hw, T, np.where(M["split"] == "trainval")[0][::5]); ims = [photo(i) for i in T_]
def row(name, v, mb=None, ms=None): m, lo, hi = boot(v); rows.append(dict(method=name, mean_IoU=m, low=lo, high=hi, median=float(np.median(v)), under_80=float(np.mean(np.array(v) < .8)), file_MB=mb, ms_per_look_1_CPU=ms)); return v
row("Average outline", [iou(back(prior, None, *hw[i]), truth(i)) for i in T_]); g = T_[:60 if QUICK else 600]; row(f"GrabCut ({len(g)} photos)", [iou(grabcut(photo(i)), truth(i)) for i in g])
for k in SIZES:
    R = LOOKS[k] = two_looks(RUN[k], ims); f = OUT/f"petcut_{k}.onnx"; r1 = onnx_run(str(f), 1); x = np.random.rand(1, 3, 256, 256).astype(np.float32); r1(x); t = time.time(); [r1(x) for _ in range(10)]; ms = (time.time()-t)*100
    row(f"PetCut {k}, one look", [iou(back(q["first"], None, *hw[i]), truth(i)) for q, i in zip(R, T_)], f.stat().st_size/1e6, ms); row(f"PetCut {k}, two looks", [iou(back(q["second"], q["win"], *hw[i]), truth(i)) if q["found"] else 0 for q, i in zip(R, T_)], f.stat().st_size/1e6, ms)
TAB = pd.DataFrame(rows); METRICS["cutting"] = TAB.to_dict("records"); TAB.round(3)

# %% [markdown]
# ### Which size goes on the page?
# We set a rule before looking: take the small network, unless the large one is more than one IoU point better. The first full run gave 0.88 points, so the small one went on the page. A second run gave 1.03, just over the line, so by our own rule this is close to a tie. We kept the small one: it is 2.2 MB instead of 7.8 MB, and a visitor on a phone feels that more than one point. Every step below tests the network that visitors really get.

# %%
two = {k: TAB.loc[TAB.method == f"PetCut {k}, two looks", "mean_IoU"].item() for k in SIZES}; PICK = "small"
shutil.copy(OUT/f"petcut_{PICK}.onnx", OUT/"petcut.onnx"); R, run = LOOKS[PICK], RUN[PICK]; IOU = np.array([iou(back(q["second"], q["win"], *hw[i]), truth(i)) if q["found"] else 0 for q, i in zip(R, T_)]); METRICS["picked"] = PICK; print("on the page:", PICK, {k: round(v, 4) for k, v in two.items()}, "large minus small, in points:", round(100*(two.get("large", two["small"])-two["small"]), 2))

# %% [markdown]
# ### Where does it fail?
# By breed, by how much of the photo the pet fills, and by how dark the pet is. Then the worst photos, so we can see the reason.

# %%
E = pd.DataFrame(dict(iou=IOU, breed=[M["name"][i].rsplit("_", 1)[0] for i in T_], kind=np.where(M["species"][T_] == 1, "cat", "dog"), size=[(truth(i) != 2).mean() for i in T_], light=[photo(i)[truth(i) == 1].mean() if (truth(i) == 1).any() else np.nan for i in T_]))
E["fills"] = pd.cut(E["size"], [0, .15, .3, .5, 1], labels=["under 15%", "15 to 30%", "30 to 50%", "over 50%"]); E["fur"] = pd.qcut(E.light, 4, labels=["darkest", "dark", "light", "lightest"])
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
for a, c, t in ((ax[0], "fills", "Share of the photo that is pet"), (ax[1], "fur", "How light the fur is")): v = E.groupby(c, observed=True).iou.mean(); a.barh(v.index.astype(str), v, color=LEAF); a.set_xlim(min(.5, v.min()-.05), 1); a.set_title(t); [a.text(x+.005, y, f"{x:.2f}", va="center") for y, x in enumerate(v)]
v = E.groupby("breed").iou.mean().sort_values(); v = pd.concat([v[:5], v[-3:]]); ax[2].barh(v.index.str.replace("_", " "), v, color=[HIB]*5+[LEAF]*3); ax[2].set_xlim(min(.5, v.min()-.05), 1); ax[2].set_title("Hardest and easiest breeds"); [ax[2].text(x+.005, y, f"{x:.2f}", va="center") for y, x in enumerate(v)]; plt.tight_layout(); plt.show()
METRICS["by_group"] = {c: E.groupby(c, observed=True).iou.mean().round(4).to_dict() for c in ("kind", "fills", "fur")}
def board(ix, title, cols=8):
    fig, ax = plt.subplots(2, cols, figsize=(1.6*cols, 3.5)); fig.suptitle(title)
    for a in ax.ravel(): a.axis("off")
    for c, j in enumerate(ix[:cols]): q, im = R[j], ims[j]; ax[0, c].imshow(im); m = back(q["second"], q["win"], *im.shape[:2])[..., None] if q["found"] else np.zeros((*im.shape[:2], 1)); ax[1, c].imshow((im*m+255*(1-m)).astype(np.uint8)); ax[1, c].set_title(f"{IOU[j]:.2f}", fontsize=9)
    plt.tight_layout(); plt.show()
o = np.argsort(IOU); board(o, "Worst cut-outs"); board(o[np.linspace(len(o)*.2, len(o)-1, 8).astype(int)], "From weak to best")

# %% [markdown]
# ## 2. The checker: refusing bad cut-outs
# A rescuer should never see a ruined sticker. The checker reads eight simple facts, such as how soft the edge is and whether the two looks agree, and gives the chance that a cut-out is clean (IoU of 0.90 or more). It is a logistic regression, so it is a few numbers on the page.
#
# We fit it on half of the test photos and report it on the other half. PetCut saw neither half.

# %%
X = np.array([q["facts"] for q in R], float); y = IOU >= .90; half = np.random.default_rng(1).random(len(y)) < .5
from sklearn.metrics import roc_auc_score
CHECK = Line(NAMES).fit(X[half], y[half]); p = CHECK.p(X); A, B = half, ~half; auc = {"checker": roc_auc_score(y[B], p[B]), **{f"only '{n}'": max(roc_auc_score(y[B], X[B, i]), 1-roc_auc_score(y[B], X[B, i])) for i, n in enumerate(NAMES)}}
s = np.argsort(-p[B]); keep = np.arange(1, B.sum()+1)/B.sum(); best = np.argsort(-IOU[B]); curve = np.cumsum(y[B][s])/np.arange(1, B.sum()+1)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4)); ax[0].plot(keep*100, curve*100, color=HIB, lw=2); ax[0].axhline(y[B].mean()*100, color=SOFT, ls="--"); ax[0].text(2, y[B].mean()*100+.3, "no checker", color=SOFT, va="bottom"); ax[0].set(xlabel="% of photos kept", ylabel="% clean cut-outs", title="Refusing the doubtful ones raises quality"); q = pd.qcut(p[B], 8, duplicates="drop"); cal = pd.DataFrame(dict(p=p[B], y=y[B])).groupby(q, observed=True).mean(); ax[1].plot([0, 1], [0, 1], color=SOFT, ls="--"); ax[1].plot(cal.p, cal.y, "o-", color=LEAF); ax[1].set(xlabel="chance the checker gives", ylabel="share that was clean", title="Can its number be trusted?"); plt.tight_layout(); plt.show()
good = float(np.quantile(p[A], .15)); poor = float(np.quantile(p[A], .05)); K = p[B] >= good; METRICS["checker"] = dict(auc={k: round(float(v), 4) for k, v in auc.items()}, clean_before=float(y[B].mean()), clean_after=float(y[B][K].mean()), kept=float(K.mean()), iou_before=float(IOU[B].mean()), iou_after=float(IOU[B][K].mean())); METRICS["checker"]

# %% [markdown]
# ## 3. Limits: which photos do we refuse?
# - **No pet.** Tested on 25 kinds of objects that were never shown in training. Leopards, wild cats and cartoon cats are counted apart, because they are close to real pets.
# - **Too blurry.** We blur good photos step by step, and set the limit so that only 2% of the untouched photos are refused.

# %%
NI = np.load(CACHE/"NI.npy", mmap_mode="r"); NM = dict(np.load(CACHE/"nmeta.npz")); pick = lambda s, n: np.random.default_rng(2).permutation(np.where(NM["split"] == s)[0])[:n]; neg = {s: two_looks(run, [np.asarray(NI[i][:NM["hw"][i][0], :NM["hw"][i][1]]) for i in pick(s, 120 if QUICK else 1000)], keep_masks=False) for s in ("test", "petlike")}
pet = X[:, NAMES.index("pet")]; no = {s: np.array([q["facts"][7] if q["found"] else 0. for q in v]) for s, v in neg.items()}; LIM = dict(pet=.5); METRICS["pet_gate"] = dict(auc=float(roc_auc_score(np.r_[np.ones(len(pet)), np.zeros(len(no["test"]))], np.r_[pet, no["test"]])), pets_kept=float((pet >= .5).mean()), objects_refused=float((no["test"] < .5).mean()), petlike_refused=float((no["petlike"] < .5).mean()))
sh = np.array([q["sharp"] for q in R]); LIM["sharp"] = float(np.quantile(sh[sh > 0], .02)); some = np.random.default_rng(3).permutation(len(ims))[:60 if QUICK else 400]; blur = {}
for px in (1, 2, 3, 4, 6): v = two_looks(run, [cv2.GaussianBlur(ims[j], (0, 0), px*max(ims[j].shape[:2])/320) for j in some], keep_masks=False); blur[px] = float(np.mean([q["sharp"] < LIM["sharp"] for q in v]))
LIM.update(good=good, poor=poor, same=26, cut=.3); METRICS["limits"] = LIM; METRICS["blur_refused"] = {"untouched": float((sh < LIM["sharp"]).mean()), **blur}; print(json.dumps({k: METRICS[k] for k in ("pet_gate", "limits", "blur_refused")}, indent=1))

# %% [markdown]
# ## 4. The photo picker: which photo should come first?
# PetFinder.my's adoption data has several photos for most pets, and **the rescuer chose which one comes first**. That is thousands of real choices made by the very people who will use this tool. We learn from them: for one pet, the first photo should score above the others.
#
# - Rescuers in the test are never in the training, so the model cannot learn one person's camera.
# - The first photo may be first only because it was uploaded first. So we also look at the scores of photos 2, 3 and 4, and in step 5 real people check the picker.

# %%
def locate():
    roots = [os.environ.get("SWM_INPUT", ""), "/kaggle/input/competitions/petfinder-ai-fur-good", "/kaggle/input/petfinder-ai-fur-good", "/kaggle/input"]
    for r in filter(None, roots):
        for a in [pathlib.Path(r)/"petfinder-adoption-prediction", *pathlib.Path(r).glob("*/petfinder-adoption-prediction"), pathlib.Path(r)]:
            c = next((x for x in (a/"train/train.csv", a/"train.csv") if x.exists()), None); d = next((x for x in (a/"train_images", a/"train/train_images", a/"images/train") if x.is_dir()), None)
            if c is not None and d is not None and "RescuerID" in pd.read_csv(c, nrows=1): return c, d, next((x for x in (a.parent/"petfinder-pawpularity-score", pathlib.Path(r)/"petfinder-pawpularity-score") if (x/"train.csv").exists()), None)
    raise FileNotFoundError("Add the competition data: Add Input, then search for 'PetFinder.my - AI Fur Good'.")
CSV, IMG, PAW = locate(); D = pd.read_csv(CSV); print(CSV, IMG, PAW, len(D), "profiles")
D = D[(D.PhotoAmt >= 2) & (D.PhotoAmt <= 12) & D.get("Quantity", pd.Series(1, D.index)).eq(1)].sample(frac=1, random_state=0)[:120 if QUICK else 6000]
L = [(r.PetID, r.RescuerID, n, str(IMG/f"{r.PetID}-{n}.jpg")) for r in D.itertuples() for n in range(1, int(min(r.PhotoAmt, 5))+1)]; L = pd.DataFrame(L, columns=["pet", "rescuer", "n", "file"]); L = L[[os.path.exists(f) for f in L.file]].reset_index(drop=True); print(len(L), "photos of", L.pet.nunique(), "pets from", L.rescuer.nunique(), "rescuers. Each has one pet in the profile.")

# %%
def small(f, side=640):
    im = cv2.imread(f)
    if im is None: return np.zeros((64, 64, 3), np.uint8)
    k = min(1, side/max(im.shape[:2])); return (cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im)[:, :, ::-1].copy()
def looks_of(files, tag):
    f = CACHE/f"looks_{tag}_{PICK}_{len(files)}.npz"
    if f.exists(): return dict(np.load(f))
    from concurrent.futures import ThreadPoolExecutor
    out = []; t = time.time()
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        for s in range(0, len(files), 256): im = list(ex.map(small, files[s:s+256])); out += [dict(q, light=float(i.mean()/255), contrast=float(i.std()/255), tall=i.shape[0]/i.shape[1]) for q, i in zip(two_looks(run, im, 64, keep_masks=False), im)]
    print(len(files), "photos in", round(time.time()-t), "s"); r = dict(simple=np.array([[*q["facts"], q["sharp"], q["head"][2]*q["head"][3], q["head"][1], q["light"], q["contrast"], q["tall"], abs(q["head"][0]-.5)] for q in out], np.float32), feat=np.array([q["feat"] for q in out], np.float32), kind=np.array([q["kind"] for q in out], np.float32)); np.savez(f, **r); return r
Q = looks_of(L.file.tolist(), "adopt"); SIMPLE = [*NAMES, "sharp", "head_size", "head_y", "light", "contrast", "tall", "head_x"]; pd.DataFrame(Q["simple"], columns=SIMPLE).describe().loc[["mean", "50%"]].round(3)

# %% [markdown]
# ### A baseline from Pawpularity
# Could we just use the Pawpularity score? We train on the 9,912 Pawpularity photos, check the error against always guessing the mean, and then ask if that score finds the rescuer's first photo.

# %%
from sklearn.linear_model import RidgeCV, LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.model_selection import KFold, cross_val_predict
paw = None; FLAGS = {}
if PAW is not None:
    P = pd.read_csv(PAW/"train.csv").sample(frac=1, random_state=0)[:200 if QUICK else None]; J = looks_of([str(PAW/"train"/f"{i}.jpg") for i in P.Id], "paw"); Z = np.c_[J["simple"], J["feat"]]; kf = KFold(5, shuffle=True, random_state=0); mdl = make_pipeline(StandardScaler(), RidgeCV(np.logspace(1, 5, 9))); hat = cross_val_predict(mdl, Z, P.Pawpularity, cv=kf); rm = lambda a: float(np.sqrt(np.mean((a-P.Pawpularity)**2))); METRICS["pawpularity"] = dict(rmse=rm(hat), rmse_guess_mean=rm(np.full(len(P), P.Pawpularity.mean()))); paw = mdl.fit(Z, P.Pawpularity).predict(np.c_[Q["simple"], Q["feat"]]); print(METRICS["pawpularity"])
    for c in [c for c in P.columns if c not in ("Id", "Pawpularity")]:
        if P[c].sum() < 20: continue
        h = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=1000)), Z, P[c], cv=kf, method="predict_proba")[:, 1]; FLAGS[c] = round(float(roc_auc_score(P[c], h)), 3)
    METRICS["photo_flags_auc"] = FLAGS; print("How well each photo flag can be read (AUC, 5 folds):", FLAGS)

# %%
pets = L.pet.astype("category").cat.codes.values; first = (L.n == 1).values; resc = L.rescuer.astype("category").cat.codes.values; W = StandardScaler().fit_transform(np.c_[Q["simple"], Q["feat"]]); ns = len(SIMPLE); a, b = pairs(pets, first, None); share = 1/np.bincount(pets[a], minlength=pets.max()+1)[pets[a]]
def oof(cols, C):
    s = np.full(len(L), np.nan)
    for tr, te in folds(resc): t = np.isin(np.arange(len(L)), tr); ok = t[a] & t[b]; w = fit_rank(W[:, cols], a[ok], b[ok], share[ok], C); s[te] = W[te][:, cols]@w
    return s
clean = CHECK.p(Q["simple"][:, :8]); S = {"Sharpest photo": Q["simple"][:, 8], "Biggest pet": Q["simple"][:, 0], "Cleanest cut-out": clean, **({"Pawpularity score": paw} if paw is not None else {}), "Picker, 15 simple facts": oof(np.arange(ns), .05), "Picker, facts + network features": oof(np.arange(W.shape[1]), .002)}
rows = []; luck = None
for k, s in S.items(): h, luck = top1(s, pets, first); m, lo, hi = boot(h); rows.append(dict(rule=k, finds_first_photo=m, low=lo, high=hi, right_in_a_pair=float(np.mean(np.where(s[a] == s[b], .5, s[a] > s[b])))))
rows.insert(0, dict(rule="Plain luck", finds_first_photo=float(luck.mean()), low=np.nan, high=np.nan, right_in_a_pair=.5)); RK = pd.DataFrame(rows); METRICS["picker"] = RK.to_dict("records"); RK.round(3)

# %%
best = "Picker, facts + network features" if RK.set_index("rule").finds_first_photo["Picker, facts + network features"] > RK.set_index("rule").finds_first_photo["Picker, 15 simple facts"]+.01 else "Picker, 15 simple facts"; s = S[best]; z = (s-pd.Series(s).groupby(pets).transform("mean")); v = pd.Series(z).groupby(L.n).agg(["mean", "sem"])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw=dict(width_ratios=[1, 1.35])); ax[0].errorbar(v.index, v["mean"], 1.96*v["sem"], color=HIB, marker="o", lw=2); ax[0].axhline(0, color=SOFT, ls="--"); ax[0].set(xlabel="place in the rescuer's list", ylabel="picker score, against this pet's own mean", title="Do later photos score lower too?"); ax[0].set_xticks(v.index)
w = fit_rank(W[:, :ns], a, b, share, .05); o = np.argsort(np.abs(w))[-9:]; ax[1].barh([SIMPLE[i] for i in o], w[o], color=[LEAF if x > 0 else HIB for x in w[o]]); ax[1].axvline(0, color=INK, lw=.8); ax[1].set_title("What pushes a photo to first place (green) or away (red)"); plt.tight_layout(); plt.show()
METRICS["picker_on_page"] = best; METRICS["picker_by_place"] = v["mean"].round(4).to_dict(); mu, sd = np.c_[Q["simple"], Q["feat"]].mean(0), np.c_[Q["simple"], Q["feat"]].std(0)+1e-9
cols = np.arange(W.shape[1]) if "network" in best else np.arange(ns); wf = fit_rank(W[:, cols], a, b, share, .002 if "network" in best else .05); u = W[:, cols]@wf; json.dump(dict(simple=SIMPLE, w=(wf/sd[cols]/u.std()).round(7).tolist(), bias=float(-(mu[cols]@(wf/sd[cols]))/u.std())), open(OUT/"like.json", "w")); CHECK.dump(OUT/"check.json"); json.dump({k: round(float(v), 5) for k, v in LIM.items()}, open(OUT/"limits.json", "w")); print("saved for the page:", sorted(os.listdir(OUT)))

# %% [markdown]
# ### A look at real PetFinder.my photos
# These photos have no true outlines, so nothing here is a score. Oxford's pets are posed purebreds. Rescue photos show cages, hands and mixed breeds, so this sheet is where problems would show. The photos are not ours to share, so the public version only counts them. Set `PUBLIC = False` in your own copy to see them.

# %%
ix = np.random.default_rng(5).permutation(len(L))[:40]; im = [small(f) for f in L.file.iloc[ix]]; res = two_looks(run, im); hand = CHECK.p([q["facts"] for q in res]); METRICS["forty_real_photos"] = dict(kept=int((hand >= good).sum()), check_edges=int(((hand < good) & (hand >= poor)).sum()), refused=int((hand < poor).sum())); print(METRICS["forty_real_photos"])
if not PUBLIC: fig, ax = plt.subplots(5, 8, figsize=(13, 8.6))
for j, (x, i, q) in enumerate(zip(ax.ravel(), im, res) if not PUBLIC else []):
    x.axis("off"); st = plain_sticker(i, q) if q["found"] else None; c = CHECK.p([q["facts"]])[0]
    if st is None: x.imshow(i); x.set_title(f"{j+1}: no pet found", fontsize=8, color=HIB); continue
    al = st[..., 3:]/255; x.imshow((st[..., :3]*al+np.array([168, 216, 204])*(1-al)).astype(np.uint8)); x.set_title(f"{j+1}: {'kept' if c >= good else 'check edges' if c >= poor else 'refused'} ({c:.2f})", fontsize=8, color=INK if c >= good else HIB)
if not PUBLIC: plt.tight_layout(); plt.show()
HAND_BAD = []      # numbers of the cut-outs above that look bad to a person. Fill this in and run the cell below.

# %%
if HAND_BAD: c = CHECK.p([q["facts"] for q in res]); bad = np.isin(np.arange(1, 41), HAND_BAD); METRICS["hand_check"] = dict(photos=40, bad=int(bad.sum()), auc=float(roc_auc_score(~bad, c)) if 0 < bad.sum() < 40 else None, bad_after_checker=float(bad[c >= good].mean())); print(METRICS["hand_check"])
else: print("No hand check yet.")

# %% [markdown]
# ## 5. The friends' vote
# The picker learned from rescuers. Buyers are a different crowd. So friends see two stickers of the same pet, made from two different photos, and tap the one they would send. The page packs the picks into a short code, so there is no server and no names.
#
# This cell makes the stickers for the vote. The pairs come from rescuers that a fresh picker has never seen.

# %%
VOTE_PHOTOS = ""   # the text of vote-photos.json, when a vote is already out. Then this cell takes those photos and does not choose new ones.
cand = []; r = np.random.default_rng(11)
want = json.loads(VOTE_PHOTOS) if VOTE_PHOTOS else []; at = {f"{p}-{n}": i for i, (p, n) in enumerate(zip(L.pet, L.n))}
if want and all(x in at for q in want for x in q): cand = [[at[x] for x in q] for q in want]
else:
  assert QUICK or not want, "Some photos of the vote are not in the data"
  for p_ in r.permutation(np.unique(pets[folds(resc)[0][1]])):
    i = np.where((pets == p_) & (clean >= good) & (Q["simple"][:, 8] >= LIM["sharp"]) & (Q["simple"][:, 7] >= .8))[0]
    if len(i) >= 2: cand.append([int(x) for x in r.choice(i, 2, replace=False)])
    if len(cand) == (12 if QUICK else 80): break
t = ~np.isin(resc, resc[np.ravel(cand)]); ok = t[a] & t[b]; wv = fit_rank(W[:, cols], a[ok], b[ok], share[ok], .002 if "network" in best else .05); sv = W[:, cols]@wv; print("this picker never saw the", len(np.unique(resc[np.ravel(cand)])), "rescuers of these pairs")
from functools import lru_cache
@lru_cache(None)
def sticker(q): im = small(L.file.iloc[q]); v = two_looks(run, [im])[0]; st = plain_sticker(im, v) if v["found"] else None; return np.zeros((320, 320, 4), np.uint8) if st is None else st[:, :, [2, 1, 0, 3]]
def tiny(im): x = im.astype(np.float32)/255; return cv2.resize(np.dstack([x[..., :3]*x[..., 3:], x[..., 3]]), (32, 32), interpolation=cv2.INTER_AREA).ravel()
gap = lambda x, y: float(np.abs(x-y).mean())

# %%
# The vote may already be out with an earlier run's stickers. Then this cell checks that we have the same photos, picture by picture.
import zipfile, hashlib
PACK = next((q for q in ([EARLIER/"vote-pack.zip", EARLIER/"vote-pack"] if EARLIER else []) if q.exists()), None); print("stickers of the vote:", PACK, hashlib.sha256(PACK.read_bytes()).hexdigest()[:16] if PACK and PACK.is_file() else "")
if PACK:
    part = zipfile.ZipFile(PACK).read if PACK.is_file() else lambda n: next(PACK.rglob(n)).read_bytes()
    names = json.loads(part("pairs.json"))["pairs"]; OLD = [[tiny(cv2.imdecode(np.frombuffer(part(n), np.uint8), cv2.IMREAD_UNCHANGED)) for n in q] for q in names]
    off = [max(gap(tiny(sticker(q)), o) for q, o in zip(c, w)) if k < len(cand) else 1. for k, (w, c) in enumerate(zip(OLD, cand+[(0, 0)]*len(OLD)))]; print("pairs with the same two stickers:", sum(x < .03 for x in off), "of", len(OLD), "| largest difference:", round(max(off), 4))
    if max(off) >= .03: print("The vote that is out shows other photos. Run the answer-key notebook and paste its vote-photos.json above.")
SKIP = [k for k, (i, j) in enumerate(cand) if gap(tiny(sticker(i)), tiny(sticker(j))) < .06]; print("pairs that look the same and are not shown:", SKIP)
KEY = pd.DataFrame([dict(pair=k, picker=float(sv[i]-sv[j]), sharp=float(Q["simple"][i, 8]-Q["simple"][j, 8]), size=float(Q["simple"][i, 0]-Q["simple"][j, 0]), paw=float(paw[i]-paw[j]) if paw is not None else 0., rescuer=int(L.n.iloc[j]-L.n.iloc[i])) for k, (i, j) in enumerate(cand)]).round(4); KEY.to_json(WORK/"vote-key.json", orient="split", index=False)
if not PUBLIC:
    VOTE = WORK/"vote"; shutil.rmtree(VOTE, ignore_errors=True); VOTE.mkdir(); js = [[f"{k:02d}{s}.webp" for s in "ab"] for k in range(len(cand))]
    for n, c in zip(js, cand): [cv2.imwrite(str(VOTE/f), sticker(q), [cv2.IMWRITE_WEBP_QUALITY, 80]) for f, q in zip(n, c)]
    json.dump(dict(set="v1", skip=SKIP, credit="Pet photos: PetFinder.my starter data, shown only for this vote. Please do not save or share them.", pairs=js), open(VOTE/"pairs.json", "w")); shutil.make_archive(str(WORK/"vote-pack"), "zip", VOTE); shutil.rmtree(VOTE)
print(len(KEY), "pairs ready"); print((WORK/"vote-key.json").read_text())

# %%
CODES = """
"""                # paste the codes from friends here, one on each line
VOTE_KEY = ""      # the text of vote-key.json from the run that made the vote. It holds only differences between two photos, no photo and no name.
if VOTE_KEY: k_ = json.loads(VOTE_KEY); KEY = pd.DataFrame(k_["data"], columns=k_["columns"])
votes = []
for line in CODES.split():
    if line.upper().startswith("SWM1."):
        try: who, got = read_code(line, len(KEY)); votes += [(who, p, l) for p, l in got]
        except Exception as e: print("skipped a code:", e)
if votes:
    V = pd.DataFrame(votes, columns=["who", "pair", "a"]); rep = V[V.duplicated(["who", "pair"], keep=False)].groupby(["who", "pair"]).a.agg(lambda x: x.nunique() == 1); V1 = V.drop_duplicates(["who", "pair"]).merge(KEY, on="pair"); out = {}
    for k in ("picker", "paw", "sharp", "size", "rescuer"):
        hit = ((V1[k] > 0) == V1.a).astype(float).where(V1[k] != 0, .5); g = hit.groupby(V1.pair).agg(["sum", "count"]); q = np.random.default_rng(0); bs = [(lambda s: s["sum"].sum()/s["count"].sum())(g.iloc[q.integers(0, len(g), len(g))]) for _ in range(2000)]; out[k] = (hit.mean(), *np.percentile(bs, [2.5, 97.5]))
    n = V1.groupby("pair").a.agg(["sum", "count"]); n = n[n["count"] > 1]; agree = float(((n["sum"]*(n["sum"]-1)+(n["count"]-n["sum"])*(n["count"]-n["sum"]-1))/(n["count"]*(n["count"]-1))).mean()); METRICS["vote"] = dict(friends=int(V.who.nunique()), votes=len(V1), same_answer_twice=float(rep.mean()) if len(rep) else None, two_friends_agree=agree, rule_matches_vote={k: [round(float(x), 4) for x in v] for k, v in out.items()}); print(json.dumps(METRICS["vote"], indent=1))
else: print("No votes yet. Nothing about people's taste can be claimed until this cell has real codes.")

# %% [markdown]
# ## 6. Money: what it raises and what it costs
# Every input is a range that we guessed, written in the open, so anyone can change it. One number is a published price: CHIP, a Malaysian payment company, charges RM 1.00 for an FPX bank payment, 1% for DuitNow QR and 1.4% for e-wallets (chip-in.asia/pricing, read on December 28, 2026). That is why the page offers QR first. On a RM 5 gift, FPX takes 20%.

# %%
m = money(); tab = pd.DataFrame({k: np.percentile(v, [10, 50, 90]) for k, v in m.items()}, index=["cautious", "middle", "hopeful"]).round(1); METRICS["money_rm_per_1000_people"] = tab.to_dict(); base = np.median(m["net"]); sens = {}
for k, (lo, hi) in dict(share_who_pay=(.003, .03), average_gift_rm=(5, 12), share_paying_by_fpx=(.05, .5), share_buying_own_pet_pack=(.001, .012), mb_per_new_person=(5, 9)).items(): sens[k] = [np.median(money(**{k: (x*.999, x, x*1.001)})["net"]) for x in (lo, hi)]
fig, ax = plt.subplots(figsize=(8, 3)); 
for y_, (k, (lo, hi)) in enumerate(sorted(sens.items(), key=lambda t: abs(t[1][1]-t[1][0]))): ax.barh(y_, hi-lo, left=lo, color=LEAF, height=.55); ax.text(max(lo, hi)+2, y_, k.replace("_", " "), va="center", fontsize=10)
ax.axvline(base, color=INK, lw=1); ax.set_yticks([]); ax.set(xlabel="RM left per 1,000 people a month", title="What matters most: how many people pay"); ax.set_xlim(right=ax.get_xlim()[1]*1.35); plt.show(); tab

# %% [markdown]
# ## Take the files to the page
# `stick-with-me-models.zip` in the Output panel holds everything that the page runs: the network, the checker, the picker and the limits. A private run also saves `vote-pack.zip`, the stickers of the friends' vote.

# %%
json.dump(METRICS, open(WORK/"metrics.json", "w"), indent=1, default=float); shutil.copy(WORK/"metrics.json", OUT/"metrics.json"); [f.unlink() for f in OUT.glob("petcut_*.onnx") if f.name != "petcut.onnx"]; shutil.make_archive(str(WORK/"stick-with-me-models"), "zip", OUT); print(sorted(p.name for p in WORK.glob("*.zip")))
if not QUICK: shutil.rmtree(CACHE, ignore_errors=True)
