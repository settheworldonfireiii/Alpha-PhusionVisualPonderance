# copied from /scratch.global/radke149/seg_viz/scripts/gt_prep.py on 2026-12-18
"""GT datasets (user order 04/12: not SLAKE) -> 2D PNG images + per-class GT masks + items jsonl for the same wrappers.
Out: seg_viz/gt/prep/<ds>/{img/<id>.png, gt/<id>.npz (labels, masks)} and seg_viz/data/gt_<ds>_items.jsonl
(prompts = the GT class names present in that image, so each model is asked only for structures that are there;
absent-structure behaviour is measured separately on SLAKE already).
- montgomery : NLM chest X-rays, leftMask/rightMask -> 'left lung', 'right lung' (all 138 images)
- msd_liver  : MSD Task03 CT, label 1 liver / 2 liver tumor -> axial slice with the largest tumour area per volume
- msd_lung   : MSD Task06 CT, label 1 lung tumor -> slice with the largest tumour area
- msd_brain  : MSD Task01 MRI (FLAIR channel), 1 edema / 2 non-enhancing tumor / 3 enhancing tumor -> largest-tumour slice
CT window: soft tissue [-160, 240] HU (liver) or lung [-1000, 400] HU (lung); MRI: 1-99 percentile scaling.
Note: MSD is in the training data of several of the models (Medical-SAM3 / BiomedParse / UniBiomed list MSD tasks):
treat MSD scores as optimistic."""
import glob, json, os, sys, tarfile, zipfile
import numpy as np
from PIL import Image
G = "/scratch.global/radke149/seg_viz/gt"; D = "/scratch.global/radke149/seg_viz/data"
NMAX = int(os.environ.get("GT_NMAX", 60))

def save(ds, sid, img, labels, masks):
    P = f"{G}/prep/{ds}"; os.makedirs(f"{P}/img", exist_ok=True); os.makedirs(f"{P}/gt", exist_ok=True)
    Image.fromarray(img).convert("RGB").save(f"{P}/img/{sid}.png")
    np.savez_compressed(f"{P}/gt/{sid}.npz", labels=np.array(labels), masks=np.stack(masks))
    return {"id": sid, "image": f"{P}/img/{sid}.png", "prompts": labels, "gt": f"{P}/gt/{sid}.npz"}

def u8(x, lo, hi):
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

def montgomery():
    z = f"{G}/NLM-MontgomeryCXRSet.zip"
    if not os.path.exists(z): return []
    X = f"{G}/montgomery"; os.path.isdir(X) or zipfile.ZipFile(z).extractall(X)
    out = []
    for f in sorted(glob.glob(f"{X}/**/CXR_png/*.png", recursive=True))[:NMAX]:
        b = os.path.basename(f); root = f.split("CXR_png")[0]
        L = np.array(Image.open(f"{root}ManualMask/leftMask/{b}")) > 0
        Rm = np.array(Image.open(f"{root}ManualMask/rightMask/{b}")) > 0
        img = np.array(Image.open(f).convert("L"))
        # NLM masks: 'leftMask' = patient's left lung (image right side)
        out.append(save("montgomery", os.path.splitext(b)[0], img, ["left lung", "right lung"], [L, Rm]))
    return out

def msd(task, ds, names, window, channel=None):
    import nibabel as nib
    t = f"{G}/{task}.tar"
    if not os.path.exists(t): return []
    X = f"{G}/{task}"; os.path.isdir(X) or tarfile.open(t).extractall(G)
    out = []
    for f in sorted(glob.glob(f"{X}/labelsTr/*.nii.gz"))[:NMAX]:
        lab = np.asarray(nib.load(f).dataobj); vol = np.asarray(nib.load(f.replace("labelsTr", "imagesTr")).dataobj, np.float32)
        if channel is not None: vol = vol[..., channel]
        tum = np.isin(lab, [k for k in names if names[k].endswith(("tumor", "edema"))])
        z = int(np.argmax(tum.reshape(-1, tum.shape[2]).sum(0)))
        if not tum[..., z].any(): continue
        sl = np.rot90(vol[..., z]); lb = np.rot90(lab[..., z])
        img = u8(sl, *window) if window else u8(sl, *np.percentile(sl[sl > 0], [1, 99]))
        labels, masks = [], []
        for k, n in names.items():
            m = lb == k
            if m.any(): labels.append(n); masks.append(m)
        out.append(save(ds, os.path.basename(f).split(".")[0] + f"_z{z}", img, labels, masks))
    return out

os.makedirs(D, exist_ok=True)
for ds, fn in [("montgomery", montgomery),
               ("msd_liver", lambda: msd("Task03_Liver", "msd_liver", {1: "liver", 2: "liver tumor"}, (-160, 240))),
               ("msd_lung", lambda: msd("Task06_Lung", "msd_lung", {1: "lung tumor"}, (-1000, 400))),
               ("msd_brain", lambda: msd("Task01_BrainTumour", "msd_brain", {1: "brain edema", 2: "non-enhancing brain tumor",
                                                                        3: "enhancing brain tumor"}, None, channel=0))]:
    try:
        items = fn()
    except Exception as e:
        print("FAIL", ds, repr(e)[:300]); continue
    with open(f"{D}/gt_{ds}_items.jsonl", "w") as f:
        for it in items: f.write(json.dumps(it) + "\n")
    print(ds, len(items), "images")
