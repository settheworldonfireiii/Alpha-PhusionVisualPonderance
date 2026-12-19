# copied from /scratch.global/radke149/seg_viz/scripts/gt_eval.py on 2026-12-18
"""Scores of every model on the GT datasets (gt_prep.py). Per class: Dice of the mask (mask models), and IoU of the
box (mask models: the predicted mask's bounding box; MedROV: its best box for that class) against the GT mask's bounding
box, plus Acc@0.5 = share of (image, class) with box IoU >= 0.5. Missing prediction (empty mask / no box) counts 0.
Writes seg_viz/results/gt_report.txt and .json."""
import glob, json, os
import numpy as np
B = "/scratch.global/radke149/seg_viz"
MODELS = ["medrov", "yolo_ft", "medsam3", "unibiomed", "biomedparse", "medclipsam2"]
MODELS += sorted(os.path.basename(d) for d in glob.glob(f"{B}/data/out/*_box_*") if os.path.isdir(d))  # user 06/12: box from X -> Medical-SAM3

def bbox(m):
    ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)

def iou(a, b):
    if a is None or b is None: return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0

res, lines = {}, []
for f in sorted(glob.glob(f"{B}/data/gt_*_items.jsonl")):
    ds = os.path.basename(f)[3:-12]
    items = [json.loads(l) for l in open(f)]
    for mdl in MODELS:
        acc = {}
        for it in items:
            g = np.load(it["gt"], allow_pickle=True); pf = f"{B}/data/out/{mdl}/gt_{ds}/{it['id']}.npz"
            if not os.path.exists(pf): continue
            p = np.load(pf, allow_pickle=True); pl = list(p["labels"])
            for k, lab in enumerate(g["labels"]):
                gm = g["masks"][k]; gb = bbox(gm); r = acc.setdefault(str(lab), {"dice": [], "iou": []})
                j = pl.index(lab) if lab in pl else None
                if "masks" in p.files and j is not None:
                    pm = p["masks"][j]
                    if pm.shape != gm.shape:
                        from PIL import Image
                        pm = np.array(Image.fromarray(pm.astype(np.uint8)).resize(gm.shape[::-1], Image.NEAREST)).astype(bool)
                    r["dice"].append(2 * (pm & gm).sum() / max(1, pm.sum() + gm.sum())); r["iou"].append(iou(bbox(pm), gb))
                elif "boxes" in p.files:
                    bs = [p["boxes"][i] for i, x in enumerate(pl) if x == lab]
                    r["iou"].append(max([iou(np.asarray(b, float), gb) for b in bs], default=0.0))
                else:
                    r["iou"].append(0.0); r["dice"].append(0.0)
        if not acc: continue
        res.setdefault(ds, {})[mdl] = {c: {"n": len(v["iou"]), "dice": float(np.mean(v["dice"])) if v["dice"] else None,
                                           "box_iou": float(np.mean(v["iou"])),
                                           "acc50": float(np.mean(np.array(v["iou"]) >= 0.5))} for c, v in acc.items()}
        for c, v in res[ds][mdl].items():
            d = "  -  " if v["dice"] is None else f"{v['dice']:.3f}"
            lines.append(f"{ds:11s} {mdl:12s} {c:26s} n={v['n']:3d}  Dice {d}  boxIoU {v['box_iou']:.3f}  Acc@0.5 {v['acc50']:.2f}")
os.makedirs(f"{B}/results", exist_ok=True)
json.dump(res, open(f"{B}/results/gt_report.json", "w"), indent=1)
open(f"{B}/results/gt_report.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
