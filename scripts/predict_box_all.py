"""Medical-SAM3 label maps for every SLAKE CT/MRI image, BOX PROMPT ONLY, ALL structures (user 03/12: "boîte seule,
toutes structures"; organs included). Env: envs/medsam3, 1 GPU.

For each image, every box of detection.json ([x, y, w, h] pixels) whose label is a SLAKE mask class
(categories.json) is given alone as a positive geometric prompt (SAM3Model.predict_box: reset prompts, add the box,
keep the best-scoring instance; confidence threshold 0.1 as in predict_box_sam3.py). Masks are painted into one label
map (class code per pixel) from the largest mask to the smallest, so a small structure inside a big one (tumour in an
organ, enhancing tumour in edema) stays visible. Output: <out>/<split>/<img>.png, same format as predict_sam3.py, read
by dam_stage.label_map_for(src='pred'). Images with no usable box get an all-zero map.
Dice per class vs data/slake_proc/gt on the split, computed on the label maps (all boxes of a class merged).

python -I scripts/predict_box_all.py --ckpt <checkpoint.pt> --out data/slake_proc/predbox_ft --splits test train
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
sys.path[:0] = [REPO, f"{REPO}/inference"]
import sam3_inference  # noqa: E402
sam3_inference.SAM3_ROOT = Path(REPO)

P = "/scratch.global/radke149/mask_protocol/data"
SLAKE_IMGS = f"{P}/slake/imgs"
PROC = f"{P}/slake_proc"
CODES = {int(k): v for k, v in json.load(open(f"{PROC}/categories.json")).items()}
NAME2CODE = {v: k for k, v in CODES.items()}


def images(split):
    return sorted({q["image"] for q in map(json.loads, open(f"{PROC}/questions_{split}.jsonl"))
                   if q["modality"] != "X-Ray"})


def boxes_all(img):
    out = []
    for e in json.load(open(f"{SLAKE_IMGS}/{img}/detection.json")):
        for k, (x, y, w, h) in e.items():
            if k in NAME2CODE:
                out.append((NAME2CODE[k], (x, y, x + w, y + h)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--thr", type=float, default=0.1)
    a = ap.parse_args()
    m = sam3_inference.SAM3Model(confidence_threshold=a.thr, checkpoint_path=a.ckpt)
    m.load_model()
    rep = {}
    for split in a.splits:
        os.makedirs(f"{a.out}/{split}", exist_ok=True)
        inter, tot, nbox, nempty, nimg_nobox = {}, {}, 0, 0, 0
        for img in images(split):
            f = f"{a.out}/{split}/{img}.png"
            pil = Image.open(f"{SLAKE_IMGS}/{img}/source.jpg").convert("RGB")
            W, H = pil.size
            if not os.path.exists(f):
                boxes = boxes_all(img)
                lm = np.zeros((H, W), np.uint8)
                if not boxes:
                    nimg_nobox += 1
                else:
                    with torch.inference_mode():
                        st = m.encode_image(np.asarray(pil))
                        ms = []
                        for code, (x0, y0, x1, y1) in boxes:
                            pm = m.predict_box(st, (int(x0), int(y0), int(round(x1)), int(round(y1))), (H, W))
                            pm = np.zeros((H, W), bool) if pm is None else np.squeeze(pm).astype(bool)
                            if pm.shape != (H, W):
                                pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                            nbox += 1
                            nempty += int(not pm.any())
                            ms.append((code, pm))
                    for code, pm in sorted(ms, key=lambda t: -t[1].sum()):  # largest first, smallest on top
                        lm[pm] = code
                Image.fromarray(lm).save(f)
            lm = np.array(Image.open(f))
            gtf = f"{PROC}/gt/{img}.png"
            if not os.path.exists(gtf):
                continue
            g = np.array(Image.open(gtf))
            if g.shape != lm.shape:
                continue
            for c in set(np.unique(g)) - {0}:
                c = int(c)
                gm, pm = g == c, lm == c
                inter[c] = inter.get(c, []) + [2 * (gm & pm).sum() / (gm.sum() + pm.sum())]
        per = {CODES[c]: (float(np.mean(v)), len(v)) for c, v in sorted(inter.items())}
        allv = [x for v in inter.values() for x in v]
        rep[split] = {"boxes_prompted": nbox, "empty_masks": nempty, "images_without_box": nimg_nobox,
                      "dice_mean_over_gt_structures": float(np.mean(allv)) if allv else None, "n": len(allv),
                      "dice_per_class": per}
        print(split, json.dumps({k: v for k, v in rep[split].items() if k != "dice_per_class"}), flush=True)
        for k, (d, n) in sorted(per.items(), key=lambda t: -t[1][1]):
            print(f"   {k:<28} {d:.3f} (n={n})", flush=True)
    json.dump(rep, open(f"{a.out}/dice_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
