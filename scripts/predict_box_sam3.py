"""Medical-SAM3 (untuned checkpoint_2D) masks from the SLAKE disease boxes, BOX PROMPT ONLY, no text (user 02/12).
Env: envs/medsam3, 1 GPU.

For every train/test image that has disease boxes (disease_sel.boxes_of, all modalities), each box is given alone
as a positive geometric prompt (SAM3Model.predict_box: reset prompts, add box, keep the best-scoring instance,
confidence threshold 0.1 as in the user's box test). Output: <out>/<img>.npz with masks [n_box, H, W] bool in
boxes_of order (empty mask when SAM3 returns nothing) + labels. Then Dice vs SLAKE GT for CT/MRI disease boxes.

python -I scripts/predict_box_sam3.py --ckpt <checkpoint_2D.pt> --out data/slake_proc/boxmask_orig
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disease_sel as S  # noqa: E402

REPO = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
sys.path[:0] = [REPO, f"{REPO}/inference"]
import sam3_inference  # noqa: E402
from pathlib import Path  # noqa: E402
sam3_inference.SAM3_ROOT = Path(REPO)
CATS = {v: int(k) for k, v in json.load(open(f"{S.PROC}/categories.json")).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = sam3_inference.SAM3Model(confidence_threshold=a.thr, checkpoint_path=a.ckpt)
    m.load_model()
    imgs = sorted({q["image"] for sp in ["train", "test"] for q in map(json.loads, open(f"{S.PROC}/questions_{sp}.jsonl"))})
    dice, empty, n = [], 0, 0
    for img in imgs:
        boxes = S.boxes_of(img)
        if not boxes:
            continue
        f = f"{a.out}/{img}.npz"
        pil = Image.open(f"{S.SLAKE_IMGS}/{img}/source.jpg").convert("RGB")
        W, H = pil.size
        if not os.path.exists(f):
            with torch.inference_mode():
                st = m.encode_image(np.asarray(pil))
                ms = []
                for _, (x0, y0, x1, y1) in boxes:
                    pm = m.predict_box(st, (int(x0), int(y0), int(round(x1)), int(round(y1))), (H, W))
                    if pm is None:
                        pm = np.zeros((H, W), bool)
                    pm = np.squeeze(pm).astype(bool)
                    if pm.shape != (H, W):
                        pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                    ms.append(pm)
            np.savez_compressed(f, masks=np.stack(ms), labels=np.array([k for k, _ in boxes]))
        ms = np.load(f)["masks"]
        gtf = f"{S.PROC}/gt/{img}.png"
        g = np.array(Image.open(gtf)) if os.path.exists(gtf) else None
        for (k, _), pm in zip(boxes, ms):
            n += 1
            empty += int(not pm.any())
            if g is not None and g.any() and k in CATS:
                gm = g == CATS[k]
                if gm.shape != pm.shape:
                    continue
                if gm.any():
                    dice.append(2 * (gm & pm).sum() / (gm.sum() + pm.sum()))
    rep = {"boxes": n, "empty_masks": empty, "dice_ct_mri_disease_n": len(dice),
           "dice_ct_mri_disease_mean": float(np.mean(dice)) if dice else None}
    json.dump(rep, open(f"{a.out}/report.json", "w"), indent=1)
    print(rep, flush=True)


if __name__ == "__main__":
    main()
