"""User 11/12: test 6 on SLAKE with TRUE masks, test only, X-ray excluded (user answers 11/12).
For every CT/MRI test image with disease boxes, writes data/slake_proc/boxmask_gt/<img>.npz with the same layout as
boxmask_orig (one row per disease box of disease_sel.boxes_of(img), same order): GT mask = pixels of the SLAKE label map
(mask.png, via prep_slake gt/<img>.png) whose class is the box's disease, restricted to the box.
Also prints the Dice of the test-6 Medical-SAM3 box masks against these GT masks."""
import json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disease_sel as S
P = S.PROC
code = {n: int(c) for c, n in json.load(open(f"{P}/categories.json")).items()}
out = f"{P}/boxmask_gt"; os.makedirs(out, exist_ok=True)
qs = [q for q in S.questions("test") if q["boxes"] and q["modality"] in ("CT", "MRI")]
imgs = sorted({q["image"] for q in qs})
dice, empty, nbox = [], 0, 0
for img in imgs:
    lm = np.array(Image.open(f"{P}/gt/{img}.png"))
    rows = []
    for lab, (x0, y0, x1, y1) in S.boxes_of(img):
        m = lm == code[lab]
        box = np.zeros_like(m); box[int(np.floor(y0)):int(np.ceil(y1)), int(np.floor(x0)):int(np.ceil(x1))] = True
        m = m & box; rows.append(m); nbox += 1; empty += not m.any()
    rows = np.stack(rows)
    np.savez_compressed(f"{out}/{img}.npz", masks=rows, labels=np.array([l for l, _ in S.boxes_of(img)]))
    sam = np.load(f"{P}/boxmask_orig/{img}.npz")["masks"]
    for g, s in zip(rows, sam):
        if s.shape != g.shape:
            s = np.array(Image.fromarray(s.astype(np.uint8) * 255).resize(g.shape[::-1], Image.NEAREST)) > 0
        if g.any():
            dice.append(2 * (g & s).sum() / (g.sum() + s.sum()))
print(json.dumps({"test_questions_ct_mri": len(qs), "images": len(imgs), "boxes": nbox, "empty_gt_in_box": empty,
                  "sam3_box_mask_dice_vs_gt_mean": round(float(np.mean(dice)), 4), "n_dice": len(dice),
                  "questions_by_modality": {m: sum(q["modality"] == m for q in qs) for m in ("CT", "MRI")}}))
