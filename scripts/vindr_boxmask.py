"""VinDr-CXR-VQA test 6: Medical-SAM3 (untuned checkpoint_2D) masks from the radiologist boxes, BOX PROMPT ONLY (as
predict_box_sam3.py for SLAKE). One npz per image: masks [n_box, H, W] bool in proc/boxes.json order (empty when
SAM3 returns nothing) + labels. Env: envs/medsam3, 1 GPU.

python -I scripts/vindr_boxmask.py --ckpt <checkpoint_2D.pt>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vindr_data as V  # noqa: E402

REPO = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
sys.path[:0] = [REPO, f"{REPO}/inference"]
import sam3_inference  # noqa: E402
from pathlib import Path  # noqa: E402
sam3_inference.SAM3_ROOT = Path(REPO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--thr", type=float, default=0.1)
    a = ap.parse_args()
    os.makedirs(V.BOXMASK, exist_ok=True)
    m = sam3_inference.SAM3Model(confidence_threshold=a.thr, checkpoint_path=a.ckpt)
    m.load_model()
    boxes = json.load(open(f"{V.PROC}/boxes.json"))
    n = empty = 0
    frac = []
    for i, (img, bl) in enumerate(sorted(boxes.items())):
        f = f"{V.BOXMASK}/{img}.npz"
        if not os.path.exists(f):
            pil = Image.open(f"{V.IMGS}/{img}.png").convert("RGB")
            W, H = pil.size
            ms = []
            with torch.inference_mode():
                st = m.encode_image(np.asarray(pil))
                for _, (x0, y0, x1, y1) in bl:
                    b = (int(x0), int(y0), max(int(x0) + 1, int(round(x1))), max(int(y0) + 1, int(round(y1))))
                    pm = m.predict_box(st, b, (H, W))
                    pm = np.zeros((H, W), bool) if pm is None else np.squeeze(pm).astype(bool)
                    if pm.shape != (H, W):
                        pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                    ms.append(pm)
            np.savez_compressed(f, masks=np.stack(ms), labels=np.array([k for k, _ in bl]))
        z = np.load(f)["masks"]
        for (_, (x0, y0, x1, y1)), pm in zip(bl, z):
            n += 1
            empty += int(not pm.any())
            area = max(1.0, (x1 - x0) * (y1 - y0))
            frac.append(pm.sum() / area)  # mask pixels / box area (no GT masks in VinDr: sanity only)
        if i % 500 == 0:
            print(f"{i}/{len(boxes)} images", flush=True)
    rep = {"boxes": n, "empty_masks": empty, "mask_over_box_area_median": float(np.median(frac)) if frac else None}
    json.dump(rep, open(f"{V.BOXMASK}/report.json", "w"), indent=1)
    print(rep, flush=True)


if __name__ == "__main__":
    main()
