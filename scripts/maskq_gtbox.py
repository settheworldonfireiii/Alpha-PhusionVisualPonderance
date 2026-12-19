"""User 08/12: "best mask predictor GIVEN A BOX" = every box-prompted masker fed the SAME ground-truth boxes, Dice vs the
GT mask, on the GT sets we have: MSD brain / liver / lung slices (seg_viz gt_msd_*_items; GT box = bounding box of the
class's GT mask) and SLAKE test CT/MRI (seg_viz slakedet_items, 57 images / 164 (image, class) pairs; GT boxes =
detection.json boxes of the class, one mask per box, union per class).
Maskers: medsam3 (Medical-SAM3 untuned checkpoint_2D, the test-6 masker), medsam3_ft (Medical-SAM3 fine-tuned box-only on
SLAKE train, runs/medsam3_slake2d_box), sam_vith (SAM ViT-H = MedCLIP-SAMv2's mask stage). Box prompt only, no text.
Out: seg_viz/data/out/gtbox_<masker>/<ds>/<id>.npz (labels, masks); scored by maskq_select.py.
Envs: medsam3 for medsam3*, seg_viz/envs/segviz for sam_vith. 1 GPU.
python -I maskq_gtbox.py --masker medsam3"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

B = "/scratch.global/radke149/seg_viz"
M = "/scratch.global/radke149/mask_protocol"
CKPT = {"medsam3": None, "medsam3_ft": f"{M}/runs/medsam3_slake2d_box/checkpoints/checkpoint.pt"}


def bbox(m):
    ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def sets():
    """[(ds, id, image path, [(class, [boxes])], gt loader)]"""
    out = []
    for f in sorted(glob.glob(f"{B}/data/gt_msd_*_items.jsonl")):
        ds = os.path.basename(f)[3:-12]
        for it in map(json.loads, open(f)):
            g = np.load(it["gt"], allow_pickle=True)
            cl = [(str(lab), [bbox(g["masks"][k])]) for k, lab in enumerate(g["labels"]) if g["masks"][k].any()]
            out.append((ds, it["id"], it["image"], cl))
    for it in map(json.loads, open(f"{B}/data/slakedet_items.jsonl")):
        bx = {}
        for d in json.load(open(f"{M}/data/slake/imgs/{it['id']}/detection.json")):
            for n, (x, y, w, h) in d.items():
                if n in it["prompts"]:
                    bx.setdefault(n, []).append((int(x), int(y), int(round(x + w)), int(round(y + h))))
        out.append(("slake", it["id"], it["image"], [(n, bx[n]) for n in it["prompts"] if n in bx]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masker", choices=["medsam3", "medsam3_ft", "sam_vith"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.masker == "sam_vith":
        sys.path.insert(0, f"{B}/repos/MedCLIP-SAMv2/segment-anything")
        from segment_anything import sam_model_registry, SamPredictor
        pr = SamPredictor(sam_model_registry["vit_h"](checkpoint=f"{B}/ckpt/sam_vit_h_4b8939.pth").to("cuda"))
    else:
        import torch
        R = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
        sys.path[:0] = [R, f"{R}/inference"]
        import sam3_inference
        from pathlib import Path
        sam3_inference.SAM3_ROOT = Path(R)
        ck = CKPT[a.masker] or glob.glob("/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/"
                                         "snapshots/*/checkpoint_2D.pt")[0]
        mm = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=ck)
        mm.load_model()
    items = sets()
    if a.limit:
        items = items[:a.limit] + items[-a.limit:]
    n = 0
    for ds, sid, path, cl in items:
        O = f"{B}/data/out/gtbox_{a.masker}/{ds}"
        os.makedirs(O, exist_ok=True)
        if os.path.exists(f"{O}/{sid}.npz") or not cl:
            continue
        pil = Image.open(path).convert("RGB")
        W, H = pil.size
        if a.masker == "sam_vith":
            pr.set_image(np.asarray(pil))
        else:
            with torch.inference_mode():
                st = mm.encode_image(np.asarray(pil))
        masks = []
        for _, boxes in cl:
            u = np.zeros((H, W), bool)
            for b in boxes:
                if a.masker == "sam_vith":
                    mk, _, _ = pr.predict(box=np.array(b, float), multimask_output=False)
                    u |= mk[0].astype(bool)
                else:
                    with torch.inference_mode():
                        pm = mm.predict_box(st, b, (H, W))
                    if pm is not None:
                        pm = np.squeeze(pm).astype(bool)
                        if pm.shape != (H, W):
                            pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                        u |= pm
            masks.append(u)
        np.savez_compressed(f"{O}/{sid}.npz", labels=np.array([c for c, _ in cl]), masks=np.stack(masks))
        n += 1
    print("done", a.masker, n, "images", flush=True)


if __name__ == "__main__":
    main()
