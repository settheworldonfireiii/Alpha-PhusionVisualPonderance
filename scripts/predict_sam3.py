"""Medical-SAM3 text-prompted masks for every SLAKE CT/MRI image (env: envs/medsam3, 1 GPU).

For each image and each of the mask.txt structures, prompt Medical-SAM3 with the structure name, keep every
instance scoring >= --thr, and write a label map (code per pixel; overlaps go to the higher score) to
<out>/<split>/<img>.png. Then report Dice per class on the split against data/slake_proc/gt/.

python -I scripts/predict_sam3.py --ckpt <checkpoint.pt> --out data/slake_proc/pred_ft --splits train test
"""
import argparse, json, os, sys
import numpy as np
import torch
from PIL import Image

REPO = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
sys.path[:0] = [REPO, f"{REPO}/inference"]
import sam3_inference  # noqa: E402
from pathlib import Path  # noqa: E402
sam3_inference.SAM3_ROOT = Path(REPO)  # used by load_model() but never defined in their module
SAM3Model = sam3_inference.SAM3Model

P = "/scratch.global/radke149/mask_protocol/data"
CODES = {int(k): v for k, v in json.load(open(f"{P}/slake_proc/categories.json")).items()}


def images(split):
    return sorted({json.loads(l)["image"] for l in open(f"{P}/slake_proc/questions_{split}.jsonl")
                   if json.loads(l)["modality"] != "X-Ray"})


def predict(m, img_path, thr):
    pil = Image.open(img_path).convert("RGB")
    st = m.processor.set_image(pil)
    h, w = pil.size[1], pil.size[0]
    lab = np.zeros((h, w), np.uint8)
    best = np.zeros((h, w), np.float32)
    for code, name in CODES.items():
        m.processor.reset_all_prompts(st)
        out = m.processor.set_text_prompt(state=st, prompt=name.lower())
        if out["masks"] is None or len(out["masks"]) == 0:
            continue
        for mk, sc in zip(out["masks"], out["scores"]):
            sc = float(sc)
            if sc < thr:
                continue
            b = mk.squeeze().float().cpu().numpy() > 0
            upd = b & (sc > best)
            lab[upd], best[upd] = code, sc
    return lab


def dice_report(split, out):
    inter, tot = {}, {}
    for img in images(split):
        g = np.array(Image.open(f"{P}/slake_proc/gt/{img}.png"))
        if not g.any():  # CT/MRI image without SLAKE annotation: unknown, not "no structure"
            continue
        p = np.array(Image.open(f"{out}/{split}/{img}.png"))
        for c in set(np.unique(g).tolist()) | set(np.unique(p).tolist()):
            if c == 0:
                continue
            gi, pi = g == c, p == c
            inter[c] = inter.get(c, 0) + 2 * int((gi & pi).sum())
            tot[c] = tot.get(c, 0) + int(gi.sum() + pi.sum())
    rows = {CODES[c]: round(inter[c] / tot[c], 3) for c in sorted(tot) if tot[c]}
    mean = float(np.mean(list(rows.values()))) if rows else 0.0
    json.dump({"split": split, "mean_dice": mean, "per_class": rows}, open(f"{out}/dice_{split}.json", "w"), indent=1)
    print(f"{split}: mean Dice over {len(rows)} classes = {mean:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    m = SAM3Model(confidence_threshold=a.thr, checkpoint_path=a.ckpt)
    m.load_model()
    for split in a.splits:
        os.makedirs(f"{a.out}/{split}", exist_ok=True)
        with torch.inference_mode():
            for img in images(split):
                lab = predict(m, f"{P}/slake/imgs/{img}/source.jpg", a.thr)
                Image.fromarray(lab).save(f"{a.out}/{split}/{img}.png")
        dice_report(split, a.out)


if __name__ == "__main__":
    main()
