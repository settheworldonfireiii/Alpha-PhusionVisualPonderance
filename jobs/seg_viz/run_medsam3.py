# copied from /scratch.global/radke149/seg_viz/scripts/run_medsam3.py on 2026-12-18
"""Medical-SAM3 (untuned checkpoint_2D), TEXT prompt per term (env envs/medsam3, 1 GPU).
In: items jsonl {image, prompts[, id]}. Out: <out>/<id or image stem>.npz with labels, scores, masks [n,H,W]
(one merged mask per prompt = union of instances with score >= --thr; score = best instance; empty mask if none)."""
import argparse, glob, json, os, sys
import numpy as np
from pathlib import Path
from PIL import Image
REPO = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
sys.path[:0] = [REPO, f"{REPO}/inference"]
import sam3_inference  # noqa: E402
sam3_inference.SAM3_ROOT = Path(REPO)
ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--ckpt", default=glob.glob("/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/snapshots/*/checkpoint_2D.pt")[0])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
m = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=a.ckpt)
m.load_model()
for l in open(a.items):
    it = json.loads(l)
    sid = it.get("id") or os.path.splitext(os.path.basename(it["image"]))[0]
    if not it["prompts"] or os.path.exists(f"{a.out}/{sid}.npz"):
        continue
    pil = Image.open(it["image"]).convert("RGB")
    st = m.processor.set_image(pil)
    masks, scores = [], []
    for p in it["prompts"]:
        m.processor.reset_all_prompts(st)
        o = m.processor.set_text_prompt(state=st, prompt=p.lower())
        mk = np.zeros((pil.size[1], pil.size[0]), bool); best = 0.0
        if o["masks"] is not None:
            for x, s in zip(o["masks"], o["scores"]):
                if float(s) >= a.thr:
                    mk |= x.squeeze().float().cpu().numpy() > 0; best = max(best, float(s))
        masks.append(mk); scores.append(best)
    np.savez_compressed(f"{a.out}/{sid}.npz", labels=np.array(it["prompts"]), scores=np.array(scores),
                        masks=np.stack(masks))
print("done", a.out)
