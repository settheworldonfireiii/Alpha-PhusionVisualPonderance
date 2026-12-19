# copied from /scratch.global/radke149/seg_viz/scripts/run_medclipsam2.py on 2026-12-18
"""MedCLIP-SAMv2 zero-shot, the repo's own pipeline per (image, term) (env envs/segviz, 1 GPU):
fine-tuned BiomedCLIP + M2IB saliency (vision_heatmap_iba, default vlayer 7 / vbeta 0.1 / vvar 1.0: no hyper-opt, it needs
GT) -> k-means (2 clusters) foreground, largest blob -> its box -> SAM ViT-H box prompt (single mask).
Text = "A medical image showing <term>." (their prompts are full sentences; one sentence, no ensemble).
Never rejects a term: a mask is always produced; score = SAM's predicted IoU. Same npz format as run_medsam3.py."""
import argparse, json, os, sys
import cv2, numpy as np, torch
from PIL import Image
from sklearn.cluster import KMeans
R = "/scratch.global/radke149/seg_viz/repos/MedCLIP-SAMv2"
sys.path[:0] = [f"{R}/saliency_maps", f"{R}/segment-anything"]
from scripts.methods import vision_heatmap_iba  # noqa: E402
from transformers import AutoModel, AutoProcessor, AutoTokenizer  # noqa: E402
from segment_anything import sam_model_registry, SamPredictor  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--sam", default="/scratch.global/radke149/seg_viz/ckpt/sam_vit_h_4b8939.pth")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda"
model = AutoModel.from_pretrained(f"{R}/saliency_maps/model", trust_remote_code=True).to(dev).eval()
proc = AutoProcessor.from_pretrained("chuhac/BiomedCLIP-vit-bert-hf", trust_remote_code=True)
tok = AutoTokenizer.from_pretrained("chuhac/BiomedCLIP-vit-bert-hf", trust_remote_code=True)
pred = SamPredictor(sam_model_registry["vit_h"](checkpoint=a.sam).to(dev))

def coarse(vmap, h, w):
    km = KMeans(n_clusters=2, random_state=10)
    s = cv2.resize(vmap, (256, 256), interpolation=cv2.INTER_NEAREST)
    lab = km.fit_predict(s.reshape(-1, 1)).reshape(256, 256)
    fg = (lab != np.argmin(km.cluster_centers_.flatten())).astype(np.uint8)
    fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)
    n, cc, st, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1: return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = st[k, :4]
    return np.array([x, y, min(x + bw, w - 1), min(y + bh, h - 1)], float)

for l in open(a.items):
    it = json.loads(l)
    sid = it.get("id") or os.path.splitext(os.path.basename(it["image"]))[0]
    if not it["prompts"] or os.path.exists(f"{a.out}/{sid}.npz"):
        continue
    pil = Image.open(it["image"]).convert("RGB"); img = np.array(pil); h, w = img.shape[:2]
    feat = proc(images=pil, return_tensors="pt")["pixel_values"].to(dev)
    pred.set_image(img)
    masks, scores, boxes = [], [], []
    for p in it["prompts"]:
        ids = torch.tensor([tok.encode(f"A medical image showing {p}.", add_special_tokens=True)]).to(dev)
        vmap = cv2.resize(np.array(vision_heatmap_iba(ids, feat, model, 7, 0.1, 1.0, ensemble=False, progbar=False)),
                          (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        box = coarse(vmap, h, w)
        if box is None:
            masks.append(np.zeros((h, w), bool)); scores.append(0.0); boxes.append([0, 0, 0, 0]); continue
        m, s, _ = pred.predict(box=box, multimask_output=False)
        masks.append(m[0].astype(bool)); scores.append(float(s[0])); boxes.append(box.tolist())
    np.savez_compressed(f"{a.out}/{sid}.npz", labels=np.array(it["prompts"]), scores=np.array(scores),
                        masks=np.stack(masks), prompt_boxes=np.array(boxes))
print("done", a.out)
