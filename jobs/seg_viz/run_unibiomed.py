# copied from /scratch.global/radke149/seg_viz/scripts/run_unibiomed.py on 2026-12-18
"""UniBiomed (Luffy503/UniBiomed, InternVL2.5 + SAM2), one call per (image, term) with the repo's referring-segmentation
instruction "<image>Please segment <term>." (env envs/unibiomed: transformers 4.42.3 as its requirements.txt; 1 GPU).
Mask = prediction_masks[0][0]; empty if the model returns no mask. UniBiomed gives no confidence: score = 1 if a non-empty
mask, else 0. Same npz format as run_medsam3.py (+ 'texts': the model's text answer per term)."""
import argparse, json, os
import numpy as np, torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
import transformers.dynamic_module_utils as _dmu
_gi = _dmu.get_imports
_dmu.get_imports = lambda f: [m for m in _gi(f) if m != "flash_attn"]  # remote code guards flash_attn with try/except
ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Luffy503/UniBiomed")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
model = AutoModel.from_pretrained(a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_flash_attn=False,
                                  trust_remote_code=True).eval().cuda()
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
for l in open(a.items):
    it = json.loads(l)
    sid = it.get("id") or os.path.splitext(os.path.basename(it["image"]))[0]
    if not it["prompts"] or os.path.exists(f"{a.out}/{sid}.npz"):
        continue
    img = Image.open(it["image"]).convert("RGB"); w, h = img.size
    masks, scores, texts = [], [], []
    for p in it["prompts"]:
        with torch.no_grad():
            o = model.predict_forward(image=img, text=f"<image>Please segment {p}.", tokenizer=tok)
        pm = o.get("prediction_masks") or []
        m = np.asarray(pm[0][0]).astype(bool) if len(pm) and len(pm[0]) else np.zeros((h, w), bool)
        if m.shape != (h, w):
            m = np.array(Image.fromarray(m.astype(np.uint8)).resize((w, h), Image.NEAREST)).astype(bool)
        masks.append(m); scores.append(float(m.any())); texts.append(o.get("prediction", ""))
    np.savez_compressed(f"{a.out}/{sid}.npz", labels=np.array(it["prompts"]), scores=np.array(scores),
                        masks=np.stack(masks), texts=np.array(texts))
print("done", a.out)
