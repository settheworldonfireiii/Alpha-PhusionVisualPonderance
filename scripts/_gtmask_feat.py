import json, os, sys, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alpha_stage as A, disease_sel as S
import torch.nn.functional as F
from PIL import Image
P = S.PROC
qs = [q for q in S.questions("test") if q["boxes"] and q["modality"] in ("CT", "MRI")]
seen, cos, tok_agree, px_dice = set(), [], [], []
enc = A.AlphaClipEncoder("vector").cuda()
for q in qs:
    if q["image"] in seen: continue
    seen.add(q["image"])
    pil = Image.open(f"{S.SLAKE_IMGS}/{q['image']}/source.jpg").convert("RGB")
    mg = A.masks_for(q, pil.size, f"{P}/boxmask_gt"); ms = A.masks_for(q, pil.size, f"{P}/boxmask_orig")
    xg, ag = A.region_inputs(pil, mg); xs, as_ = A.region_inputs(pil, ms)
    with torch.no_grad():
        fg = enc(xg.cuda())[:, 0].float(); fs = enc(xs.cuda())[:, 0].float()
    cos += F.cosine_similarity(fg, fs, dim=-1).tolist()
    for a, b in zip(ag, as_):  # token grid ~ 512px/32 = 16x16 (ClinFusion merged tokens)
        va = F.adaptive_max_pool2d(a[None, None], (16, 16))[0, 0] > 0; vb = F.adaptive_max_pool2d(b[None, None], (16, 16))[0, 0] > 0
        tok_agree.append(((va & vb).sum() / (va | vb).sum()).item())
    for a, b in zip(mg, ms): px_dice.append(2 * (a & b).sum() / (a.sum() + b.sum()))
print(json.dumps({"regions": len(cos), "alphaclip_vector_cos_gt_vs_sam3_mean": round(float(np.mean(cos)), 4),
                  "min": round(float(np.min(cos)), 4), "token_grid_iou_mean": round(float(np.mean(tok_agree)), 3),
                  "token_grid_iou_min": round(float(np.min(tok_agree)), 3), "pixel_dice_mean": round(float(np.mean(px_dice)), 3)}))
