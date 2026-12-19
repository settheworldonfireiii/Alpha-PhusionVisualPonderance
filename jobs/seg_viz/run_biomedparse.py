# copied from /scratch.global/radke149/seg_viz/scripts/run_biomedparse.py on 2026-12-18
"""BiomedParse v1 (2D; microsoft/BiomedParse biomedparse_v1.pt, gated: needs the user's HF acceptance), the README's
"Segmentation On Example Images" path: interactive_infer_image(model, image, prompts) -> probability map per prompt; mask =
prob > 0.5. Runs from the repo's main branch (env envs/biomedparse, cwd = repos/BiomedParse_v1). score = mean probability
inside the mask. When modality/site are known (--site, e.g. 'CT-Abdomen'), check_mask_stats gives a p-value (BiomedParse's
own rejection of absent targets) stored in 'pvalues' (NaN when the term is not in its target_dist.json).
Same npz format as run_medsam3.py."""
import argparse, json, os, sys
import numpy as np, torch
from PIL import Image
R = "/scratch.global/radke149/seg_viz/repos/BiomedParse_v1"
sys.path.insert(0, R); sys.path.insert(0, "/scratch.global/radke149/seg_viz/stubs"); os.chdir(R)  # stubs = mpi4py, unused at inference
from modeling.BaseModel import BaseModel  # noqa: E402
from modeling import build_model  # noqa: E402
from utilities.distributed import init_distributed  # noqa: E402
from utilities.arguments import load_opt_from_config_files  # noqa: E402
from utilities.constants import BIOMED_CLASSES  # noqa: E402
from inference_utils.inference import interactive_infer_image  # noqa: E402
from inference_utils.output_processing import check_mask_stats  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
opt = init_distributed(load_opt_from_config_files(["configs/biomedparse_inference.yaml"]))
model = BaseModel(opt, build_model(opt)).from_pretrained("hf_hub:microsoft/BiomedParse").eval().cuda()
with torch.no_grad():
    model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(BIOMED_CLASSES + ["background"], is_eval=True)
for l in open(a.items):
    it = json.loads(l)
    sid = it.get("id") or os.path.splitext(os.path.basename(it["image"]))[0]
    if not it["prompts"] or os.path.exists(f"{a.out}/{sid}.npz"):
        continue
    img = Image.open(it["image"]).convert("RGB")
    with torch.no_grad():
        prob = interactive_infer_image(model, img, it["prompts"])
    masks, scores, pv = [], [], []
    for k, p in enumerate(it["prompts"]):
        pm = np.asarray(prob[k], np.float32)
        if pm.shape != (img.height, img.width):
            pm = np.array(Image.fromarray(pm).resize(img.size, Image.BILINEAR))
        m = pm > 0.5
        masks.append(m); scores.append(float(pm[m].mean()) if m.any() else 0.0)
        try:
            pv.append(float(check_mask_stats(np.array(img), pm * 255, it["site"], p)) if it.get("site") else np.nan)
        except Exception:
            pv.append(np.nan)
    np.savez_compressed(f"{a.out}/{sid}.npz", labels=np.array(it["prompts"]), scores=np.array(scores),
                        masks=np.stack(masks), pvalues=np.array(pv))
print("done", a.out)
