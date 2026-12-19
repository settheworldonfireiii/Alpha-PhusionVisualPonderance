# copied from /scratch.global/radke149/seg_viz/scripts/medrov_ft.py on 2026-12-18
"""MedROV fine-tuned on SLAKE (user order 10/12), compared with YOLO26x fine-tuned on the SAME boxes (job 99b).

MedROV = ultralytics YOLO-World whose class text embeddings come from BiomedCLIP (baked into medrov.pt; our own
BiomedCLIP embeddings match its baked rows at cosine 0.97-0.98). Ultralytics' WorldTrainer computes class embeddings
with stock CLIP ViT-B/32 and caches them in <train images>/../text_embeddings_clip_ViT-B_32.pt; we PRE-FILL that cache
with BiomedCLIP embeddings of the 39 SLAKE class names, so fine-tuning keeps MedROV's medical text encoder (the log
must say "Reading existed cache"; otherwise the run is stopped). Same data and recipe as YOLO26x-ft (slake_det.py:
SLAKE train CT/MRI boxes, 32 train images held out as val, 100 epochs, imgsz 640, batch 16, seed 0). The trainer's own
validation uses stock CLIP class embeddings, so best.pt selection is meaningless: last.pt is evaluated, with the
BiomedCLIP embeddings set back. Evaluation = job 99b's: per GT box on the 57 SLAKE test images, IoU of the best-scoring
box of that class (missing = 0); mean IoU, Acc@0.5, class-mean IoU.

  python medrov_ft.py prep | train | detect | report      (env segviz; train/detect on 1 GPU)
"""
import glob
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = "/scratch.global/radke149/seg_viz"
W = f"{B}/slake_det"
SRC = f"{W}/yolo_data"
D = f"{W}/yolo_data_medrov"
MEDROV = glob.glob("/scratch.global/radke149/fastdllm/hf_cache/hub/models--toobatehreemsheikh--MedROV/snapshots/*/medrov.pt")[0]
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def names():
    import yaml
    return yaml.safe_load(open(f"{W}/slake.yaml"))["names"]  # {idx: name}


def biomed_emb(texts):
    import open_clip
    import torch
    model, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP)
    tok = open_clip.get_tokenizer(BIOMEDCLIP)
    with torch.no_grad():
        e = model.encode_text(tok(texts)).float()
    return e / e.norm(dim=-1, keepdim=True)


def prep():
    import torch
    for sp in ["train", "val"]:
        os.makedirs(f"{D}/{sp}/images", exist_ok=True)
        if os.path.exists(f"{D}/{sp}/labels"):
            shutil.rmtree(f"{D}/{sp}/labels")
        shutil.copytree(f"{SRC}/{sp}/labels", f"{D}/{sp}/labels", ignore=shutil.ignore_patterns("*.cache"))
        for f in os.listdir(f"{SRC}/{sp}/images"):
            dst = f"{D}/{sp}/images/{f}"
            if not os.path.lexists(dst):
                os.symlink(os.path.realpath(f"{SRC}/{sp}/images/{f}"), dst)
    nm = names()
    with open(f"{D}/slake_medrov.yaml", "w") as f:
        f.write(f"path: {D}\ntrain: train/images\nval: val/images\nnames:\n" + "".join(f"  {i}: '{n}'\n" for i, n in nm.items()))
    cats = sorted({n.strip() for name in nm.values() for n in name.split("/")})  # = YOLOMultiModalDataset.category_names
    e = biomed_emb(cats)
    torch.save({c: e[i] for i, c in enumerate(cats)}, f"{D}/train/text_embeddings_clip_ViT-B_32.pt")
    e2 = biomed_emb([nm[i] for i in sorted(nm)])
    torch.save(e2, f"{D}/biomedclip_class_emb.pt")
    print("prep:", len(nm), "classes,", len(cats), "category names; BiomedCLIP cache written")


def train():
    from ultralytics import YOLOWorld
    m = YOLOWorld(MEDROV)
    m.train(data=f"{D}/slake_medrov.yaml", epochs=100, imgsz=640, batch=16, project=W, name="medrov_slake",
            exist_ok=True, seed=0, verbose=False, fliplr=0.0)  # user 10/12: no flip


def load_ft():
    import torch
    from ultralytics import YOLOWorld
    m = YOLOWorld(f"{W}/medrov_slake/weights/last.pt")
    nm = names()
    e = torch.load(f"{D}/biomedclip_class_emb.pt")
    m.model.txt_feats = e[None].to(next(m.model.parameters()).dtype)
    m.model.model[-1].nc = len(nm)
    m.model.names = {i: nm[i] for i in sorted(nm)}
    return m


def detect():
    m = load_ft()
    items = [json.loads(l) for l in open(os.environ.get("DETPILOT_ITEMS", f"{B}/data/slakedet_items.jsonl"))]
    out = {}
    for it in items:
        r = m.predict(it["image"], conf=0.05, verbose=False)[0]
        out[it["id"]] = [{"name": m.model.names[int(c)], "conf": float(s), "box": b.tolist()}
                         for c, s, b in zip(r.boxes.cls.cpu(), r.boxes.conf.cpu(), r.boxes.xyxy.cpu())]
    json.dump(out, open(os.environ.get("DETPILOT_OUT", f"{W}/det_medrov_ft.json"), "w"))
    print("detect medrov_ft", sum(len(v) for v in out.values()), "boxes")


def report():
    import slake_det as SD
    items = [json.loads(l) for l in open(f"{B}/data/slakedet_items.jsonl")]
    L = ["SLAKE test CT/MRI, per GT box: IoU of the best-scoring box of that class (missing = 0). Same boxes, data and recipe for both fine-tuned detectors."]
    for k, f in [("yolo_ft (YOLO26x fine-tuned)", "det_yolo_ft.json"), ("medrov (zero-shot)", "det_medrov.json"),
                 ("medrov_ft (MedROV fine-tuned)", "det_medrov_ft.json")]:
        if not os.path.exists(f"{W}/{f}"):
            L.append(f"  {k}: missing {f}"); continue
        dets = json.load(open(f"{W}/{f}")); per = {}
        rule = "medrov" if k.startswith("medrov (") else "yolo_ft"  # fine-tuned MedROV predicts SLAKE class names exactly
        for it in items:
            bx, _ = SD.gt(it["id"])
            for n, g in bx:
                if n not in it["prompts"]:
                    continue
                b = SD.best_box(dets[it["id"]], n, rule)
                per.setdefault(n, []).append(SD.iou(b, g) if b is not None else 0.0)
        allv = [v for vs in per.values() for v in vs]
        L.append(f"  {k:<32} GT boxes {len(allv):4d}  mean IoU {np.mean(allv):.3f}  Acc@0.5 {np.mean([v >= 0.5 for v in allv]):.3f}  "
                 f"class-mean IoU {np.mean([np.mean(v) for v in per.values()]):.3f}  classes {len(per)}")
    print("\n".join(L))


if __name__ == "__main__":
    {"prep": prep, "train": train, "detect": detect, "report": report}[sys.argv[1]]()
