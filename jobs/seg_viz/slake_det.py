# copied from /scratch.global/radke149/seg_viz/scripts/slake_det.py on 2026-12-18
"""Job 99 (user order 04/12): on SLAKE test CT/MRI images that have both GT masks and GT boxes (57 images; X-rays have no
real mask), per (image, structure):
  1) boxes from YOLO26 fine-tuned on SLAKE train boxes ('yolo_ft'), YOLO26 COCO as-is ('yolo_coco'), MedROV ('medrov')
     -> box error vs the GT box(es) of detection.json: best IoU, Acc@0.5, mAP50 (per class, averaged).
  2) masks -> Dice vs the GT mask (union of the class in the label map):
     Medical-SAM3 and MedCLIP-SAMv2 prompted with the detector's best box for that class (one run per detector);
     MedCLIP-SAMv2 given a box = its SAM ViT-H stage only (its CLIP saliency stage only serves to make that box).
     UniBiomed and BiomedParse prompted with the structure name (text), via run_unibiomed.py / run_biomedparse.py.
Stages: prep (CPU) | train (YOLO26 on SLAKE train CT/MRI boxes, 1 GPU) | detect | sam (env medsam3 for medsam3, segviz for SAM) | report.
A structure with no box from a detector counts IoU 0 and Dice 0 for that detector's box-prompted masks."""
import argparse, glob, json, os, random, sys
import numpy as np
from PIL import Image
B = "/scratch.global/radke149/seg_viz"; M = "/scratch.global/radke149/mask_protocol/data"
W = f"{B}/slake_det"
CAT = {int(k): v for k, v in json.load(open(f"{M}/slake_proc/categories.json")).items()}
NAME2C = {v: k for k, v in CAT.items()}

def images(split):
    rs = [json.loads(l) for l in open(f"{M}/slake_proc/questions_{split}.jsonl")]
    return sorted({r["image"] for r in rs if r["modality"] != "X-Ray" and (split != "test" or r.get("has_gt_mask"))})

def gt(img):
    boxes = []
    for d in json.load(open(f"{M}/slake/imgs/{img}/detection.json")):
        for n, (x, y, w, h) in d.items():
            if n in NAME2C: boxes.append((n, [x, y, x + w, y + h]))
    lab = np.array(Image.open(f"{M}/slake_proc/gt/{img}.png"))
    return boxes, lab

def prep():
    D = f"{W}/yolo_data"
    for split, ims in [("train", images("train"))]:
        random.Random(0).shuffle(ims); n = max(1, len(ims) // 10)
        for sub, part in [("val", ims[:n]), ("train", ims[n:])]:
            os.makedirs(f"{D}/{sub}/images", exist_ok=True); os.makedirs(f"{D}/{sub}/labels", exist_ok=True)
            for img in part:
                src = f"{M}/slake/imgs/{img}/source.jpg"; im = Image.open(src); w, h = im.size
                dst = f"{D}/{sub}/images/{img}.jpg"; os.path.exists(dst) or os.symlink(src, dst)
                bx, _ = gt(img)
                with open(f"{D}/{sub}/labels/{img}.txt", "w") as f:
                    for n, (x0, y0, x1, y1) in bx:
                        f.write(f"{sorted(CAT).index(NAME2C[n])} {(x0+x1)/2/w:.6f} {(y0+y1)/2/h:.6f} {(x1-x0)/w:.6f} {(y1-y0)/h:.6f}\n")
    names = [CAT[c] for c in sorted(CAT)]
    open(f"{W}/slake.yaml", "w").write(f"path: {D}\ntrain: train/images\nval: val/images\nnames:\n" +
                                       "".join(f"  {i}: '{n}'\n" for i, n in enumerate(names)))
    items = []
    for img in images("test"):
        bx, lab = gt(img)
        cls = sorted({n for n, _ in bx if (lab == NAME2C[n]).any()})
        if cls: items.append({"id": img, "image": f"{M}/slake/imgs/{img}/source.jpg", "prompts": cls})
    with open(f"{B}/data/slakedet_items.jsonl", "w") as f:
        for it in items: f.write(json.dumps(it) + "\n")
    print("train/val images", len(images("train")), "| test images", len(items), "| test (image, class) pairs", sum(len(i["prompts"]) for i in items))

def train():
    from ultralytics import YOLO
    m = YOLO("yolo26x.pt")
    m.train(data=f"{W}/slake.yaml", epochs=100, imgsz=640, batch=16, project=W, name="yolo26_slake", exist_ok=True, seed=0, verbose=False)

def detect():
    from ultralytics import YOLO
    items = [json.loads(l) for l in open(f"{B}/data/slakedet_items.jsonl")]
    medrov = glob.glob("/scratch.global/radke149/fastdllm/hf_cache/hub/models--toobatehreemsheikh--MedROV/snapshots/*/medrov.pt")[0]
    dets = {"yolo_ft": f"{W}/yolo26_slake/weights/best.pt", "yolo_coco": "yolo26x.pt", "medrov": medrov}
    for k, w in dets.items():
        if not os.path.exists(w) and k != "yolo_coco": print("missing", k, w); continue
        m = YOLO(w); out = {}
        for it in items:
            r = m.predict(it["image"], conf=0.05, verbose=False)[0]
            out[it["id"]] = [{"name": m.names[int(c)], "conf": float(s), "box": b.tolist()}
                             for c, s, b in zip(r.boxes.cls.cpu(), r.boxes.conf.cpu(), r.boxes.xyxy.cpu())]
        json.dump(out, open(f"{W}/det_{k}.json", "w")); print("detect", k, sum(len(v) for v in out.values()), "boxes")

def match(det_name, cls, k):
    if k == "yolo_ft": return det_name == cls
    if k == "medrov":
        t = cls.lower(); return any(t in s.strip() or (len(s.strip()) > 3 and s.strip() in t) for s in det_name.lower().split("/"))
    return False  # COCO classes never name a SLAKE structure

def best_box(dets, cls, k):
    c = [d for d in dets if match(d["name"], cls, k)]
    return max(c, key=lambda d: d["conf"])["box"] if c else None

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
    return ix*iy/u if u > 0 else 0.0

def sam(which):
    """Box-prompted masks for every detector: which = medsam3 (env medsam3) | sam_vith (= MedCLIP-SAMv2's SAM stage, env segviz)."""
    items = [json.loads(l) for l in open(f"{B}/data/slakedet_items.jsonl")]
    if which == "medsam3":
        R = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"; sys.path[:0] = [R, f"{R}/inference"]
        import sam3_inference; from pathlib import Path; sam3_inference.SAM3_ROOT = Path(R)
        mm = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=glob.glob(
            "/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/snapshots/*/checkpoint_2D.pt")[0]); mm.load_model()
    else:
        sys.path.insert(0, f"{B}/repos/MedCLIP-SAMv2/segment-anything")
        from segment_anything import sam_model_registry, SamPredictor
        pr = SamPredictor(sam_model_registry["vit_h"](checkpoint=f"{B}/ckpt/sam_vit_h_4b8939.pth").to("cuda"))
    for k in ["yolo_ft", "medrov"]:
        f = f"{W}/det_{k}.json"
        if not os.path.exists(f): continue
        dets = json.load(open(f)); O = f"{B}/data/out/{'medsam3' if which == 'medsam3' else 'medclipsam2'}_box_{k}/slakedet"
        os.makedirs(O, exist_ok=True)
        for it in items:
            pil = Image.open(it["image"]).convert("RGB"); h, w = pil.size[1], pil.size[0]
            if which == "medsam3": st = mm.processor.set_image(pil)
            else: pr.set_image(np.array(pil))
            masks, scores = [], []
            for cls in it["prompts"]:
                b = best_box(dets[it["id"]], cls, k); mk = np.zeros((h, w), bool); s = 0.0
                if b is not None:
                    if which == "medsam3":
                        pm = mm.predict_box(st, tuple(int(round(v)) for v in b), (h, w))
                        if pm is not None:
                            pm = np.squeeze(pm).astype(bool)
                            if pm.shape != (h, w): pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
                            mk = pm; s = 1.0  # predict_box returns the best instance's mask only, no score
                    else:
                        mm_, ss, _ = pr.predict(box=np.array(b), multimask_output=False); mk = mm_[0].astype(bool); s = float(ss[0])
                masks.append(mk); scores.append(s)
            np.savez_compressed(f"{O}/{it['id']}.npz", labels=np.array(it["prompts"]), scores=np.array(scores), masks=np.stack(masks))
        print("sam", which, k, "done")

def report():
    items = [json.loads(l) for l in open(f"{B}/data/slakedet_items.jsonl")]; L = []
    L.append("1) BOXES vs GT boxes (per GT box: IoU of the best-scoring box of that class; yolo_coco: class-agnostic best IoU)")
    for k in ["yolo_ft", "yolo_coco", "medrov"]:
        f = f"{W}/det_{k}.json"
        if not os.path.exists(f): L.append(f"  {k}: no detections file"); continue
        dets = json.load(open(f)); per = {}; ap_data = {}
        for it in items:
            bx, _ = gt(it["id"])
            for n, g in bx:
                if n not in it["prompts"]: continue
                ds = dets[it["id"]]
                if k == "yolo_coco": v = max([iou(d["box"], g) for d in ds], default=0.0)
                else:
                    b = best_box(ds, n, k); v = iou(b, g) if b else 0.0
                per.setdefault(n, []).append(v)
        allv = [x for v in per.values() for x in v]
        L.append(f"  {k:10s} GT boxes {len(allv):4d}  mean IoU {np.mean(allv):.3f}  Acc@0.5 {np.mean(np.array(allv) >= .5):.3f}  "
                 f"classes {len(per)}  class-mean IoU {np.mean([np.mean(v) for v in per.values()]):.3f}")
    L.append("2) MASKS vs GT masks (Dice per (image, class); missing = 0)")
    runs = {"medsam3_box_yolo_ft": "Medical-SAM3, box from yolo_ft", "medsam3_box_medrov": "Medical-SAM3, box from MedROV",
            "medclipsam2_box_yolo_ft": "MedCLIP-SAMv2 (SAM ViT-H), box from yolo_ft", "medclipsam2_box_medrov": "MedCLIP-SAMv2 (SAM ViT-H), box from MedROV",
            "unibiomed": "UniBiomed, text", "biomedparse": "BiomedParse, text"}
    for r, desc in runs.items():
        D = f"{B}/data/out/{r}/slakedet"; per = {}
        if not os.path.isdir(D): L.append(f"  {desc:45s} not run"); continue
        for it in items:
            f = f"{D}/{it['id']}.npz"; _, lab = gt(it["id"])
            p = np.load(f, allow_pickle=True) if os.path.exists(f) else None
            for n in it["prompts"]:
                g = lab == NAME2C[n]; pm = None
                if p is not None and n in list(p["labels"]):
                    pm = p["masks"][list(p["labels"]).index(n)]
                    if pm.shape != g.shape: pm = np.array(Image.fromarray(pm.astype(np.uint8)).resize(g.shape[::-1], Image.NEAREST)).astype(bool)
                per.setdefault(n, []).append(0.0 if pm is None else 2 * (pm & g).sum() / max(1, pm.sum() + g.sum()))
        allv = [x for v in per.values() for x in v]
        L.append(f"  {desc:45s} pairs {len(allv):4d}  mean Dice {np.mean(allv):.3f}  class-mean Dice {np.mean([np.mean(v) for v in per.values()]):.3f}")
    os.makedirs(f"{B}/results", exist_ok=True)
    open(f"{B}/results/slake_det_report.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["prep", "train", "detect", "sam", "report"])
    ap.add_argument("--which", default="medsam3"); a = ap.parse_args(); os.makedirs(W, exist_ok=True)
    {"prep": prep, "train": train, "detect": detect, "report": report}.get(a.stage, lambda: sam(a.which))()
