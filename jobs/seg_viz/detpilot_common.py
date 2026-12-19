# copied from /scratch.global/radke149/seg_viz/scripts/detpilot_common.py on 2026-12-18
"""Detector pilot (user order 10/12), shared data + evaluation. Every detector, zero-shot and fine-tuned, is scored
by the same rule on the same SLAKE test boxes as job 99b (57 CT/MRI test images, 200 GT boxes of 32 classes):
per GT box, IoU of the highest-confidence predicted box OF THAT CLASS (missing = 0) -> mean IoU, Acc@0.5,
class-mean IoU. Closed-vocabulary detectors used zero-shot (COCO/Objects365 classes, no SLAKE class) can only be
scored CLASS-AGNOSTIC: best IoU of ANY predicted box with the GT box; this uses the GT to pick the box, so it is an
upper bound, reported in a separate column ('agnostic').

Fine-tuning data = job 99b's YOLO split (SLAKE train CT/MRI images; 32 of them held out as val), exported here as
  detpilot/coco/{train,val}/_annotations.coco.json + images (symlinks)   (COCO format, category ids 0..38 = slake.yaml)
Prediction file every adapter writes: detpilot/det_<name>.json = {item_id: [{"name": <SLAKE class name or COCO class>,
"conf": float, "box": [x0, y0, x1, y1] pixels of the ORIGINAL image}]} for the items of seg_viz/data/slakedet_items.jsonl
({"id", "image" (path), "prompts": SLAKE class names of that image's GT boxes}).

  python detpilot_common.py coco      # build the COCO export
  python detpilot_common.py report    # score every det_*.json -> results/detpilot_report.txt
"""
import json, os, sys, glob
import numpy as np
B = "/scratch.global/radke149/seg_viz"
# 11/12 RadGenome detector job: DETPILOT_W (dir with slake.yaml + yolo_data) and DETPILOT_P (work dir) override the SLAKE defaults
W = os.environ.get("DETPILOT_W", f"{B}/slake_det"); P = os.environ.get("DETPILOT_P", f"{B}/detpilot")
sys.path.insert(0, f"{B}/scripts")

def names():
    import yaml
    return yaml.safe_load(open(f"{W}/slake.yaml"))["names"]

def items():
    return [json.loads(l) for l in open(os.environ.get("DETPILOT_ITEMS", f"{B}/data/slakedet_items.jsonl"))]

def out_json(default):
    return os.environ.get("DETPILOT_OUT", default)

def coco():
    from PIL import Image
    nm = names()
    for sp in ["train", "val"]:
        d = f"{P}/coco/{sp}"; os.makedirs(d, exist_ok=True)
        ims, anns = [], []
        for k, f in enumerate(sorted(os.listdir(f"{W}/yolo_data/{sp}/images"))):
            src = os.path.realpath(f"{W}/yolo_data/{sp}/images/{f}")
            if not os.path.lexists(f"{d}/{f}"): os.symlink(src, f"{d}/{f}")
            w, h = Image.open(src).size
            ims.append({"id": k, "file_name": f, "width": w, "height": h})
            lf = f"{W}/yolo_data/{sp}/labels/{os.path.splitext(f)[0]}.txt"
            for line in (open(lf).read().split("\n") if os.path.exists(lf) else []):
                if not line.strip(): continue
                c, cx, cy, bw, bh = map(float, line.split())
                x0, y0 = (cx - bw / 2) * w, (cy - bh / 2) * h
                anns.append({"id": len(anns), "image_id": k, "category_id": int(c), "bbox": [x0, y0, bw * w, bh * h],
                             "area": bw * w * bh * h, "iscrowd": 0})
        json.dump({"images": ims, "annotations": anns, "categories": [{"id": i, "name": n, "supercategory": "slake"} for i, n in nm.items()]},
                  open(f"{d}/_annotations.coco.json", "w"))
        print(sp, len(ims), "images", len(anns), "boxes")

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
    return ix*iy/u if u > 0 else 0.0

def report():
    import slake_det as SD
    its = items(); L = ["Detector pilot, SLAKE test CT/MRI (57 images, 200 GT boxes, 32 classes). class = best-scoring box of the GT's class;",
                        "agnostic = best IoU of ANY box (upper bound, uses the GT; only meaningful for zero-shot closed-vocabulary detectors).",
                        f"{'detector':<34}{'meanIoU':>8}{'Acc@0.5':>8}{'clsIoU':>8}{'agnostic':>9}{'boxes/img':>10}"]
    files = sorted(glob.glob(f"{P}/det_*_ft.json")) + [f"{W}/det_yolo_ft.json", f"{W}/det_medrov_ft.json"]  # user 10/12: fine-tuned only
    for f in files:
        if not os.path.exists(f): continue
        d = json.load(open(f)); per = {}; ag = []
        name = os.path.basename(f)[4:-5]
        for it in its:
            bx, _ = SD.gt(it["id"]); ds = d.get(it["id"], [])
            for n, g in bx:
                if n not in it["prompts"]: continue
                c = [x for x in ds if x["name"].lower() == n.lower()]
                per.setdefault(n, []).append(iou(max(c, key=lambda x: x["conf"])["box"], g) if c else 0.0)
                ag.append(max([iou(x["box"], g) for x in ds], default=0.0))
        allv = [v for vs in per.values() for v in vs]
        L.append(f"{name:<34}{np.mean(allv):8.3f}{np.mean([v >= .5 for v in allv]):8.3f}{np.mean([np.mean(v) for v in per.values()]):8.3f}"
                 f"{np.mean(ag):9.3f}{np.mean([len(d.get(i['id'], [])) for i in its]):10.1f}")
    os.makedirs(f"{B}/results", exist_ok=True); open(f"{B}/results/detpilot_report.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    {"coco": coco, "report": report}[sys.argv[1]]()
