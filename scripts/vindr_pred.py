"""VinDr-CXR-VQA test 6 with PREDICTED boxes (user order 10/12): in VinDr-CXR-VQA's own protocol the box is a TARGET,
so here no reference box is given to the model: box = YOLO26x trained on VinDr train boxes OR UniBiomed (text prompt
-> mask -> bounding box), whichever localises better on a held-out 10% of the TRAIN images (never on test); the box
-> Medical-SAM3 untuned (box prompt only, thr 0.1, best instance) -> mask; then exactly test 6 (train_alpha.py
defaults: ClinFusion + AlphaCLIP frozen, stage only, lr 1e-4, 2 epochs, bs 1 x accum 16; base = ClinFusion alone;
Qwen3-14B judge). Train and test both use predicted masks (as z98).

Term used to localise a question's region (no reference box): the finding named in the question if any (Where,
Is_there, Yes_No questions name it); otherwise (Which, What, How_many) YOLO's highest-confidence detection of any
class / UniBiomed prompted with "abnormality". YOLO boxes on the train images it was trained on are in-sample.

  python vindr_pred.py yolo_data   # any env: YOLO dataset (90% train images / 10% held-out selection images)
  python vindr_pred.py yolo_train  # env segviz, 1 GPU
  python vindr_pred.py yolo_pred   # env segviz, 1 GPU: detections on all images
  python vindr_pred.py uni_items   # any env: UniBiomed items (one per question image x term)
  (run_unibiomed.py --items data/vindr_pred/uni_items.jsonl --out data/vindr_pred/unibiomed)
  python vindr_pred.py select      # any env: box IoU vs reference on held-out images -> choice.json
  python vindr_pred.py masks       # env medsam3, 1 GPU: predicted box -> Medical-SAM3 -> maskq-format data
"""
import collections
import glob
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vindr_data as V  # noqa: E402

M = "/scratch.global/radke149/mask_protocol"
D = f"{M}/data/vindr_pred"
Y = f"{D}/yolo"
OUT = f"{M}/data/maskq/vindr_pred"
CLASSES = ["Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "ILD", "Infiltration",
           "Lung Opacity", "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
           "Pulmonary fibrosis"]


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def wj(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def split_images():
    tr = sorted({q["image"] for q in V.questions("train")})
    rng = random.Random(0)
    held = set(rng.sample(tr, len(tr) // 10))
    return [i for i in tr if i not in held], sorted(held), sorted({q["image"] for q in V.questions("test")})


def term_of(q):
    return q["finding"] if q["finding"].lower() in q["question"].lower() else None


def stage_yolo_data():
    from PIL import Image
    boxes = json.load(open(f"{V.PROC}/boxes.json"))
    fit, held, _ = split_images()
    for sp, ims in [("train", fit), ("val", held)]:
        os.makedirs(f"{Y}/{sp}/images", exist_ok=True); os.makedirs(f"{Y}/{sp}/labels", exist_ok=True)
        for im in ims:
            dst = f"{Y}/{sp}/images/{im}.png"
            if not os.path.exists(dst):
                os.symlink(f"{V.IMGS}/{im}.png", dst)
            W, H = Image.open(dst).size
            with open(f"{Y}/{sp}/labels/{im}.txt", "w") as f:
                for lab, (x0, y0, x1, y1) in boxes[im]:
                    f.write(f"{CLASSES.index(lab)} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
    with open(f"{Y}/vindr.yaml", "w") as f:
        f.write(f"path: {Y}\ntrain: train/images\nval: val/images\nnames:\n" + "".join(f"  {i}: '{c}'\n" for i, c in enumerate(CLASSES)))
    print("YOLO data:", len(fit), "train images,", len(held), "held-out (selection) images")


def stage_yolo_train():
    from ultralytics import YOLO
    m = YOLO("/scratch.global/radke149/seg_viz/yolo26x.pt")  # same recipe as the SLAKE detector (slake_det.py)
    m.train(data=f"{Y}/vindr.yaml", epochs=100, imgsz=640, batch=16, project=Y, name="yolo26_vindr", exist_ok=True,
            seed=0, verbose=False)


def stage_yolo_pred():
    from ultralytics import YOLO
    m = YOLO(f"{Y}/yolo26_vindr/weights/best.pt")
    fit, held, test = split_images()
    out = {}
    for im in fit + held + test:
        r = m.predict(f"{V.IMGS}/{im}.png", conf=0.05, verbose=False)[0]
        out[im] = [(m.names[int(c)], float(s), b.tolist()) for c, s, b in
                   zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy())]
    json.dump(out, open(f"{D}/yolo_dets.json", "w"))
    print("YOLO detections on", len(out), "images")


def stage_uni_items():
    want = collections.defaultdict(set)
    for sp in ["train", "test"]:
        for q in V.questions(sp):
            want[q["image"]].add(term_of(q) or "abnormality")
    wj(f"{D}/uni_items.jsonl", [{"id": im, "image": f"{V.IMGS}/{im}.png", "prompts": sorted(t)} for im, t in sorted(want.items())])
    print("UniBiomed items:", len(want), "images,", sum(len(t) for t in want.values()), "prompts")


def yolo_box(dets, term):
    c = [d for d in dets if term is None or d[0] == term]
    return max(c, key=lambda d: d[1])[2] if c else None


def uni_box(im, term):
    f = f"{D}/unibiomed/{im}.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f)
    for lab, m in zip(z["labels"], z["masks"]):
        if str(lab) == (term or "abnormality") and m.any():
            ys, xs = np.nonzero(m)
            return [float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1]
    return None


def iou(a, b):
    if a is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def stage_select():
    dets = json.load(open(f"{D}/yolo_dets.json"))
    _, held, _ = split_images()
    held = set(held)
    per = {"yolo": collections.defaultdict(list), "unibiomed": collections.defaultdict(list)}
    for q in V.questions("train"):
        if q["image"] not in held:
            continue
        gt, t = q["boxes"][0][1], term_of(q)
        per["yolo"][q["finding"]].append(iou(yolo_box(dets.get(q["image"], []), t), gt))
        per["unibiomed"][q["finding"]].append(iou(uni_box(q["image"], t), gt))
    rep = {}
    for s, d in per.items():
        allv = [v for vs in d.values() for v in vs]
        rep[s] = {"question_mean_iou": float(np.mean(allv)), "class_mean_iou": float(np.mean([np.mean(v) for v in d.values()])),
                  "acc_at_0.5": float(np.mean([v >= 0.5 for v in allv])), "n": len(allv)}
    best = max(rep, key=lambda s: rep[s]["class_mean_iou"])
    json.dump({"choice": best, "report": rep}, open(f"{D}/choice.json", "w"), indent=1)
    for s, r in rep.items():
        print(f"{s:<10} class-mean IoU {r['class_mean_iou']:.3f}  question-mean IoU {r['question_mean_iou']:.3f}  Acc@0.5 {r['acc_at_0.5']:.3f}  n {r['n']}")
    print("CHOICE:", best, "(held-out 10% of the train images; class-mean IoU)")


def stage_masks():
    import torch
    from pathlib import Path
    from PIL import Image
    choice = json.load(open(f"{D}/choice.json"))["choice"]
    dets = json.load(open(f"{D}/yolo_dets.json"))
    repo = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
    sys.path[:0] = [repo, f"{repo}/inference"]
    import sam3_inference
    sam3_inference.SAM3_ROOT = Path(repo)
    m = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=glob.glob(
        "/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/snapshots/*/checkpoint_2D.pt")[0])
    m.load_model()
    os.makedirs(f"{OUT}/box/masks", exist_ok=True)
    for sp in ["train", "test"]:
        rows, nobox = [], 0
        for q in V.questions(sp):
            t = term_of(q)
            b = yolo_box(dets.get(q["image"], []), t) if choice == "yolo" else uni_box(q["image"], t)
            png = f"{V.IMGS}/{q['image']}.png"
            key = q["id"]
            ok = False
            if b is not None:
                f = f"{OUT}/box/masks/{key}.npz"
                if not os.path.exists(f):
                    pil = Image.open(png).convert("RGB"); W, H = pil.size
                    with torch.inference_mode():
                        st = m.encode_image(np.asarray(pil))
                        pm = m.predict_box(st, (int(b[0]), int(b[1]), max(int(b[0]) + 1, int(round(b[2]))),
                                                max(int(b[1]) + 1, int(round(b[3])))), (H, W))
                    pm = np.zeros((H, W), bool) if pm is None else np.squeeze(pm).astype(bool)
                    if pm.shape != (H, W):
                        pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                    np.savez_compressed(f, masks=pm[None], labels=np.array([t or "abnormality"]), src=np.array([choice]))
                ok = bool(np.load(f)["masks"][0].any())
            nobox += not ok
            r = {k: v for k, v in q.items() if k not in ("box_idx", "boxes")}
            rows.append(dict(r, image=key, path=png, jpg=png, medix_id=q["id"], terms=[t or "abnormality"],
                             box_idx=[0] if ok else [], boxes=[[t or "abnormality", choice]] if ok else [],
                             answer=V.clean(q["answer"]) if "<loc" in q["answer"] else q["answer"]))
        wj(f"{OUT}/box/questions_{sp}.jsonl", rows)
        if sp == "test":
            wj(f"{OUT}/questions_test.jsonl", rows)
        print(sp, len(rows), "questions,", nobox, "without a predicted region (no box or empty mask)")


if __name__ == "__main__":
    {"yolo_data": stage_yolo_data, "yolo_train": stage_yolo_train, "yolo_pred": stage_yolo_pred, "uni_items": stage_uni_items,
     "select": stage_select, "masks": stage_masks}[sys.argv[1]]()
