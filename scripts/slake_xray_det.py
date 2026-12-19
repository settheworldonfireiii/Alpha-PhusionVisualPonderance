"""User order 14/12: X-ray disease detector for SLAKE, fine-tuned on SLAKE TRAIN X-ray boxes only, then test 6 on its 151
X-ray test questions with PREDICTED boxes. User answers: detectors = BOTH (1) YOLO26x-VinDr (vindr_pred.py, 10/12)
fine-tuned from its VinDr weights, (2) DEIMv2-X, detector-pilot recipe; stages = BOTH (a) test-6 weights
(runs/alpha_vector) as is, (b) a stage retrained with predicted regions (6 seeds); queue: after the LoRA control.

My choices (disclosed):
- Detector data: the 122 SLAKE train X-ray images (8 classes), 10% of the images (seed 0) held out = val. Recipe = pilot
  (100 epochs, imgsz 640 / DEIMv2-X config, batch 16, seed 0, NO horizontal flip, kept for uniformity although no X-ray
  class is Left/Right). DEIMv2 warmup_iter stays 18 (pilot value; here ~2.6 epochs).
- Threshold per detector chosen on the held-out val images ONLY: grid THR_GRID, max F1 (same class, IoU >= 0.5);
  if every F1 is 0, IoU >= 0.1; tie -> lower threshold. Test boxes are scored for the report, never for a choice.
- Region rule = test 6 (disease_sel.select) with predicted boxes: generic disease word -> every predicted box >= thr;
  named disease -> that class's boxes >= thr; no box -> no region (test: ClinFusion alone's answer; train: excluded,
  as m97b). Masks: Medical-SAM3 untuned checkpoint_2D, box prompt only (as test 6). Mask rows = boxes >= min(grid),
  highest confidence first, at most 20 per image.
- Retrained stage: X-ray train questions of the test-6 type only (649 with a GT disease box; those with a predicted
  region are kept), test-6 recipe (AlphaCLIP vector, bs 1 x 16, lr 1e-4) with 130 steps as the cascade, seeds 0-5.
  Train-image boxes come from a detector that saw those images (optimistic regions for training only).

python scripts/slake_xray_det.py data                     # any env
python scripts/slake_xray_det.py yolo_train|yolo_detect   # env seg_viz/envs/segviz, 1 GPU
  (DEIMv2: seg_viz/scripts/detpilot_common.py coco + detpilot_detr.py train|detect deimv2 with DETPILOT_* env, see job)
python scripts/slake_xray_det.py select                   # any env: threshold on val + IoU report
python -I scripts/slake_xray_det.py sam3 --ckpt <ckpt>    # env medsam3, 1 GPU
python scripts/slake_xray_det.py assemble                 # any env: data/slake_xray_det/<det>/ (maskq format)
python scripts/slake_xray_det.py report                   # any env
"""
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disease_sel as S  # noqa: E402

M = "/scratch.global/radke149/mask_protocol"
SV = "/scratch.global/radke149/seg_viz"
W = f"{SV}/slake_xray_det"            # DETPILOT_W: slake.yaml + yolo_data
P = f"{SV}/detpilot_xray"             # DETPILOT_P: detector work dir, det_<name>.json
OUT = f"{M}/data/slake_xray_det"
RES = f"{M}/results/slake_xray_det"
ITEMS = f"{OUT}/items.jsonl"
VINDR_W = f"{M}/data/vindr_pred/yolo/yolo26_vindr/weights/best.pt"
CLASSES = ["Nodule", "Cardiomegaly", "Mass", "Pneumonia", "Atelectasis", "Effusion", "Pneumothorax", "Infiltrate"]
DETS = {"yolovindr_ft": "YOLO26x-VinDr fine-tuned", "deimv2_ft": "DEIMv2-X fine-tuned"}
THR_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
MAXROWS = 20


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def xray_images(split):
    return sorted({q["image"] for q in rj(f"{S.PROC}/questions_{split}.jsonl") if q["modality"] == "X-Ray"})


def split_train():
    ims = xray_images("train")
    r = random.Random(0)
    val = sorted(r.sample(ims, max(1, round(0.1 * len(ims)))))
    return [i for i in ims if i not in val], val


def data():
    from PIL import Image
    fit, val = split_train()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(W, exist_ok=True)
    with open(f"{W}/slake.yaml", "w") as f:
        f.write(f"path: {W}/yolo_data\ntrain: train/images\nval: val/images\nnames:\n")
        f.writelines(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    nb = 0
    for sp, ims in [("train", fit), ("val", val)]:
        for sub in ["images", "labels"]:
            os.makedirs(f"{W}/yolo_data/{sp}/{sub}", exist_ok=True)
        for im in ims:
            src = f"{S.SLAKE_IMGS}/{im}/source.jpg"
            dst = f"{W}/yolo_data/{sp}/images/{im}.jpg"
            if not os.path.lexists(dst):
                os.symlink(src, dst)
            w, h = Image.open(src).size
            lines = []
            for lab, (x0, y0, x1, y1) in S.boxes_of(im):
                lines.append(f"{CLASSES.index(lab)} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
                nb += 1
            open(f"{W}/yolo_data/{sp}/labels/{im}.txt", "w").write("\n".join(lines) + "\n")
    with open(ITEMS, "w") as f:
        for sp in ["train", "test"]:
            for im in xray_images(sp):
                f.write(json.dumps({"id": im, "image": f"{S.SLAKE_IMGS}/{im}/source.jpg",
                                    "prompts": [l for l, _ in S.boxes_of(im)],
                                    "split": "val" if im in val else sp}) + "\n")
    json.dump({"fit": fit, "val": val}, open(f"{OUT}/split.json", "w"))
    print(f"detector data: {len(fit)} fit + {len(val)} val train images, {nb} boxes; items {len(fit) + len(val) + len(xray_images('test'))}")


def yolo_train():
    from ultralytics import YOLO
    YOLO(VINDR_W).train(data=f"{W}/slake.yaml", epochs=100, imgsz=640, batch=16, project=P, name="yolovindr_ft",
                        exist_ok=True, seed=0, verbose=False, fliplr=0.0)


def yolo_detect():
    from ultralytics import YOLO
    m = YOLO(f"{P}/yolovindr_ft/weights/best.pt")
    res = {}
    for it in rj(ITEMS):
        r = m.predict(it["image"], conf=0.05, verbose=False)[0]
        res[it["id"]] = [{"name": r.names[int(c)], "conf": float(s), "box": b.tolist()}
                         for c, s, b in zip(r.boxes.cls.cpu(), r.boxes.conf.cpu(), r.boxes.xyxy.cpu())]
    json.dump(res, open(f"{P}/det_yolovindr_ft.json", "w"))
    print("yolovindr_ft", sum(map(len, res.values())), "boxes on", len(res), "images")


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def boxes(det, im, thr):
    d = json.load(open(f"{P}/det_{det}.json")) if isinstance(det, str) else det
    out = sorted([(x["name"], x["conf"], x["box"]) for x in d.get(im, []) if x["conf"] >= thr], key=lambda t: -t[1])
    return out[:MAXROWS]


def scores(d, ims, thr, iou_min):
    """F1 (greedy same-class matching at iou_min), mean best same-class IoU per GT box, images with >= 1 box."""
    tp = npred = ngt = 0
    best = []
    for im in ims:
        pr = boxes(d, im, thr)
        gt = S.boxes_of(im)
        ngt += len(gt); npred += len(pr)
        used = set()
        for lab, g in gt:
            cand = [(iou(g, b), k) for k, (l, _, b) in enumerate(pr) if l == lab]
            best.append(max([c for c, _ in cand], default=0.0))
            cand = [(v, k) for v, k in cand if k not in used and v >= iou_min]
            if cand:
                used.add(max(cand)[1]); tp += 1
    p = tp / npred if npred else 0.0; r = tp / ngt if ngt else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), sum(best) / max(1, len(best)), sum(bool(boxes(d, im, thr)) for im in ims)


def select():
    _, val = split_train()
    test = xray_images("test")
    lines, choice = [], {}
    for det, label in DETS.items():
        f = f"{P}/det_{det}.json"
        if not os.path.exists(f):
            lines.append(f"{label}: no detections"); continue
        d = json.load(open(f))
        iou_min = 0.5 if any(scores(d, val, t, 0.5)[0] > 0 for t in THR_GRID) else 0.1
        f1 = {t: scores(d, val, t, iou_min)[0] for t in THR_GRID}
        thr = max(THR_GRID, key=lambda t: (round(f1[t], 9), -t))
        choice[det] = {"thr": thr, "iou_min": iou_min, "val_f1": f1}
        lines.append(f"{label}: threshold {thr:.2f} chosen on {len(val)} held-out train images (F1 at IoU>={iou_min}: "
                     + ", ".join(f"{t:.2f}:{v:.2f}" for t, v in f1.items()) + ")")
        for name, ims in [("val", val), ("test", test)]:
            for t in sorted({0.05, thr}):
                f1t, miou, nimg = scores(d, ims, t, 0.5)
                lines.append(f"   {name:4s} conf>={t:.2f}: F1@0.5 {f1t:.3f}  mean best same-class IoU {miou:.3f}  images with a box {nimg}/{len(ims)}")
    os.makedirs(RES, exist_ok=True)
    json.dump(choice, open(f"{OUT}/choice.json", "w"), indent=1)
    open(f"{RES}/detectors.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def sam3(ckpt):
    import numpy as np
    import torch
    from PIL import Image
    from pathlib import Path
    repo = "/scratch.global/radke149/rad3d/repos/Medical-SAM3"
    sys.path[:0] = [repo, f"{repo}/inference"]
    import sam3_inference
    sam3_inference.SAM3_ROOT = Path(repo)
    m = sam3_inference.SAM3Model(confidence_threshold=0.1, checkpoint_path=ckpt)
    m.load_model()
    for det in DETS:
        d = json.load(open(f"{P}/det_{det}.json"))
        md = f"{OUT}/{det}/masks"
        os.makedirs(md, exist_ok=True)
        for it in rj(ITEMS):
            im = it["id"]; f = f"{md}/{im}.npz"
            if os.path.exists(f):
                continue
            bl = boxes(d, im, min(THR_GRID))
            pil = Image.open(it["image"]).convert("RGB"); Wd, H = pil.size
            ms = []
            with torch.inference_mode():
                st = m.encode_image(np.asarray(pil)) if bl else None
                for _, _, (x0, y0, x1, y1) in bl:
                    b = (int(x0), int(y0), max(int(x0) + 1, int(round(x1))), max(int(y0) + 1, int(round(y1))))
                    pm = m.predict_box(st, b, (H, Wd))
                    pm = np.zeros((H, Wd), bool) if pm is None else np.squeeze(pm).astype(bool)
                    if pm.shape != (H, Wd):
                        pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((Wd, H), Image.NEAREST)) > 0
                    ms.append(pm)
            np.savez_compressed(f, masks=np.stack(ms) if ms else np.zeros((0, H, Wd), bool),
                                labels=np.array([l for l, _, _ in bl]), conf=np.array([c for _, c, _ in bl]))
        print(det, "masks done", flush=True)


def assemble():
    import eval_box as B
    import eval_dam as E
    ch = json.load(open(f"{OUT}/choice.json"))
    gen = re.compile(S.GENERIC)
    test = [q for q in B.test_rows("slake") if q["modality"] == "X-Ray"]
    train = [q for q in S.questions("train") if q["modality"] == "X-Ray" and q["boxes"]]
    for det in DETS:
        if det not in ch:
            continue
        thr = ch[det]["thr"]; d = json.load(open(f"{P}/det_{det}.json"))
        for split, qs in [("train", train), ("test", test)]:
            rows, routed = [], 0
            for q in qs:
                t = q["question"].lower()
                bl = boxes(d, q["image"], min(THR_GRID))
                idx = [i for i, (l, c, _) in enumerate(bl) if c >= thr and (gen.search(t) or re.search(S.DISEASES[l], t))]
                routed += bool(idx)
                r = {"id": q.get("medix_id", q["id"]), "image": q["image"], "path": f"{S.SLAKE_IMGS}/{q['image']}/source.jpg",
                     "question": q["question"], "answer": q["answer"], "answer_type": q["answer_type"],
                     "modality": q["modality"], "box_idx": idx, "boxes": [[bl[i][0], det] for i in idx]}
                if split == "test":
                    r.update(medix_id=q["medix_id"], jpg=q["jpg"])
                rows.append(r)
            with open(f"{OUT}/{det}/questions_{split}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"{det} thr {thr:.2f} {split}: {routed}/{len(rows)} questions get >= 1 predicted region")
        json.dump({"detector": det, "thr": thr}, open(f"{OUT}/{det}/config.json", "w"))


def report():
    import math
    L = lambda p: {x["id"]: x for x in map(json.loads, open(p))}  # noqa: E731
    t6 = L(f"{M}/results/slake_box/alpha_vector_medix_eval.jsonl")
    b6 = L(f"{M}/results/slake_box/base_medix_eval.jsonl")
    xs = [i for i in t6 if t6[i]["modality"] == "X-Ray"]

    def mc(w, l):
        n = w + l
        return min(1, 2 * sum(math.comb(n, j) for j in range(min(w, l) + 1)) / 2 ** n) if n else 1

    def line(name, sc, nreg):
        w = sum(sc[i] > b6[i]["score"] for i in xs); l = sum(sc[i] < b6[i]["score"] for i in xs)
        return f"{name:52s} regions {nreg:3d}/{len(xs)}  {100 * sum(sc[i] for i in xs) / len(xs):5.1f}  W{w:3d} L{l:3d}  p={mc(w, l):.3f}"
    out = [f"SLAKE test 6, X-ray questions ({len(xs)}). W/L vs ClinFusion alone, McNemar exact p.",
           "No predicted region -> ClinFusion alone's answer. Retrained stage: best seed shown (user 13/12), all seeds listed below.",
           line("ClinFusion alone", {i: b6[i]["score"] for i in xs}, 0),
           line("test 6 (GT disease box)", {i: t6[i]["score"] for i in xs}, len(xs))]
    seeds = []
    for det, label in DETS.items():
        qf = f"{OUT}/{det}/questions_test.jsonl"
        if not os.path.exists(qf):
            out.append(f"{label}: not assembled"); continue
        nreg = sum(bool(r["box_idx"]) for r in rj(qf))
        runs = [("test-6 weights as is", f"{RES}/{det}_t6w_medix_eval.jsonl")] + \
               [(f"retrained s{s}", f"{RES}/{det}_s{s}_medix_eval.jsonl") for s in range(6)]
        best = None
        for nm, f in runs:
            if not os.path.exists(f):
                continue
            st = L(f)
            sc = {i: (st[i]["score"] if i in st else b6[i]["score"]) for i in xs}
            acc = sum(sc.values())
            if nm.startswith("retrained"):
                seeds.append(f"   {label} {nm}: {100 * acc / len(xs):.1f}")
                if best is None or acc > best[0]:
                    best = (acc, nm, sc)
            else:
                out.append(line(f"{label} + {nm}", sc, nreg))
        if best:
            out.append(line(f"{label} + {best[1]} (best seed)", best[2], nreg))
    out += ["all retrained seeds:"] + seeds
    open(f"{RES}/report.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    st = sys.argv[1]
    {"data": data, "yolo_train": yolo_train, "yolo_detect": yolo_detect, "select": select, "assemble": assemble,
     "report": report, "sam3": lambda: sam3(sys.argv[sys.argv.index("--ckpt") + 1])}[st]()
