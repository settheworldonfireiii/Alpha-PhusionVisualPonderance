"""User 14/12: the YOLO26x trained on VinDr-CXR (vindr_pred.py, 10/12) run on the SLAKE X-ray images, to replace the
GT disease box of test 6 on its 151 X-ray questions. Test-6 weights (runs/alpha_vector) tested as is (no retraining).

Region rule = test 6 (disease_sel.select) with PREDICTED boxes instead of GT boxes:
  - question with a generic disease word -> every predicted SLAKE-disease box of the image (conf >= thr);
  - question naming a disease            -> the predicted boxes of that disease's VinDr class(es);
  - no predicted box                     -> no region: ClinFusion alone answers (report counts it so).
VinDr -> SLAKE class map (my choice, disclosed): Nodule/Mass -> Nodule and Mass; Pleural effusion -> Effusion;
Infiltration -> Infiltrate; Consolidation + Lung Opacity -> Pneumonia (no Pneumonia class in VinDr); Atelectasis,
Cardiomegaly, Pneumothorax as is. Other VinDr classes (aortic enlargement, calcification, ILD, other lesion, pleural
thickening, pulmonary fibrosis) are not SLAKE classes: ignored.

python scripts/slake_xray_vindr.py det          # env seg_viz/envs/segviz (CPU ok): YOLO on the SLAKE X-ray test images
python scripts/slake_xray_vindr.py iou          # any env: box quality vs SLAKE GT disease boxes
python -I scripts/slake_xray_vindr.py sam3 --ckpt <checkpoint_2D.pt>   # env medsam3, 1 GPU: box-only masks
python scripts/slake_xray_vindr.py assemble     # any env: maskq-format dirs data/slake_xray_vindr/t{10,25,40}
python scripts/slake_xray_vindr.py report       # any env: vs test 6 (GT box) and ClinFusion alone, same questions
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disease_sel as S  # noqa: E402

M = "/scratch.global/radke149/mask_protocol"
OUT = f"{M}/data/slake_xray_vindr"
RES = f"{M}/results/slake_xray_vindr"
YOLO_W = f"{M}/data/vindr_pred/yolo/yolo26_vindr/weights/best.pt"
THRS = [0.10, 0.25, 0.40]
MAP = {"Nodule/Mass": ["Nodule", "Mass"], "Pleural effusion": ["Effusion"], "Infiltration": ["Infiltrate"],
       "Consolidation": ["Pneumonia"], "Lung Opacity": ["Pneumonia"], "Atelectasis": ["Atelectasis"],
       "Cardiomegaly": ["Cardiomegaly"], "Pneumothorax": ["Pneumothorax"]}
XRAY_DIS = ["Nodule", "Cardiomegaly", "Mass", "Pneumonia", "Atelectasis", "Effusion", "Pneumothorax", "Infiltrate"]


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def test6_xray():
    """The 151 X-ray questions of test 6, with medix ids / jpg exactly as eval_box.test_rows gives them."""
    import eval_box as B
    return [q for q in B.test_rows("slake") if q["modality"] == "X-Ray"]


def images():
    return sorted({q["image"] for q in rj(f"{S.PROC}/questions_test.jsonl") if q["modality"] == "X-Ray"})


def det():
    from ultralytics import YOLO
    m = YOLO(YOLO_W)
    out = {}
    for im in images():
        r = m.predict(f"{S.SLAKE_IMGS}/{im}/source.jpg", conf=0.05, verbose=False, device="cpu")[0]
        out[im] = [(m.names[int(c)], float(s), b.tolist()) for c, s, b in
                   zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy())]
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/yolo_dets.json", "w"))
    print("YOLO-VinDr detections on", len(out), "SLAKE X-ray test images")


def slake_boxes(im, thr):
    """[(slake_label, conf, xyxy)] predicted boxes mapped to SLAKE X-ray classes, conf >= thr."""
    d = json.load(open(f"{OUT}/yolo_dets.json"))[im]
    return [(s, c, b) for v, c, b in d if c >= thr for s in MAP.get(v, [])]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def stage_iou():
    lines = []
    for thr in [0.05] + THRS:
        same, anyc, found, n = [], [], 0, 0
        for im in images():
            p = slake_boxes(im, thr)
            for lab, g in S.boxes_of(im):
                n += 1
                same.append(max([iou(g, b) for l, _, b in p if l == lab], default=0.0))
                anyc.append(max([iou(g, b) for _, _, b in p], default=0.0))
                found += any(l == lab for l, _, _ in p)
        nimg = sum(bool(slake_boxes(im, thr)) for im in images())
        lines.append(f"conf>={thr:.2f}: {n} GT disease boxes; GT class predicted on the image {found}/{n}; "
                     f"best IoU same class mean {sum(same)/n:.3f}, any class mean {sum(anyc)/n:.3f}, "
                     f"IoU>=0.5 same class {sum(x >= .5 for x in same)}/{n}; images with >=1 box {nimg}/{len(images())}")
    os.makedirs(RES, exist_ok=True)
    open(f"{RES}/iou.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def stage_sam3(ckpt):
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
    md = f"{OUT}/masks_all"
    os.makedirs(md, exist_ok=True)
    for im in images():
        f = f"{md}/{im}.npz"
        if os.path.exists(f):
            continue
        bl = slake_boxes(im, min(THRS))
        pil = Image.open(f"{S.SLAKE_IMGS}/{im}/source.jpg").convert("RGB")
        W, H = pil.size
        ms = []
        with torch.inference_mode():
            st = m.encode_image(np.asarray(pil)) if bl else None
            for _, _, (x0, y0, x1, y1) in bl:
                b = (int(x0), int(y0), max(int(x0) + 1, int(round(x1))), max(int(y0) + 1, int(round(y1))))
                pm = m.predict_box(st, b, (H, W))
                pm = np.zeros((H, W), bool) if pm is None else np.squeeze(pm).astype(bool)
                if pm.shape != (H, W):
                    pm = np.array(Image.fromarray(pm.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                ms.append(pm)
        np.savez_compressed(f, masks=np.stack(ms) if ms else np.zeros((0, H, W), bool),
                            labels=np.array([l for l, _, _ in bl]), conf=np.array([c for _, c, _ in bl]))
    print("SAM3 masks for", len(images()), "images ->", md)


def stage_assemble():
    """Per threshold: maskq-format dir (questions_test.jsonl + masks/ symlink + config.json). Mask rows = the
    predicted boxes with conf >= min(THRS) in slake_boxes order; box_idx = rows kept by the test-6 rule at thr."""
    qs = test6_xray()
    allb = {im: slake_boxes(im, min(THRS)) for im in images()}
    gen = re.compile(S.GENERIC)
    for thr in THRS:
        d = f"{OUT}/t{round(thr * 100):02d}"
        os.makedirs(d, exist_ok=True)
        if not os.path.exists(f"{d}/masks"):
            os.symlink(f"{OUT}/masks_all", f"{d}/masks")
        rows, routed = [], 0
        for q in qs:
            t = q["question"].lower()
            bl = allb[q["image"]]
            if gen.search(t):
                idx = [i for i, (l, c, _) in enumerate(bl) if c >= thr]
            else:
                idx = [i for i, (l, c, _) in enumerate(bl) if c >= thr and re.search(S.DISEASES[l], t)]
            routed += bool(idx)
            rows.append({"id": q["medix_id"], "image": q["image"], "question": q["question"], "answer": q["answer"],
                         "answer_type": q["answer_type"], "modality": q["modality"], "medix_id": q["medix_id"],
                         "jpg": q["jpg"], "box_idx": idx, "boxes": [[bl[i][0], "yolo_vindr"] for i in idx]})
        with open(f"{d}/questions_test.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        json.dump({"source": "YOLO26x-VinDr", "thr": thr}, open(f"{d}/config.json", "w"))
        print(f"t{thr:.2f}: {routed}/{len(rows)} test-6 X-ray questions get >= 1 predicted region")


def stage_report():
    import math
    L = lambda p: {d["id"]: d for d in map(json.loads, open(p))}  # noqa: E731
    t6 = L(f"{M}/results/slake_box/alpha_vector_medix_eval.jsonl")
    b6 = L(f"{M}/results/slake_box/base_medix_eval.jsonl")
    xs = [i for i in t6 if t6[i]["modality"] == "X-Ray"]

    def mc(w, l):
        n = w + l
        return min(1, 2 * sum(math.comb(n, j) for j in range(min(w, l) + 1)) / 2 ** n) if n else 1

    def line(name, sc, routed):
        w = sum(sc[i] > b6[i]["score"] for i in xs); l = sum(sc[i] < b6[i]["score"] for i in xs)
        return f"{name:34s} regions {routed:3d}/{len(xs)}  {100 * sum(sc[i] for i in xs) / len(xs):5.1f}  W{w:3d} L{l:3d}  p={mc(w, l):.3f}"
    out = [f"SLAKE test 6, X-ray questions ({len(xs)}). W/L vs ClinFusion alone; McNemar exact p.",
           line("ClinFusion alone", {i: b6[i]["score"] for i in xs}, 0),
           line("test 6 (GT disease box)", {i: t6[i]["score"] for i in xs}, len(xs))]
    for thr in THRS:
        tag = f"t{round(thr * 100):02d}"
        f = f"{RES}/vindr_{tag}_medix_eval.jsonl"
        if not os.path.exists(f):
            out.append(f"YOLO-VinDr {tag}: no eval file"); continue
        st = L(f)
        q = {r["medix_id"]: r for r in rj(f"{OUT}/{tag}/questions_test.jsonl")}
        sc = {i: (st[i]["score"] if i in st else b6[i]["score"]) for i in xs}  # no region -> ClinFusion alone
        out.append(line(f"YOLO-VinDr conf>={thr:.2f} + test-6 weights", sc, sum(bool(q[i]["box_idx"]) for i in xs)))
    out.append("No predicted region -> ClinFusion alone's answer (the test-6 ClinFusion run). Test-6 weights = runs/alpha_vector, not retrained.")
    os.makedirs(RES, exist_ok=True)
    open(f"{RES}/report.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "det":
        det()
    elif st == "iou":
        stage_iou()
    elif st == "sam3":
        stage_sam3(sys.argv[sys.argv.index("--ckpt") + 1])
    elif st == "assemble":
        stage_assemble()
    elif st == "report":
        stage_report()
