# copied from /scratch.global/radke149/seg_viz/scripts/run_yolo_ft.py on 2026-12-18
"""YOLO26x fine-tuned on SLAKE train boxes (slake_det/yolo26_slake, 'yolo_ft', 39 SLAKE CT/MRI classes) as a box
producer for free-text terms (user 08/12: choose the best box predictor; then the "masque par boîte" test on SLAKE-other,
VQA-RAD, PathVQA). A term maps to one or more YOLO classes (TERM2CLS: 'lung' -> Left Lung + Right Lung, 'liver tumor' ->
Liver Cancer, generic lesion words -> every disease class); for each mapped class the best-scoring box with
conf >= --conf is kept, labelled with the term. Terms with no YOLO class are listed in 'unmatched' (no box).
Same npz format as run_medrov.py: labels, scores, boxes [n,4] xyxy pixels, unmatched. Env envs/segviz, 1 GPU.
python run_yolo_ft.py --items <items.jsonl> --out <dir>"""
import argparse, json, os
import numpy as np

W = "/scratch.global/radke149/seg_viz/slake_det/yolo26_slake/weights/best.pt"
DIS = ["brain edema", "brain enhancing tumor", "brain non-enhancing tumor", "liver cancer", "kidney cancer", "lung cancer"]
TUM = [d for d in DIS if d != "brain edema"]
TERM2CLS = {
    "lung": ["left lung", "right lung"], "left lung": ["left lung"], "right lung": ["right lung"],
    "kidney": ["left kidney", "right kidney"], "left kidney": ["left kidney"], "right kidney": ["right kidney"],
    "liver": ["liver"], "heart": ["heart"], "spleen": ["spleen"], "colon": ["colon"], "rectum": ["rectum"],
    "esophagus": ["esophagus"], "trachea": ["trachea"], "bladder": ["bladder"], "urinary bladder": ["bladder"],
    "stomach": ["stomach"], "small bowel": ["small bowel"], "bowel": ["small bowel", "colon"], "duodenum": ["duodenum"],
    "spinal cord": ["spinal cord"], "brain stem": ["brain stem"], "brainstem": ["brain stem"],
    "femoral head": ["left femoral head", "right femoral head"], "humerus": ["left humerus head", "right humerus head"],
    "mandible": ["left mandible", "right mandible"], "parotid": ["left parotid", "right parotid"],
    "temporal lobe": ["left temporal lobe", "right temporal lobe"], "eye": ["left eye", "right eye"],
    "orbit": ["left eye", "right eye"],
    "edema": ["brain edema"], "brain edema": ["brain edema"],
    "liver tumor": ["liver cancer"], "lung tumor": ["lung cancer"], "enhancing brain tumor": ["brain enhancing tumor"],
    "non-enhancing brain tumor": ["brain non-enhancing tumor"],
    **{t: TUM for t in ["tumor", "tumour", "mass", "cancer", "carcinoma", "adenocarcinoma", "glioma", "glioblastoma",
                        "metastasis", "nodule"]},
    "lesion": DIS,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from ultralytics import YOLO
    m = YOLO(W)
    name2k = {n.lower(): k for k, n in m.names.items()}
    assert all(c in name2k for v in TERM2CLS.values() for c in v), sorted({c for v in TERM2CLS.values() for c in v} - set(name2k))
    n = 0
    for l in open(a.items):
        it = json.loads(l)
        sid = it.get("id") or os.path.splitext(os.path.basename(it["image"]))[0]
        if not it["prompts"] or os.path.exists(f"{a.out}/{sid}.npz"):
            continue
        r = m.predict(it["image"], conf=a.conf, verbose=False)[0]
        cls = r.boxes.cls.cpu().numpy().astype(int); sc = r.boxes.conf.cpu().numpy(); xy = r.boxes.xyxy.cpu().numpy()
        labels, scores, boxes, unmatched = [], [], [], []
        for p in it["prompts"]:
            cs = TERM2CLS.get(p.lower()) or ([p.lower()] if p.lower() in name2k else None)  # SLAKE class names as-is
            if not cs:
                unmatched.append(p); continue
            for c in cs:
                k = np.nonzero(cls == name2k[c])[0]
                if len(k):
                    j = k[np.argmax(sc[k])]
                    labels.append(p); scores.append(float(sc[j])); boxes.append(xy[j].tolist())
        np.savez_compressed(f"{a.out}/{sid}.npz", labels=np.array(labels), scores=np.array(scores, np.float32),
                            boxes=np.array(boxes, np.float32).reshape(-1, 4), unmatched=np.array(unmatched))
        n += 1
    print("done", a.out, n, "images")


if __name__ == "__main__":
    main()
