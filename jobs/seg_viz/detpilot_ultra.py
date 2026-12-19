# copied from /scratch.global/radke149/seg_viz/scripts/detpilot_ultra.py on 2026-12-18
"""Detector pilot, ultralytics family (user 10/12): YOLO-World v2-X, YOLOE-26X (text prompts), RT-DETR-X (closed set).
Same data/recipe as YOLO26x-ft (job 99b, slake_det.py): slake.yaml, 100 epochs, imgsz 640, batch 16, seed 0.
User 10/12: fine-tuned models only (zero-shot dropped; the zeroshot subcommand is unused).
  python detpilot_ultra.py zeroshot|train|detect <yoloworld|yoloe|rtdetr>     (env segviz, 1 GPU)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detpilot_common as C
WT = f"{C.P}/weights"; os.makedirs(WT, exist_ok=True)
PRE = {"yoloworld": "yolov8x-worldv2.pt", "yoloe": "yoloe-26x-seg.pt", "rtdetr": "rtdetr-x.pt", "yolo26": "yolo26x.pt"}

def pre(m):
    from ultralytics import YOLOWorld, YOLOE, RTDETR, YOLO
    f = f"{WT}/{PRE[m]}" if m != "yolo26" else "/scratch.global/radke149/seg_viz/yolo26x.pt"
    return {"yoloworld": YOLOWorld, "yoloe": YOLOE, "rtdetr": RTDETR, "yolo26": YOLO}[m](f if os.path.exists(f) else PRE[m])

def names():
    nm = C.names(); return [nm[i] for i in sorted(nm)]

def predict(model, out, label=lambda k, n: n):
    res = {}
    for it in C.items():
        r = model.predict(it["image"], conf=0.05, verbose=False)[0]
        res[it["id"]] = [{"name": label(int(c), r.names[int(c)]), "conf": float(s), "box": b.tolist()}
                         for c, s, b in zip(r.boxes.cls.cpu(), r.boxes.conf.cpu(), r.boxes.xyxy.cpu())]
    json.dump(res, open(C.out_json(f"{C.P}/det_{out}.json"), "w")); print(out, sum(len(v) for v in res.values()), "boxes")

def zeroshot(m):
    model = pre(m)
    if m == "yoloworld": model.set_classes(names())
    if m == "yoloe": model.set_classes(names(), model.get_text_pe(names()))
    predict(model, f"{m}_zeroshot")

def train(m):
    kw = dict(data=f"{C.W}/slake.yaml", epochs=100, imgsz=640, batch=16, project=C.P, name=f"{m}_ft", exist_ok=True, seed=0, verbose=False,
              fliplr=0.0)  # user 10/12: no horizontal flip (18 Left/Right classes)
    if m == "yoloe":
        from ultralytics import YOLOE
        from ultralytics.models.yolo.yoloe import YOLOEPETrainer
        model = YOLOE("yoloe-26x.yaml").load(f"{WT}/{PRE[m]}"); model.train(trainer=YOLOEPETrainer, **kw)
    else:
        pre(m).train(**kw)

def detect(m):
    from ultralytics import YOLOWorld, YOLOE, RTDETR, YOLO
    w = f"{C.P}/{m}_ft/weights/best.pt"
    model = {"yoloworld": YOLOWorld, "yoloe": YOLOE, "rtdetr": RTDETR, "yolo26": YOLO}[m](w)
    if m == "yoloe": model.set_classes(names(), model.get_text_pe(names()))
    predict(model, f"{m}_ft")

if __name__ == "__main__":
    {"zeroshot": zeroshot, "train": train, "detect": detect}[sys.argv[1]](sys.argv[2])
