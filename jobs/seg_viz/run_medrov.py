# copied from /scratch.global/radke149/seg_viz/scripts/run_medrov.py on 2026-12-18
"""MedROV (toobatehreemsheikh/MedROV, ultralytics YOLO-World with BiomedCLIP text embeddings baked in for its 157 training
classes). We keep those baked embeddings (calling set_classes would re-encode with the stock CLIP text encoder, not
BiomedCLIP), so the vocabulary is MedROV's own 157 classes. A prompt term is matched to every MedROV class whose name
(or one of its '/'-separated synonyms) contains the term or is contained in it ('liver' -> 'liver'; 'mass' -> 'lung mass';
'lung tumor' -> none). Boxes of matched classes are kept (conf >= --conf), labelled with the prompt term; terms with no
MedROV class are listed in 'unmatched'. Env envs/segviz, 1 GPU. Out: labels, scores, boxes [n,4] xyxy pixels."""
import argparse, glob, json, os
import numpy as np
from ultralytics import YOLO
ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--conf", type=float, default=0.25)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
m = YOLO(glob.glob("/scratch.global/radke149/fastdllm/hf_cache/hub/models--toobatehreemsheikh--MedROV/snapshots/*/medrov.pt")[0])
names = m.names

def match(term):
    t = term.lower()
    return [k for k, n in names.items() if any(t in s.strip() or (len(s.strip()) > 3 and s.strip() in t) for s in n.lower().split("/"))]

for l in open(a.items):
    it = json.loads(l)
    sid = it.get("id") or os.path.splitext(os.path.basename(it["image"]))[0]
    if not it["prompts"] or os.path.exists(f"{a.out}/{sid}.npz"):
        continue
    r = m.predict(it["image"], conf=a.conf, verbose=False)[0]
    cls = r.boxes.cls.cpu().numpy().astype(int); sc = r.boxes.conf.cpu().numpy(); xy = r.boxes.xyxy.cpu().numpy()
    labels, scores, boxes, unmatched = [], [], [], []
    for p in it["prompts"]:
        ks = set(match(p))
        if not ks: unmatched.append(p); continue
        for i in np.nonzero(np.isin(cls, list(ks)))[0]:
            labels.append(p); scores.append(float(sc[i])); boxes.append(xy[i])
    np.savez_compressed(f"{a.out}/{sid}.npz", labels=np.array(labels), scores=np.array(scores),
                        boxes=np.array(boxes).reshape(-1, 4), unmatched=np.array(unmatched),
                        medrov_classes=np.array([names[int(c)] for c in cls]))
print("done", a.out)
