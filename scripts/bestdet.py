"""User 10/12: re-run the YOLO-box tests (z98 box version, 97 bis, organq box + crop-from-box) with the BEST fine-tuned
detector of the detector pilot (all trained WITHOUT horizontal flip; the old YOLO26x-ft was trained with flips, which
swap the 18 Left/Right SLAKE classes). Best = highest mean IoU on the 200 SLAKE test boxes (detpilot report rule)
among the pilot's flip-free fine-tuned detectors (the old flip-trained yolo_ft is excluded).

  python bestdet.py select                       -> data/bestdet/choice.json
  python bestdet.py raw --items X --out DIR      -> one run_yolo_ft.py-format npz per item (labels = the item's terms,
     terms mapped to SLAKE classes with run_yolo_ft.TERM2CLS, best-scoring box per mapped class with conf >= 0.25,
     exactly run_yolo_ft.py's rule), so every downstream script reads it in place of YOLO26x-ft's output.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

B = "/scratch.global/radke149/seg_viz"
P = f"{B}/detpilot"
OUT = "/scratch.global/radke149/mask_protocol/data/bestdet"
HF = "/scratch.global/radke149/fastdllm/hf_cache"
# name in the pilot report -> command that writes its detections for $DETPILOT_ITEMS into $DETPILOT_OUT
CMD = {
    "yolo26_ft": [f"{B}/envs/segviz/bin/python", "detpilot_ultra.py", "detect", "yolo26"],
    "yoloe_ft": [f"{B}/envs/segviz/bin/python", "detpilot_ultra.py", "detect", "yoloe"],
    "rfdetr_l_ft": [f"{B}/envs/rfdetr/bin/python", "detpilot_rfdetr.py", "detect"],
    "llmdet_ft": [f"{B}/envs/detov_mm/bin/python", "detpilot_ov.py", "detect", "llmdet"],
    "deimv2_ft": [f"{B}/envs/detr/bin/python", "detpilot_detr.py", "detect", "deimv2"],
    "dinov3l_ft": [f"{B}/envs/detr/bin/python", "detpilot_detr.py", "detect", "dinov3l"],
    "medrov_ft": [f"{B}/envs/segviz/bin/python", "medrov_ft.py", "detect"],
}


def select():
    rows = {}
    for l in open(f"{B}/results/detpilot_report.txt"):
        p = l.split()
        if p and p[0] in CMD and len(p) >= 4:
            rows[p[0]] = {"mean_iou": float(p[1]), "acc05": float(p[2]), "class_iou": float(p[3])}
    assert rows, "no flip-free fine-tuned detector in the pilot report"
    best = max(rows, key=lambda k: rows[k]["mean_iou"])
    os.makedirs(OUT, exist_ok=True)
    json.dump({"choice": best, "rows": rows}, open(f"{OUT}/choice.json", "w"), indent=1)
    for k, r in sorted(rows.items(), key=lambda kv: -kv[1]["mean_iou"]):
        print(f"{k:<14} mean IoU {r['mean_iou']:.3f}  Acc@0.5 {r['acc05']:.3f}  class-mean IoU {r['class_iou']:.3f}")
    print("BEST:", best)


def raw(items, out, conf=0.25):
    sys.path.insert(0, f"{B}/scripts")
    from run_yolo_ft import TERM2CLS
    best = json.load(open(f"{OUT}/choice.json"))["choice"]
    os.makedirs(out, exist_ok=True)
    its = [json.loads(l) for l in open(items)]
    todo = [it for it in its if it["prompts"] and not os.path.exists(f"{out}/{it.get('id')}.npz")]
    if not todo:
        print("raw: nothing to do", out); return
    tmp_items = f"{out}/_items.jsonl"; tmp_det = f"{out}/_det.json"
    with open(tmp_items, "w") as f:
        f.writelines(json.dumps({"id": it["id"], "image": it["image"], "prompts": it["prompts"]}) + "\n" for it in todo)
    env = dict(os.environ, DETPILOT_ITEMS=tmp_items, DETPILOT_OUT=tmp_det, HF_HOME=HF, HF_HUB_ENABLE_HF_TRANSFER="0")
    subprocess.run(CMD[best], cwd=f"{B}/scripts", env=env, check=True)
    det = json.load(open(tmp_det))
    for it in todo:
        ds = [d for d in det.get(it["id"], []) if d["conf"] >= conf]
        labels, scores, boxes, unmatched = [], [], [], []
        for p in it["prompts"]:
            cs = TERM2CLS.get(p.lower()) or [p.lower()]
            hit = False
            for c in cs:
                k = [d for d in ds if d["name"].lower() == c]
                if k:
                    d = max(k, key=lambda d: d["conf"]); hit = True
                    labels.append(p); scores.append(d["conf"]); boxes.append(d["box"])
            if not hit and not TERM2CLS.get(p.lower()):
                unmatched.append(p)
        np.savez_compressed(f"{out}/{it['id']}.npz", labels=np.array(labels), scores=np.array(scores, np.float32),
                            boxes=np.array(boxes, np.float32).reshape(-1, 4), unmatched=np.array(unmatched))
    os.remove(tmp_items)
    print("raw", best, out, len(todo), "items")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "raw"])
    ap.add_argument("--items"); ap.add_argument("--out")
    a = ap.parse_args()
    select() if a.stage == "select" else raw(a.items, a.out)
