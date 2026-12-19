"""VinDr-CXR-VQA version of test 6 (user 07/12: "faire expériment similaire à celle sur SLAKE (+11.9) sur VinDr-CXR").

Data: HF Dangindev/VinDR-CXR-VQA data_v1.json (4,394 images, 17,597 Qs, 6 types: Where, Which, What, How_many,
Is_there, Yes_No; one radiologist box per question = VinDr-CXR / Kaggle VinBigData train box, checked 1189/1189).
Images: Kaggle VinBigData train DICOMs (data/vindr_cxr/train/<id>.dicom).

Choices (disclosed to the user 07/12, mirror test 6 where possible):
- region of a question = its own gt_location box (the finding named / answered), like SLAKE's disease box;
- image: DICOM -> VOI LUT -> MONOCHROME1 inverted -> 8-bit, longest side resized to 1024 px (SLAKE images ~512 px;
  full 3000 px would cost ~9x the visual tokens); boxes scaled the same way;
- split by image: 300 test images (the paper's test size; the released json has no split), seed 0, rest = train;
- target / reference answer = the dataset answer with its <loc_...> tokens and backticks removed;
- answer_type CLOSED for Is_there / Yes_No (almost all "Yes": no negatives in this dataset), OPEN otherwise.

python scripts/vindr_data.py prep        (env with pydicom: envs/kaggle_cli)
"""
import collections
import json
import os
import random
import re
import sys

ROOT = "/scratch.global/radke149/data/vindr_cxr"
PROC = f"{ROOT}/proc"
IMGS = f"{PROC}/img"
BOXMASK = f"{PROC}/boxmask"
SIDE = 1024
N_TEST = 300
LOC = re.compile(r"<loc_(\d+)_(\d+)_(\d+)_(\d+)>")
CLOSED = {"Is_there", "Yes_No"}


def clean(ans):
    a = LOC.sub("", ans).replace("`", "")
    a = re.sub(r"\(\s*\)|\[\s*\]", "", a)
    a = re.sub(r"\s+([.,;:])", r"\1", a)
    return re.sub(r"\s+", " ", a).strip()


def to_png(src, dst):
    import numpy as np
    import pydicom
    from PIL import Image
    from pydicom.pixels import apply_voi_lut
    d = pydicom.dcmread(src)
    a = d.pixel_array.astype(np.float32)
    try:
        a = apply_voi_lut(d.pixel_array, d).astype(np.float32)
    except Exception:
        pass
    if d.PhotometricInterpretation == "MONOCHROME1":
        a = a.max() - a
    a = (a - a.min()) / max(1e-6, a.max() - a.min()) * 255.0
    im = Image.fromarray(a.astype(np.uint8))
    H, W = a.shape
    s = SIDE / max(H, W)
    im = im.resize((round(W * s), round(H * s)), Image.BICUBIC)
    im.save(dst)
    return s, (W, H)


def prep():
    os.makedirs(IMGS, exist_ok=True)
    data = json.load(open(f"{ROOT}/data_v1.json"))
    meta_f = f"{PROC}/scale.json"
    meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
    miss = []
    for i, r in enumerate(data):
        k = r["image_id"]
        if k in meta and os.path.exists(f"{IMGS}/{k}.png"):
            continue
        src = f"{ROOT}/train/{k}.dicom"
        if not os.path.exists(src):
            miss.append(k)
            continue
        s, wh = to_png(src, f"{IMGS}/{k}.png")
        meta[k] = {"scale": s, "orig_wh": wh}
        if i % 200 == 0:
            print(f"png {i}/{len(data)}", flush=True)
            json.dump(meta, open(meta_f, "w"))
    json.dump(meta, open(meta_f, "w"))
    if miss:
        sys.exit(f"{len(miss)} DICOMs missing (download not finished?), e.g. {miss[:3]}")
    ids = sorted(meta)
    rnd = random.Random(0)
    test = set(rnd.sample(ids, N_TEST))
    boxes = {}  # image -> [(finding, [x0, y0, x1, y1] png px)], deduplicated
    out = {"train": [], "test": []}
    for r in data:
        k, s = r["image_id"], meta[r["image_id"]]["scale"]
        bl = boxes.setdefault(k, [])
        for j, q in enumerate(r["vqa"]):
            m = LOC.findall(q.get("gt_location", ""))
            if not m:
                continue
            b = [round(int(v) * s, 1) for v in m[0]]
            key = (q.get("gt_finding", ""), b)
            if key not in bl:
                bl.append(key)
            idx = bl.index(key)
            out["test" if k in test else "train"].append({
                "id": f"vindr_{k}_{j}", "image": k, "question": q["question"], "answer": clean(q["answer"]),
                "type": q["type"], "answer_type": "CLOSED" if q["type"] in CLOSED else "OPEN", "modality": "X-Ray",
                "finding": q.get("gt_finding", ""), "box_idx": [idx], "boxes": [list(key)]})
    json.dump(boxes, open(f"{PROC}/boxes.json", "w"))
    for sp, rows in out.items():
        with open(f"{PROC}/questions_{sp}.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in rows)
        print(sp, len(rows), "questions,", len({x["image"] for x in rows}), "images,",
              dict(collections.Counter(x["type"] for x in rows)), flush=True)


def questions(split):
    return [json.loads(l) for l in open(f"{PROC}/questions_{split}.jsonl")]


def image(q):
    from PIL import Image
    return Image.open(f"{IMGS}/{q['image']}.png").convert("RGB")


if __name__ == "__main__":
    {"prep": prep}[sys.argv[1]]()
